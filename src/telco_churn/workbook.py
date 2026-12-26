"""Read and package the Tableau workbook ``dashboard/telco_churn_dashboard.twb``.

The workbook is designed and maintained in Tableau Desktop. Refreshing the data only reads
it. The one function that changes text, ``portable``, returns a new string.
"""

import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable
from pathlib import Path

from telco_churn.dashboard import DASHBOARD_DIR

WORKBOOK = DASHBOARD_DIR / "telco_churn_dashboard.twb"

# Tableau marks some elements with the feature they need: <_.fcp.Feature.true...name>.
# A second element with "false" can hold the version for older releases.
FEATURE = re.compile(r"_\.fcp\.\w+\.(true|false)\.\.\.")
# Tableau Desktop saves the full local path of the data folder.
DATA_FOLDER = re.compile(r"""(\bdirectory=)(['"])[^'"]*[/\\]data\2""")
EXTRACT = re.compile(r"""(\bdbname=)(['"])[^'"]*[/\\]([^'"/\\]+\.hyper)\2""")
# It also saves hashed identifiers of the author and the computer.
IDENTIFIER = re.compile(r"""\s_\.fcp\.WorkbookFingerprinting\.true\.\.\.[\w-]+=(['"])[^'"]*\1""")
LOCAL_PATH = re.compile(r"""['"](?:file:/*)?(?:[A-Za-z]:[/\\]|/(?:home|Users)/)[^'"]*""")


def _without_feature_marks(element: ET.Element) -> ET.Element:
    for name in list(element.attrib):
        if mark := FEATURE.match(name):
            value = element.attrib.pop(name)
            if mark[1] == "true":
                element.set(name[mark.end() :], value)
    for child in list(element):
        if mark := FEATURE.match(child.tag):
            if mark[1] == "false":
                element.remove(child)
                continue
            child.tag = child.tag[mark.end() :]
        _without_feature_marks(child)
    return element


def read_workbook(path: Path = WORKBOOK) -> ET.Element:
    """Return the workbook XML with plain element names."""
    return _without_feature_marks(ET.parse(path).getroot())


def parameters(root: ET.Element) -> dict[str, float]:
    """Return the name and saved value of each parameter."""
    columns = root.findall("datasources/datasource[@name='Parameters']/column")
    return {column.get("caption"): float(column.get("value")) for column in columns}


def formulas(root: ET.Element) -> dict[str, str]:
    """Return each calculated field and its formula, with the names shown in Tableau."""
    columns = root.findall("datasources/datasource/column[calculation]")
    names = {column.get("name"): f"[{column.get('caption')}]" for column in columns}
    return {
        column.get("caption"): re.sub(
            r"\[[^\]]+\]",
            lambda match: names.get(match.group(), match.group()),
            column.find("calculation").get("formula"),
        )
        for column in columns
        if column.get("param-domain-type") is None
    }


def portable(text: str) -> str:
    """Return workbook text with relative data paths and without author and computer IDs."""
    text = DATA_FOLDER.sub(r"\1\2data\2", text)
    text = EXTRACT.sub(r"\1\2data/\3\2", text)
    text = IDENTIFIER.sub("", text)
    if path := LOCAL_PATH.search(text):
        raise ValueError(f"The workbook refers to a file outside dashboard/data: {path.group()[1:]}")
    return text


def package_workbook(workbook: Path, data_files: Iterable[Path]) -> Path:
    """Zip a copy of the workbook and its data into a .twbx next to it."""
    text = portable(workbook.read_bytes().decode("utf-8"))
    files = {f"data/{file.name}": file for file in data_files}
    extracts = re.findall(r"""\bdbname=['"]([^'"]+)""", text)
    if missing := sorted(set(extracts) - set(files)):
        raise ValueError(f"The workbook needs data that is not exported: {', '.join(missing)}")
    path = workbook.with_suffix(".twbx")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr(workbook.name, text.encode("utf-8"))
        for name, file in files.items():
            package.write(file, name)
    return path
