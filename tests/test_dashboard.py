"""The maintained Tableau workbook and its data, checked with invented customers.

The workbook is edited in Tableau Desktop, so these tests read the saved file. They accept
new sheets and fields, and fail when an edit breaks a KPI, a filter or a data connection.
"""

import re
import runpy
import shutil
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import pytest
from conftest import tableau_value

from telco_churn.business import RISK_BANDS, Assumptions
from telco_churn.charts import CHURNED
from telco_churn.dashboard import (
    BASE,
    CUSTOMER_FIELDS,
    IMPORTANCE_FIELDS,
    KPIS,
    METRIC_FIELDS,
    PARAMETERS,
    SUPPORT_LEVELS,
    TENURE_BANDS,
    customer_table,
    reconcile,
)
from telco_churn.data import PROJECT_ROOT
from telco_churn.segmentation import SEGMENTS
from telco_churn.workbook import WORKBOOK, formulas, parameters, portable, read_workbook

DASHBOARDS = ["1 Churn Overview", "2 Customer Segmentation", "3 Predictive & Business"]
FILTERS = {"Contract", "Internet Type", "Tenure Band", "Age Group", "Customer Status"}
# Sheets with a chart or table. Every KPI except the two estimates also has a "KPI ..." sheet.
CHARTS = {
    "Churn by Contract", "Churn by Tenure", "Churn by Internet Type", "Contract by Internet Type",
    "Segment Churn Rate", "Segment Charges Lost", "Segment Profile", "Contract by Tenure",
    "Support Add-ons", "Risk Bands", "Predicted and Observed", "Priority Segments",
    "Model Comparison", "Feature Importance", "All Features",
}  # fmt: skip
CARD = "#ffffff"


@pytest.fixture(scope="module")
def tables(population):
    rng = np.random.default_rng(0)
    scores = pd.DataFrame(
        {
            "probability": rng.uniform(0, 1, len(population)),
            "source": np.where(np.arange(len(population)) % 5 == 0, "Held-out", "Out-of-fold"),
        },
        index=population.index,
    )
    metrics = pd.DataFrame(
        [["XGBoost", "ROC AUC", 0.9, "Held-out test set", "Yes"]], columns=list(METRIC_FIELDS)
    )
    importance = pd.DataFrame([["Contract", 1.0, 0.1]], columns=list(IMPORTANCE_FIELDS))
    return {
        "telco_customers": customer_table(population, scores),
        "telco_model_metrics": metrics,
        "telco_feature_importance": importance,
    }


@pytest.fixture(scope="module")
def workbook():
    return read_workbook()


def local_names(source) -> set[str]:
    """Every field of a data source. Tableau declares only fields with their own settings."""
    names = {column.get("name") for column in source.findall("column")}
    return names | {item.text for item in source.iter("local-name")}


def field_name(reference: str) -> str:
    """Return ``Contract`` for ``[federated.x].[none:Contract:nk]``."""
    return re.fullmatch(r"\[[^\]]+\]\.\[\w+:(.+):\w+\]", reference).group(1)


def zones_of(dashboard) -> list:
    """Every zone except the layout containers, which only group others."""
    zones = dashboard.find("zones").iter("zone")
    return [zone for zone in zones if not (zone.get("type-v2") or "").startswith("layout-")]


def text_of(element) -> str:
    return " ".join("".join(run.text or "" for run in element.iter("run")).split())


# --- Exported data ---------------------------------------------------------------------------


def test_customer_export_has_the_documented_columns_and_no_gaps(tables, population):
    table = tables["telco_customers"]
    assert list(table) == list(CUSTOMER_FIELDS)
    assert len(table) == len(population)
    assert not table.isna().any().any()


def test_customer_export_leaves_out_identifiers_locations_and_leaking_scores(tables):
    text = " ".join(tables["telco_customers"]).lower()
    for word in ("id", "city", "zip", "latitude", "longitude", "satisfaction", "churn score", "cltv"):
        assert not re.search(rf"\b{word}\b", text)


def test_sort_orders_cover_every_exported_category(workbook, tables):
    """A category that is missing from a manual order would move to the end of a chart."""
    table, orders = tables["telco_customers"], {}
    for sort in workbook.iter("manual-sort"):
        if "Measure Names" not in sort.get("column"):
            values = [bucket.text.strip('"') for bucket in sort.iter("bucket")]
            assert orders.setdefault(field_name(sort.get("column")), values) == values
    assert orders["Segment"] == list(SEGMENTS)
    assert orders["Tenure Band"] == TENURE_BANDS
    assert orders["Risk Band"] == list(RISK_BANDS)
    assert orders["Support Add-ons"] == SUPPORT_LEVELS
    for name in orders.keys() & set(table):
        assert set(table[name].astype(str)) <= set(orders[name]), name


def test_kpis_on_the_export_match_the_raw_customers(tables, population):
    table = tables["telco_customers"]
    churned = population["Churn Label"].eq("Yes")
    assert KPIS["Total Customers"].python(table) == len(population)
    assert KPIS["Churn Rate"].python(table) == pytest.approx(churned.mean())
    lost = population.loc[churned, "Monthly Charge"].sum()
    assert KPIS["Monthly Charges Lost"].python(table) == pytest.approx(lost)
    net = KPIS["Campaign Benefit"].python(table) - KPIS["Campaign Cost"].python(table)
    assert KPIS["Net Value"].python(table) == pytest.approx(net)


def test_reconciliation_detects_a_wrong_kpi(tables):
    table = tables["telco_customers"]
    expected = {name: float(kpi.python(table)) for name, kpi in KPIS.items()}
    assert reconcile(table, expected)["match"].all()
    expected["Churn Rate"] += 0.01
    assert reconcile(table, expected)["match"].sum() == len(KPIS) - 1


# --- KPIs, calculated fields and parameters ----------------------------------------------------


@pytest.mark.parametrize("name", KPIS)
def test_tableau_formula_gives_the_same_value_as_python(name, workbook, tables):
    """Runs the formula saved in the workbook, not a second Python version of it."""
    kpi, table = KPIS[name], tables["telco_customers"]
    expected = float(kpi.python(table))
    assert expected != 0
    assert tableau_value(workbook, name, table, kpi.filter) == pytest.approx(expected)


def test_tableau_formulas_follow_the_parameters(workbook, tables, monkeypatch):
    changed = Assumptions(contact_cost=25.0, effectiveness=0.35, horizon_months=9, margin=0.6)
    monkeypatch.setattr("telco_churn.dashboard.BASE", changed)
    sliders = {name: getattr(changed, field) for name, field in PARAMETERS.items()}
    for name in ("Contacted Customers", "Campaign Cost", "Campaign Benefit", "Net Value"):
        kpi, table = KPIS[name], tables["telco_customers"]
        value = tableau_value(workbook, name, table, kpi.filter, **sliders)
        assert value == pytest.approx(kpi.python(table)), name


def test_saved_parameter_values_are_the_assumptions_of_the_notebooks(workbook):
    assert parameters(workbook) == {name: getattr(BASE, field) for name, field in PARAMETERS.items()}
    sliders = workbook.findall("datasources/datasource[@name='Parameters']/column/range")
    assert len(sliders) == len(PARAMETERS)
    assert all(float(s.get("min")) < float(s.get("max")) for s in sliders)


def test_worksheets_apply_the_documented_filter(workbook):
    """A model or scenario KPI is wrong without its filter, even if its formula is right."""
    ids = {c.get("caption"): c.get("name")[1:-1] for c in workbook.iter("column") if c.find("calculation") is not None}
    for name, kpi in KPIS.items():
        if not kpi.filter:
            continue
        field, value = kpi.filter.split(" = ")
        calculation = f"{ids[name]}:"
        sheets = [
            sheet
            for sheet in workbook.iter("worksheet")
            if calculation in ET.tostring(sheet.find("table"), encoding="unicode")
        ]
        assert sheets, name
        for sheet in sheets:
            members = {
                (m.get("level"), m.get("member"))
                for m in sheet.findall(".//filter/groupfilter[@function='member']")
            }
            assert (f"[none:{field}:nk]", f'"{value}"') in members, (name, sheet.get("name"))


def test_formulas_use_only_exported_fields_and_parameters(workbook):
    found = formulas(workbook)
    assert {*KPIS, "Contact"} <= set(found)
    allowed = {*CUSTOMER_FIELDS, *PARAMETERS, "Parameters", *found}
    for name, formula in found.items():
        used = {part.strip("[]") for part in re.findall(r"\[[^\]]+\]", formula)}
        assert used <= allowed, name


def test_display_fields_only_repeat_a_kpi(workbook):
    """They show the net value in green or orange, and leave out labels that do not fit."""
    found = formulas(workbook)
    net = found["Net Value"]
    assert found["Net Gain"] == f"IF {net} >= 0 THEN {net} END"
    assert found["Net Loss"] == f"IF {net} < 0 THEN {net} END"
    assert found["Net Status"].startswith(f"IF {net} >= 0 THEN ")
    assert found["Bar Label"] == "IF SUM([Customers]) >= 80 THEN SUM([Customers]) END"


# --- Worksheets and dashboards ------------------------------------------------------------------


def test_workbook_keeps_all_its_interactive_content(workbook):
    """Edits may add to this list. They must not lose any of it."""
    assert len(KPIS) == 11
    assert {*KPIS, "Contact"} <= set(formulas(workbook))
    sheets = {sheet.get("name") for sheet in workbook.iter("worksheet")}
    cards = {f"KPI {name}" for name in KPIS} - {"KPI Average Predicted Risk", "KPI Risk-Weighted Charges"}
    assert len(CHARTS | cards) == 24 and CHARTS | cards <= sheets
    dashboards = {d.get("name"): d for d in workbook.find("dashboards")}
    assert list(dashboards) == DASHBOARDS

    zones = {name: zones_of(dashboard) for name, dashboard in dashboards.items()}
    filters = [z for z in zones[DASHBOARDS[0]] if z.get("type-v2") == "filter"]
    assert {field_name(z.get("param")) for z in filters} == FILTERS and len(filters) == 5
    sliders = [z for z in zones[DASHBOARDS[2]] if z.get("type-v2") == "paramctrl"]
    ids = {f"[Parameters].{c.get('name')}" for c in workbook.findall("datasources/datasource[@name='Parameters']/column")}
    assert {z.get("param") for z in sliders} == ids and len(sliders) == 4


def test_filters_apply_to_every_sheet_of_the_first_dashboard(workbook):
    first = workbook.find("dashboards")[0]
    names = [zone.get("name") for zone in zones_of(first) if zone.get("name") and not zone.get("param")]
    assert len(names) == 9
    for name in names:
        sheet = workbook.find(f"worksheets/worksheet[@name='{name}']")
        groups = {field_name(f.get("column")) for f in sheet.iter("filter") if f.get("filter-group")}
        assert groups == FILTERS, name


def test_filters_survive_a_save_in_tableau(workbook):
    """Tableau reserves group 2 for filters on every sheet of a data source.

    For other filters it saves a reference without the data source, which it cannot open again.
    """
    filters = list(workbook.iter("filter"))
    assert all(re.match(r"\[[^\]]+\]\.\[", f.get("column")) for f in filters)
    assert "2" not in {f.get("filter-group") for f in filters}


def test_clicking_a_segment_filters_the_other_sheets(workbook):
    action = workbook.find("actions/action[source]")
    assert action.find("activation").attrib == {"auto-clear": "true", "type": "on-select"}
    source = action.find("source")
    assert (source.get("dashboard"), source.get("worksheet")) == (DASHBOARDS[1], "Segment Churn Rate")
    assert action.find("command").get("command") == "tsc:tsl-filter"
    settings = {p.get("name"): p.get("value") for p in action.iter("param")}
    assert settings["target"] == DASHBOARDS[1] and settings["exclude"] == "Segment Churn Rate"


def test_every_field_used_by_a_worksheet_is_declared_in_it(workbook):
    for sheet in workbook.iter("worksheet"):
        declared = {
            f"[{block.get('datasource')}].{item.get('name')}"
            for block in sheet.iter("datasource-dependencies")
            for item in block.iter("column-instance")
        }
        xml = ET.tostring(sheet, encoding="unicode")
        used = set(re.findall(r"\[federated\.\w+\]\.\[(?:none|sum|usr):[^\]]+\]", xml))
        assert used and used <= declared, sheet.get("name")


def test_every_declared_field_exists_in_its_data_source(workbook):
    sources = {s.get("name"): local_names(s) for s in workbook.find("datasources")}
    for block in workbook.iter("datasource-dependencies"):
        available = sources[block.get("datasource")] | {"[:Measure Names]"}
        for column in block.findall("column"):
            assert column.get("name") in available
            formula = column.find("calculation")
            if formula is not None and block.get("datasource") != "Parameters":
                plain = re.sub(r"\[Parameters\]\.\[[^\]]+\]", "", formula.get("formula"))
                assert set(re.findall(r"\[[^\]]+\]", plain)) <= available


def test_every_sheet_is_on_a_dashboard_or_has_its_own_tab(workbook):
    sheets = {sheet.get("name") for sheet in workbook.iter("worksheet")}
    placed = {zone.get("name") for d in workbook.find("dashboards") for zone in zones_of(d)}
    windows = {w.get("name"): w.get("hidden") == "true" for w in workbook.iter("window")}
    visible = {name for name, hidden in windows.items() if not hidden}
    assert {*DASHBOARDS, "All Features"} <= visible
    assert sheets <= placed | visible


@pytest.mark.parametrize("name", DASHBOARDS)
def test_dashboard_zones_fit_and_do_not_overlap(workbook, name):
    """Tableau stores positions in 1/100,000 of the page."""
    dashboard = workbook.find(f"dashboards/dashboard[@name='{name}']")
    size = dashboard.find("size")
    assert (size.get("maxwidth"), size.get("maxheight")) == ("1880", "1010")

    def box(zone):
        x, y, w, h = (int(zone.get(key)) for key in "xywh")
        return x, y, x + w, y + h

    zones = [(zone, *box(zone)) for zone in zones_of(dashboard)]
    for i, (a, left, top, right, bottom) in enumerate(zones):
        assert left >= 0 and top >= 0 and right <= 100_000 and bottom <= 100_000, a.attrib
        for b, x1, y1, x2, y2 in zones[i + 1 :]:
            apart = right <= x1 or x2 <= left or bottom <= y1 or y2 <= top
            # An empty card can lie behind other zones, so it may contain them completely.
            behind = a.get("type-v2") == "empty" and left <= x1 and top <= y1 and x2 <= right and y2 <= bottom
            assert apart or behind, (a.attrib, b.attrib)


def test_dashboard_headings_line_up(workbook):
    ends = set()
    for dashboard in workbook.find("dashboards"):
        first = min((z for z in zones_of(dashboard) if z.get("type-v2") == "text"), key=lambda z: int(z.get("y")))
        ends.add((first.get("x"), int(first.get("y")) + int(first.get("h"))))
    assert len(ends) == 1


def test_model_estimates_and_scenarios_are_labelled(workbook):
    text = " ".join(text_of(zone) for zone in zones_of(workbook.find("dashboards")[2]))
    for heading in ("Model evaluation", "Explainability", "Estimated risk exposure", "Hypothetical scenario"):
        assert heading in text
    assert "Hypothetical" in formulas(workbook)["Net Status"]
    for name, kpi in KPIS.items():
        if kpi.status == "Hypothetical" and name != "Net Value":
            sheet = workbook.find(f"worksheets/worksheet[@name='KPI {name}']")
            assert "Hypothetical" in text_of(sheet), name
    net = ET.tostring(workbook.find("worksheets/worksheet[@name='KPI Net Value']//customized-label"), "unicode")
    status = next(c.get("name") for c in workbook.iter("column") if c.get("caption") == "Net Status")
    assert status[1:-1] in net


def test_text_cards_with_percentages_say_that_they_do_not_filter(workbook):
    cards = [text_of(z) for d in workbook.find("dashboards") for z in zones_of(d) if z.get("type-v2") == "text"]
    cards = [text for text in cards if "%" in text]
    assert len(cards) == 3
    for text in cards:
        assert "Overall" in text or "not filtered" in text, text


def test_aliases_change_the_labels_and_not_the_values(workbook, tables):
    column = workbook.find("datasources/datasource/column[@name='[Tenure Band]']")
    shown = {a.get("key").strip('"'): a.get("value") for a in column.iter("alias")}
    assert set(shown) == set(TENURE_BANDS) and len(set(shown.values())) == len(shown)
    assert set(tables["telco_customers"]["Tenure Band"].astype(str)) <= set(shown)


def test_colour_of_a_rate_does_not_depend_on_the_filters(workbook):
    scales = workbook.findall("worksheets//encoding[@type='custom-interpolated']")
    assert len(scales) >= 3
    assert {(float(s.get("min")), float(s.get("max"))) for s in scales} == {(0.0, 0.6)}


def test_text_has_enough_contrast(workbook):
    """WCAG AA asks for 4.5 to 1."""

    def luminance(color):
        parts = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def background(element, default):
        return next((f.get("value") for f in element.findall("zone-style/format[@attr='background-color']")), default)

    pairs = set()
    for dashboard in workbook.find("dashboards"):
        canvas = dashboard.find("style//format[@attr='background-color']").get("value")
        for zone in zones_of(dashboard):
            pairs |= {(run, background(zone, canvas)) for run in zone.iter("run")}
    pairs |= {(run, CARD) for sheet in workbook.iter("worksheet") for run in sheet.iter("run")}
    # The squares are legend keys in the colour of the marks, not text.
    colors = {
        (run.get("fontcolor"), back) for run, back in pairs
        if run.get("fontcolor") and re.search(r"\w", (run.text or "").replace("\N{LATIN CAPITAL LETTER AE}", ""))
    }  # fmt: skip
    assert len(colors) >= 8
    for color, back in colors:
        dark, light = sorted((luminance(color), luminance(back)))
        assert (light + 0.05) / (dark + 0.05) >= 4.5, (color, back)


def test_feature_chart_shows_ten_and_the_full_list_has_its_own_sheet(workbook):
    top = workbook.find("worksheets/worksheet[@name='Feature Importance']//groupfilter[@function='end']")
    assert (top.get("end"), top.get("count")) == ("top", "10")
    assert workbook.find("worksheets/worksheet[@name='All Features']//groupfilter[@function='end']") is None


def test_category_colours_are_defined_in_the_data_source(workbook):
    """Tableau ignores category colours that are defined inside a worksheet."""
    assert not workbook.findall("worksheets//encoding[@type='palette']")
    found = {}
    for encoding in workbook.findall("datasources/datasource/style//encoding[@type='palette']"):
        name = re.fullmatch(r"\[none:(.+):nk\]", encoding.get("field")).group(1)
        found[name] = {m.find("bucket").text.strip('"'): m.get("to") for m in encoding}
    orange = CHURNED.lower()
    assert found["Churn Status"] == {"Churned": orange, "Retained": "#8c9cae"}
    assert set(found["Segment"]) == set(SEGMENTS)
    highlighted = {name for name, color in found["Segment"].items() if color == orange}
    assert highlighted == {"New fiber, monthly", "Established fiber, monthly"}
    assert found["Selected"].keys() == {"Yes", "No"}


# --- Requirements of Tableau Desktop Public Edition ------------------------------------------


def test_manifest_lists_features_instead_of_the_rejected_shortcut(workbook):
    """``<ManifestByVersion />`` passes Tableau's schema, but the application rejects it."""
    manifest = [item.tag for item in workbook.find("document-format-change-manifest")]
    assert manifest and "ManifestByVersion" not in manifest
    # The feature list belongs to one format version, in the workbook and in every source.
    versions = {workbook.get("version")} | {s.get("version") for s in workbook.find("datasources")}
    assert len(versions) == 1


def test_manifest_declares_every_feature_the_workbook_uses(workbook):
    needs = {
        ".//zone-style/format[@attr='corner-radius']": "DashboardRoundedCorners",
        ".//object-graph": "ObjectModelEncapsulateLegacy",
        ".//extract[@object-id]": "ObjectModelExtractV2",
        ".//datasource/layout": "SchemaViewerObjectModel",
        ".//manual-sort": "SortTagCleanup",
        ".//computed-sort": "SortTagCleanup",
        ".//worksheet/simple-id": "SheetIdentifierTracking",
        ".//dashboard/simple-id": "SheetIdentifierTracking",
        ".//window/simple-id": "WindowsPersistSimpleIdentifiers",
    }
    for path, feature in needs.items():
        assert workbook.find(path) is not None, path
        assert workbook.find(f"document-format-change-manifest/{feature}") is not None, path


def test_every_data_source_reads_an_extract_with_the_exported_columns(workbook, tables):
    """Public Edition refuses to open a workbook with a live CSV connection."""
    sources = {s.get("name"): s for s in workbook.find("datasources")}
    assert set(sources) >= {"Parameters", *(f"federated.{name}" for name in tables)}
    kinds = {"i": "integer", "f": "real", "O": "string"}
    for name, table in tables.items():
        source = sources[f"federated.{name}"]
        extract = source.find("extract")
        connection = extract.find("connection")
        assert extract.get("enabled") == "true"
        assert connection.get("class") == "hyper"
        assert connection.get("dbname") == f"data/{name}.hyper"
        records = {r.findtext("remote-name"): r.findtext("local-type") for r in connection.iter("metadata-record")}
        assert records == {column: kinds[values.dtype.kind] for column, values in table.items()}
        relation = source.find("object-graph//properties[@context='extract']/relation")
        assert relation.get("table") == connection.find("relation").get("table") == "[Extract].[Extract]"


def test_workbook_uses_relative_paths_and_contains_no_data_or_personal_ids(workbook):
    connections = [c for c in workbook.iter("connection") if c.get("class") == "textscan"]
    assert {c.get("directory") for c in connections} == {"data"}
    text = WORKBOOK.read_bytes().decode("utf-8")
    assert portable(text) == text, "run scripts/clean_workbook.py after saving in Tableau"
    assert not re.search(r"\b\d{4}-[A-Z]{5}\b", text)


# --- Refreshing the data and packaging ---------------------------------------------------------


def as_saved_by_tableau(text: str) -> str:
    """Make the changes of a save in Tableau Desktop, and one edit of the design."""
    folder = "C:/Work/telco/dashboard/data"
    text = re.sub(r"""\bdirectory=(['"])data\1""", rf"directory=\1{folder}\1", text)
    text = re.sub(r"""\bdbname=(['"])data/(\w+\.hyper)\1""", rf"dbname=\1{folder}/\2\1", text)
    ids = "".join(
        f" _.fcp.WorkbookFingerprinting.true...{name}='{'0a' * 32}'" for name in ("author-id", "machine-id")
    )
    text = text.replace("<workbook ", f"<workbook{ids} ", 1)
    return text.replace("Customer Churn Overview", "Edited in Tableau Desktop")


@pytest.fixture(scope="module")
def refreshed(tables, tmp_path_factory):
    """A folder in which the data was refreshed behind an edited workbook."""
    folder = tmp_path_factory.mktemp("dashboard")
    saved = as_saved_by_tableau(WORKBOOK.read_text(encoding="utf-8")).encode("utf-8")
    path = folder / WORKBOOK.name
    path.write_bytes(saved)
    expected = {name: float(kpi.python(tables["telco_customers"])) for name, kpi in KPIS.items()}
    refresh = runpy.run_path(str(PROJECT_ROOT / "scripts" / "build_dashboard.py"))["refresh"]
    assert refresh(tables, expected, path) == 0
    return path, saved


def test_refreshing_the_data_never_changes_the_workbook(refreshed):
    path, saved = refreshed
    assert path.read_bytes() == saved
    written = {p.relative_to(path.parent).as_posix() for p in path.parent.rglob("*") if p.is_file()}
    names = ("telco_customers", "telco_model_metrics", "telco_feature_importance")
    data = {f"data/{name}.{suffix}" for name in names for suffix in ("csv", "hyper")}
    assert written == {path.name, path.with_suffix(".twbx").name, "data_dictionary.md", *data}


def test_package_contains_the_edited_workbook_and_every_extract_it_refers_to(refreshed):
    with zipfile.ZipFile(refreshed[0].with_suffix(".twbx")) as archive:
        text = archive.read(WORKBOOK.name).decode("utf-8")
        wanted = {c.get("dbname") for c in ET.fromstring(text).iter("connection") if c.get("class") == "hyper"}
        assert len(wanted) == 3 and wanted <= set(archive.namelist())
    assert "Edited in Tableau Desktop" in text
    assert "C:/Work" not in text and "author-id" not in text and "machine-id" not in text


def test_refresh_writes_nothing_when_a_kpi_does_not_reconcile(tables, tmp_path):
    path = shutil.copy(WORKBOOK, tmp_path)
    expected = {name: float(kpi.python(tables["telco_customers"])) for name, kpi in KPIS.items()}
    refresh = runpy.run_path(str(PROJECT_ROOT / "scripts" / "build_dashboard.py"))["refresh"]
    assert refresh(tables, expected | {"Churn Rate": 0.5}, tmp_path / WORKBOOK.name) == 1
    assert [str(p) for p in tmp_path.iterdir()] == [str(path)]


def test_cleaning_changes_only_paths_and_ids():
    text = WORKBOOK.read_text(encoding="utf-8")
    saved = as_saved_by_tableau(text)
    assert saved.count("C:/Work") == 6 and "machine-id" in saved
    assert portable(saved) == text.replace("Customer Churn Overview", "Edited in Tableau Desktop")
    with pytest.raises(ValueError, match="outside dashboard/data"):
        portable("<zone param='D:/Pictures/logo.png' />")


def test_extracts_hold_the_same_rows_types_and_kpis(refreshed, tables):
    from tableauhyperapi import Connection, HyperProcess, Telemetry

    with HyperProcess(Telemetry.DO_NOT_SEND_USAGE_DATA_TO_TABLEAU, parameters={"log_config": ""}) as hyper:
        for name, table in tables.items():
            with Connection(hyper.endpoint, refreshed[0].parent / "data" / f"{name}.hyper") as connection:
                rows = connection.execute_list_query('SELECT * FROM "Extract"."Extract"')
            stored = pd.DataFrame(rows, columns=list(table))
            pd.testing.assert_frame_equal(
                stored, table.astype({c: str for c in table.select_dtypes("category")}).reset_index(drop=True),
                check_dtype=False,
            )
            if name == "telco_customers":
                for kpi in KPIS.values():
                    assert kpi.python(stored) == pytest.approx(kpi.python(table))
