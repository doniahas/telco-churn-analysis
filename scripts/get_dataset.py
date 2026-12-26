"""Get telco.csv, verify its checksum and save it in the project root.

    python scripts/get_dataset.py                  download from Kaggle
    python scripts/get_dataset.py archive.zip      use a file you already have (.zip or .csv)

The file is saved only if its SHA-256 checksum matches. Git ignores it.
"""

import io
import sys
import urllib.request
import zipfile
from hashlib import sha256
from pathlib import Path

from telco_churn.data import DEFAULT_DATA_PATH, EXPECTED_SHA256

PAGE = "https://www.kaggle.com/datasets/alfathterry/telco-customer-churn-11-1-3"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/alfathterry/telco-customer-churn-11-1-3"


def read_source(source: str | None) -> bytes:
    """Return the bytes of a local file, or of the Kaggle download."""
    if source:
        return Path(source).read_bytes()
    with urllib.request.urlopen(DOWNLOAD, timeout=60) as response:
        return response.read()


def main() -> int:
    try:
        content = read_source(sys.argv[1] if len(sys.argv) > 1 else None)
    except OSError as error:
        print(f"Could not read the dataset: {error}")
        print(f"Allow access to www.kaggle.com, or download it from {PAGE} and pass the file to this script.")
        return 1

    if zipfile.is_zipfile(io.BytesIO(content)):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            content = archive.read("telco.csv")

    checksum = sha256(content).hexdigest()
    if checksum != EXPECTED_SHA256:
        print(f"Checksum mismatch, nothing saved.\nExpected {EXPECTED_SHA256}\nFound    {checksum}")
        return 1
    DEFAULT_DATA_PATH.write_bytes(content)
    print(f"Saved {DEFAULT_DATA_PATH.name} ({len(content):,} bytes). Checksum verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
