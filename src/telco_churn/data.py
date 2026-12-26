"""Load the Telco customer churn dataset from any working directory.

Run ``python -m telco_churn.data`` to check the local CSV.
"""

import hashlib
from pathlib import Path

import pandas as pd

from telco_churn.validation import find_issues, validate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "telco.csv"

# Identifies the exact file every reported result is based on.
EXPECTED_SHA256 = "f056d152686daf076f0b18a84b5d61f0c14d04121c989e06ca64fa94544712d3"
EXPECTED_SHAPE = (7043, 50)


def sha256_of(path: str | Path) -> str:
    """Return the SHA-256 checksum of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_telco(path: str | Path | None = None, *, check: bool = True) -> pd.DataFrame:
    """Load the dataset and, by default, validate it.

    ``Offer`` and ``Internet Type`` use the text "None" for "no offer" and "no
    internet service". pandas would normally turn that into a missing value, so
    only blank cells are treated as missing here.

    Raises:
        FileNotFoundError: the CSV is not at ``path`` (default: project root).
        DataValidationError: the data breaks a rule in ``validation.py``.
    """
    path = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "The raw data is not distributed with this repository. "
            "See 'Dataset' in README.md."
        )
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    if check:
        validate(df)
    return df


def main() -> int:
    """Check that the local CSV is the exact expected file, and report the result."""
    try:
        df = load_telco(check=False)
    except FileNotFoundError as error:
        print(error)
        return 1

    issues = find_issues(df)
    if df.shape != EXPECTED_SHAPE:
        issues.append(f"Shape is {df.shape}, expected {EXPECTED_SHAPE}")
    checksum = sha256_of(DEFAULT_DATA_PATH)
    if checksum != EXPECTED_SHA256:
        issues.append(f"SHA-256 differs from the expected {EXPECTED_SHA256}")

    print(f"File:    {DEFAULT_DATA_PATH.name}")
    print(f"Shape:   {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"SHA-256: {checksum}")
    if issues:
        print("Result:  FAILED\n- " + "\n- ".join(issues))
        return 1
    print("Result:  PASSED (checksum, shape, schema and consistency rules)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
