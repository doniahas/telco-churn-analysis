"""Loading and path handling, plus checks on the real dataset when it is present."""

import subprocess
import sys

import pytest

from telco_churn import data
from telco_churn.features import select_model_features
from telco_churn.validation import DataValidationError

needs_dataset = pytest.mark.skipif(
    not data.DEFAULT_DATA_PATH.is_file(),
    reason="telco.csv is not distributed with the repository (see README)",
)


def test_load_returns_every_row_and_column(customers_csv):
    assert data.load_telco(customers_csv).shape == (4, 50)


def test_text_none_is_kept_as_a_category(customers_csv):
    df = data.load_telco(customers_csv)
    assert df.loc[2, "Internet Type"] == "None"
    assert df.loc[2, "Offer"] == "None"


def test_blank_churn_reason_is_missing(customers_csv):
    df = data.load_telco(customers_csv)
    assert df["Churn Reason"].isna().tolist() == [True, False, True, True]


def test_invalid_file_is_rejected_unless_check_is_off(customers, tmp_path):
    customers.loc[0, "Churn Label"] = "Maybe"
    path = tmp_path / "invalid.csv"
    customers.to_csv(path, index=False)
    with pytest.raises(DataValidationError):
        data.load_telco(path)
    assert len(data.load_telco(path, check=False)) == 4


def test_missing_file_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        data.load_telco(tmp_path / "absent.csv")


def test_relative_and_text_paths(customers_csv, monkeypatch):
    monkeypatch.chdir(customers_csv.parent)
    assert len(data.load_telco(customers_csv.name)) == 4


def test_default_path_does_not_depend_on_working_directory(tmp_path):
    """Run in a new process that starts in an unrelated directory."""
    code = "from telco_churn.data import DEFAULT_DATA_PATH; print(DEFAULT_DATA_PATH)"
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert result.stdout.strip() == str(data.DEFAULT_DATA_PATH)
    assert (data.DEFAULT_DATA_PATH.parent / "pyproject.toml").is_file()


def test_checksum(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert data.sha256_of(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


@needs_dataset
def test_real_dataset_is_the_expected_file():
    assert data.sha256_of(data.DEFAULT_DATA_PATH) == data.EXPECTED_SHA256


@needs_dataset
def test_real_dataset_is_valid():
    df = data.load_telco()
    assert df.shape == data.EXPECTED_SHAPE
    assert df["Churn Label"].value_counts().to_dict() == {"No": 5174, "Yes": 1869}
    assert df["Internet Type"].eq("None").sum() == 1526
    assert df["Offer"].eq("None").sum() == 3877
    assert df["Churn Reason"].isna().sum() == 5174


@needs_dataset
def test_model_features_have_no_missing_values():
    features = select_model_features(data.load_telco())
    assert features.shape == (7043, 34)
    assert not features.isna().any(axis=None)
