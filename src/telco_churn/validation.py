"""Validation rules for the Telco customer churn dataset.

``validate`` collects every problem before raising, so one run shows them all.
To check the local CSV, run ``python -m telco_churn.data``.
"""

from math import inf

import pandas as pd
from pandas.api.types import is_numeric_dtype

ID_COLUMN = "Customer ID"
TARGET_COLUMN = "Churn Label"

YES_NO = {"Yes", "No"}

# Allowed values for every categorical column with a fixed set of values.
CATEGORIES: dict[str, set[str]] = {
    "Gender": {"Female", "Male"},
    "Under 30": YES_NO,
    "Senior Citizen": YES_NO,
    "Married": YES_NO,
    "Dependents": YES_NO,
    "Country": {"United States"},
    "State": {"California"},
    "Quarter": {"Q3"},
    "Referred a Friend": YES_NO,
    "Offer": {"None", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"},
    "Phone Service": YES_NO,
    "Multiple Lines": YES_NO,
    "Internet Service": YES_NO,
    "Internet Type": {"None", "Cable", "DSL", "Fiber Optic"},
    "Online Security": YES_NO,
    "Online Backup": YES_NO,
    "Device Protection Plan": YES_NO,
    "Premium Tech Support": YES_NO,
    "Streaming TV": YES_NO,
    "Streaming Movies": YES_NO,
    "Streaming Music": YES_NO,
    "Unlimited Data": YES_NO,
    "Contract": {"Month-to-Month", "One Year", "Two Year"},
    "Paperless Billing": YES_NO,
    "Payment Method": {"Bank Withdrawal", "Credit Card", "Mailed Check"},
    "Customer Status": {"Churned", "Joined", "Stayed"},
    TARGET_COLUMN: YES_NO,
    "Churn Category": {"Attitude", "Competitor", "Dissatisfaction", "Other", "Price"},
}

# Inclusive (minimum, maximum) for every numeric column.
NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "Age": (18, 120),
    "Number of Dependents": (0, inf),
    "Zip Code": (90001, 96162),
    "Latitude": (32, 43),
    "Longitude": (-125, -114),
    "Population": (0, inf),
    "Number of Referrals": (0, inf),
    "Tenure in Months": (0, inf),
    "Avg Monthly Long Distance Charges": (0, inf),
    "Avg Monthly GB Download": (0, inf),
    "Monthly Charge": (0, inf),
    "Total Charges": (0, inf),
    "Total Refunds": (0, inf),
    "Total Extra Data Charges": (0, inf),
    "Total Long Distance Charges": (0, inf),
    "Total Revenue": (0, inf),
    "Satisfaction Score": (1, 5),
    "Churn Score": (0, 100),
    "CLTV": (0, inf),
}

FREE_TEXT = {ID_COLUMN, "City", "Churn Reason"}
REQUIRED_COLUMNS = frozenset(CATEGORIES) | frozenset(NUMERIC_RANGES) | FREE_TEXT

# Blank only because the customer did not churn. No other column may be blank.
CHURN_ONLY_COLUMNS = ("Churn Category", "Churn Reason")

INTERNET_ADDONS = (
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
)

MONEY_TOLERANCE = 0.01


class DataValidationError(ValueError):
    """Raised when the dataset breaks one or more validation rules."""

    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("Dataset validation failed:\n- " + "\n- ".join(issues))


def find_issues(df: pd.DataFrame) -> list[str]:
    """Return a description of every broken rule (empty when the data is valid)."""
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    unexpected = sorted(set(df.columns) - REQUIRED_COLUMNS)
    issues = []
    if missing:
        issues.append(f"Missing required columns: {missing}")
    if unexpected:
        issues.append(f"Unexpected columns: {unexpected}")
    if df.columns.has_duplicates:
        issues.append("Duplicate column names")
    if df.empty:
        issues.append("Dataset has no rows")
    if issues:
        return issues  # The rules below need the full schema.

    issues += _value_issues(df)
    if not issues:
        issues += _consistency_issues(df)  # Needs clean types and values.
    return issues


def validate(df: pd.DataFrame) -> None:
    """Raise ``DataValidationError`` if the data breaks any rule."""
    if issues := find_issues(df):
        raise DataValidationError(issues)


def _value_issues(df: pd.DataFrame) -> list[str]:
    """Check each column on its own."""
    issues = []
    if duplicated := int(df[ID_COLUMN].duplicated().sum()):
        issues.append(f"{ID_COLUMN}: {duplicated} duplicate value(s)")

    for column in sorted(REQUIRED_COLUMNS - set(CHURN_ONLY_COLUMNS)):
        if blanks := int(df[column].isna().sum()):
            issues.append(f"{column}: {blanks} unexpected missing value(s)")

    for column, allowed in CATEGORIES.items():
        if invalid := sorted(set(df[column].dropna()) - allowed, key=str):
            issues.append(f"{column}: invalid value(s) {invalid}")

    for column, (low, high) in NUMERIC_RANGES.items():
        values = df[column]
        if not is_numeric_dtype(values):
            issues.append(f"{column}: expected numbers, found {values.dtype}")
            continue
        outside = values.lt(low) | values.gt(high)
        if outside.any():
            issues.append(f"{column}: {int(outside.sum())} value(s) outside [{low}, {high}]")
    return issues


def _consistency_issues(df: pd.DataFrame) -> list[str]:
    """Check rules that connect several columns."""
    churned = df[TARGET_COLUMN].eq("Yes")
    has_internet = df["Internet Service"].eq("Yes")
    has_phone = df["Phone Service"].eq("Yes")
    expected_revenue = (
        df["Total Charges"]
        - df["Total Refunds"]
        + df["Total Extra Data Charges"]
        + df["Total Long Distance Charges"]
    )

    # Each entry marks the rows that break the rule.
    broken = {
        "Customer Status 'Churned' must match Churn Label 'Yes'": (
            df["Customer Status"].eq("Churned") != churned
        ),
        "Internet Type must be 'None' exactly when there is no internet service": (
            df["Internet Type"].eq("None") == has_internet
        ),
        "Customers without internet cannot have internet add-ons or downloads": (
            ~has_internet
            & (
                df[list(INTERNET_ADDONS)].eq("Yes").any(axis=1)
                | df["Avg Monthly GB Download"].ne(0)
            )
        ),
        "Customers without phone service cannot have phone lines or call charges": (
            ~has_phone
            & (
                df["Multiple Lines"].eq("Yes")
                | df["Avg Monthly Long Distance Charges"].ne(0)
                | df["Total Long Distance Charges"].ne(0)
            )
        ),
        "Total Revenue must equal charges - refunds + extra data + long distance": (
            (df["Total Revenue"] - expected_revenue).abs() > MONEY_TOLERANCE
        ),
        "Under 30 must match Age": df["Under 30"].eq("Yes") != (df["Age"] < 30),
        "Senior Citizen must match Age (65+)": (
            df["Senior Citizen"].eq("Yes") != (df["Age"] >= 65)
        ),
        "Dependents must match Number of Dependents": (
            df["Dependents"].eq("Yes") != (df["Number of Dependents"] > 0)
        ),
        "Referred a Friend must match Number of Referrals": (
            df["Referred a Friend"].eq("Yes") != (df["Number of Referrals"] > 0)
        ),
    }
    for column in CHURN_ONLY_COLUMNS:
        broken[f"{column} must be filled exactly for churned customers"] = (
            df[column].notna() != churned
        )
    return [f"{rule}: {int(rows.sum())} row(s)" for rule, rows in broken.items() if rows.any()]
