"""Feature policy: which columns the primary churn model may use, and why.

This is the only place where that decision is made. Every column has exactly one
role, and only ``APPROVED`` columns can enter the primary model. Columns that are
not listed are rejected.
"""

from collections.abc import Iterable
from enum import Enum
from typing import NamedTuple

import pandas as pd


class Role(Enum):
    APPROVED = "Approved predictive feature"
    LEAKAGE = "Confirmed leakage"
    UNCERTAIN = "Uncertain availability at prediction time"
    IDENTIFIER = "Identifier"
    DESCRIPTIVE = "Descriptive analysis only"
    TARGET = "Target"


class Policy(NamedTuple):
    role: Role
    reason: str


_PROFILE = "Customer attribute recorded independently of churn."
_SERVICE = "Subscribed service."
_ACCOUNT = "Account or billing setting."
_SNAPSHOT = "Measured up to the end of the quarter, so churners' values stop when they leave."
_LOCATION = "Too detailed for 7,043 customers; useful for description only."
_CONSTANT = "Same value for every customer."

FEATURE_POLICY: dict[str, Policy] = {
    # Identifier and target
    "Customer ID": Policy(Role.IDENTIFIER, "Unique per customer; carries no signal."),
    "Churn Label": Policy(Role.TARGET, "The outcome to predict."),
    # Confirmed leakage
    "Churn Score": Policy(
        Role.LEAKAGE, "Output of another churn model; its range alone separates many customers."
    ),
    "Customer Status": Policy(Role.LEAKAGE, "'Churned' is the target under another name."),
    "Churn Category": Policy(Role.LEAKAGE, "Exists only after a customer has churned."),
    "Churn Reason": Policy(Role.LEAKAGE, "Exists only after a customer has churned."),
    # Uncertain availability: excluded
    "Satisfaction Score": Policy(
        Role.UNCERTAIN,
        "Collection date unknown; scores 1-2 always churned and 4-5 never did.",
    ),
    "CLTV": Policy(Role.UNCERTAIN, "Modelled value; its formula and inputs are not documented."),
    # Descriptive only
    "Country": Policy(Role.DESCRIPTIVE, _CONSTANT),
    "State": Policy(Role.DESCRIPTIVE, _CONSTANT),
    "Quarter": Policy(Role.DESCRIPTIVE, _CONSTANT),
    "City": Policy(Role.DESCRIPTIVE, _LOCATION),
    "Zip Code": Policy(Role.DESCRIPTIVE, _LOCATION),
    "Latitude": Policy(Role.DESCRIPTIVE, _LOCATION),
    "Longitude": Policy(Role.DESCRIPTIVE, _LOCATION),
    "Population": Policy(Role.DESCRIPTIVE, "Describes the zip code, not the customer."),
    # Approved: customer profile
    "Gender": Policy(Role.APPROVED, _PROFILE),
    "Age": Policy(Role.APPROVED, _PROFILE),
    "Under 30": Policy(Role.APPROVED, "Derived from Age."),
    "Senior Citizen": Policy(Role.APPROVED, "Derived from Age."),
    "Married": Policy(Role.APPROVED, _PROFILE),
    "Dependents": Policy(Role.APPROVED, "Derived from Number of Dependents."),
    "Number of Dependents": Policy(Role.APPROVED, _PROFILE),
    "Referred a Friend": Policy(Role.APPROVED, "Derived from Number of Referrals."),
    "Number of Referrals": Policy(Role.APPROVED, _SNAPSHOT),
    # Approved: services
    "Phone Service": Policy(Role.APPROVED, _SERVICE),
    "Multiple Lines": Policy(Role.APPROVED, _SERVICE),
    "Internet Service": Policy(Role.APPROVED, "Derived from Internet Type."),
    "Internet Type": Policy(Role.APPROVED, _SERVICE),
    "Online Security": Policy(Role.APPROVED, _SERVICE),
    "Online Backup": Policy(Role.APPROVED, _SERVICE),
    "Device Protection Plan": Policy(Role.APPROVED, _SERVICE),
    "Premium Tech Support": Policy(Role.APPROVED, _SERVICE),
    "Streaming TV": Policy(Role.APPROVED, _SERVICE),
    "Streaming Movies": Policy(Role.APPROVED, _SERVICE),
    "Streaming Music": Policy(Role.APPROVED, _SERVICE),
    "Unlimited Data": Policy(Role.APPROVED, _SERVICE),
    # Approved: account and billing
    "Offer": Policy(
        Role.APPROVED, "Last offer accepted; closely tied to tenure and acceptance date unknown."
    ),
    "Contract": Policy(Role.APPROVED, _ACCOUNT),
    "Paperless Billing": Policy(Role.APPROVED, _ACCOUNT),
    "Payment Method": Policy(Role.APPROVED, _ACCOUNT),
    "Monthly Charge": Policy(Role.APPROVED, _ACCOUNT),
    "Tenure in Months": Policy(Role.APPROVED, _SNAPSHOT),
    "Avg Monthly Long Distance Charges": Policy(Role.APPROVED, _SNAPSHOT),
    "Avg Monthly GB Download": Policy(Role.APPROVED, _SNAPSHOT),
    "Total Charges": Policy(Role.APPROVED, _SNAPSHOT),
    "Total Refunds": Policy(Role.APPROVED, _SNAPSHOT),
    "Total Extra Data Charges": Policy(Role.APPROVED, _SNAPSHOT),
    "Total Long Distance Charges": Policy(Role.APPROVED, _SNAPSHOT),
    "Total Revenue": Policy(Role.APPROVED, "Exact sum of the other billing totals. " + _SNAPSHOT),
}

# Approved columns that repeat information held by other approved columns. The
# primary model leaves them out: they add nothing new, make coefficients hard to
# read and count the same fact twice in kNN distances.
REDUNDANT_FEATURES: dict[str, str] = {
    "Under 30": "Age < 30",
    "Senior Citizen": "Age >= 65",
    "Dependents": "Number of Dependents > 0",
    "Referred a Friend": "Number of Referrals > 0",
    "Internet Service": "Internet Type is not 'None'",
    "Total Long Distance Charges": "average long distance charges x tenure",
    "Total Charges": "monthly charge x tenure, almost exactly",
    "Total Revenue": "sum of the billing totals",
}

# Primary features whose value depends on how long the customer stayed or on an
# unknown date. Removed together in a sensitivity analysis.
SNAPSHOT_FEATURES = (
    "Tenure in Months",
    "Number of Referrals",
    "Offer",
    "Avg Monthly Long Distance Charges",
    "Avg Monthly GB Download",
    "Total Refunds",
    "Total Extra Data Charges",
)


class FeaturePolicyError(ValueError):
    """Raised when a column that is not approved would enter the primary model."""


def columns_with_role(role: Role) -> list[str]:
    """Return the columns that have the given role."""
    return [column for column, policy in FEATURE_POLICY.items() if policy.role is role]


def check_model_columns(columns: Iterable[str]) -> None:
    """Raise unless every column is approved or was encoded from an approved one.

    Accepts the names made by ``pandas.get_dummies`` ("Contract_One Year") and
    scikit-learn's ``ColumnTransformer`` ("cat__Contract_One Year"). Call this on
    the final model matrix. It checks names only, so it cannot recognise a
    prohibited column that has been given an approved column's name.
    """
    approved = columns_with_role(Role.APPROVED)
    rejected = []
    for name in map(str, columns):
        source = name.rsplit("__", 1)[-1]
        if any(source == column or source.startswith(f"{column}_") for column in approved):
            continue
        policy = FEATURE_POLICY.get(source)
        rejected.append(f"{name} ({policy.role.value if policy else 'not in the feature policy'})")
    if rejected:
        raise FeaturePolicyError("Not allowed in the primary model: " + "; ".join(rejected))


def select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the approved feature columns, in policy order."""
    approved = columns_with_role(Role.APPROVED)
    if missing := [column for column in approved if column not in df.columns]:
        raise FeaturePolicyError(f"Approved features missing from the data: {missing}")
    return df[approved].copy()


def select_primary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the approved features without the redundant ones: the primary model input."""
    return select_model_features(df).drop(columns=list(REDUNDANT_FEATURES))
