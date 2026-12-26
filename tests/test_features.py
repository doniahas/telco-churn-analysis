"""The feature policy must keep leaking columns out of the primary model."""

import pandas as pd
import pytest
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telco_churn.features import (
    FEATURE_POLICY,
    FeaturePolicyError,
    Role,
    check_model_columns,
    columns_with_role,
    select_model_features,
)
from telco_churn.validation import REQUIRED_COLUMNS

# Written out here on purpose: editing the policy alone must not pass the tests.
PROHIBITED = [
    "Customer ID",
    "Churn Label",
    "Churn Score",
    "Satisfaction Score",
    "Customer Status",
    "Churn Category",
    "Churn Reason",
    "CLTV",
]


def test_every_column_has_a_policy():
    assert set(FEATURE_POLICY) == REQUIRED_COLUMNS
    assert all(policy.reason for policy in FEATURE_POLICY.values())


def test_number_of_columns_per_role():
    counts = {role: len(columns_with_role(role)) for role in Role}
    assert counts == {
        Role.APPROVED: 34,
        Role.LEAKAGE: 4,
        Role.UNCERTAIN: 2,
        Role.IDENTIFIER: 1,
        Role.DESCRIPTIVE: 8,
        Role.TARGET: 1,
    }


@pytest.mark.parametrize("column", PROHIBITED)
def test_prohibited_column_is_never_selected(customers, column):
    assert FEATURE_POLICY[column].role is not Role.APPROVED
    assert column not in select_model_features(customers).columns


@pytest.mark.parametrize("column", PROHIBITED)
@pytest.mark.parametrize("name", ["{}", "{}_Yes", "num__{}", "cat__{}_Churned"])
def test_prohibited_column_is_rejected_raw_and_encoded(column, name):
    with pytest.raises(FeaturePolicyError, match=column):
        check_model_columns(["Contract", name.format(column)])


@pytest.mark.parametrize("column", ["City", "Latitude", "Quarter", "New Feature", "Age2"])
def test_descriptive_and_unknown_columns_are_rejected(column):
    with pytest.raises(FeaturePolicyError):
        check_model_columns([column])


def test_selected_features_are_an_independent_copy(customers):
    features = select_model_features(customers)
    check_model_columns(features.columns)
    features["Age"] = 0
    assert customers["Age"].ne(0).all()


def test_missing_approved_feature_is_reported(customers):
    with pytest.raises(FeaturePolicyError, match="Contract"):
        select_model_features(customers.drop(columns="Contract"))


def test_encoded_approved_features_pass(customers):
    features = select_model_features(customers)
    check_model_columns(pd.get_dummies(features).columns)

    numeric = features.select_dtypes("number").columns
    encoder = make_column_transformer(
        (StandardScaler(), numeric), (OneHotEncoder(), features.columns.difference(numeric))
    )
    encoder.fit(features)
    check_model_columns(encoder.get_feature_names_out())


def test_scores_that_reveal_the_outcome_are_rejected(customers):
    """One prohibited column among valid ones is enough to stop a model."""
    with pytest.raises(FeaturePolicyError) as error:
        check_model_columns(["Age", "Satisfaction Score", "Churn Score", "CLTV"])
    for column in ("Satisfaction Score", "Churn Score", "CLTV"):
        assert column in str(error.value)
    assert "Age" not in str(error.value)
