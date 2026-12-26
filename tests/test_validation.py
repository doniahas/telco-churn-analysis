"""Each test breaks one rule in valid data and expects that rule to be reported."""

import pytest

from telco_churn.validation import (
    REQUIRED_COLUMNS,
    DataValidationError,
    find_issues,
    validate,
)


def test_valid_data_passes(customers):
    assert find_issues(customers) == []
    validate(customers)


def test_schema_has_50_columns(customers):
    assert len(REQUIRED_COLUMNS) == 50
    assert set(customers.columns) == REQUIRED_COLUMNS


@pytest.mark.parametrize("column", ["Customer ID", "Churn Label", "Contract", "Monthly Charge"])
def test_missing_required_column(customers, column):
    with pytest.raises(DataValidationError, match=f"Missing required columns.*{column}"):
        validate(customers.drop(columns=column))


def test_unexpected_column(customers):
    with pytest.raises(DataValidationError, match="Unexpected columns.*Extra"):
        validate(customers.assign(Extra=1))


def test_empty_data(customers):
    with pytest.raises(DataValidationError, match="no rows"):
        validate(customers.head(0))


@pytest.mark.parametrize("value", ["yes", "Maybe", "1", ""])
def test_invalid_target_value(customers, value):
    customers.loc[0, "Churn Label"] = value
    with pytest.raises(DataValidationError, match="Churn Label: invalid"):
        validate(customers)


def test_missing_target_value(customers):
    customers.loc[0, "Churn Label"] = None
    with pytest.raises(DataValidationError, match="Churn Label: 1 unexpected missing"):
        validate(customers)


def test_duplicate_customer_id(customers):
    customers.loc[1, "Customer ID"] = customers.loc[0, "Customer ID"]
    with pytest.raises(DataValidationError, match="Customer ID: 1 duplicate"):
        validate(customers)


def test_text_in_numeric_column(customers):
    customers["Total Charges"] = customers["Total Charges"].astype(object)
    customers.loc[0, "Total Charges"] = "unknown"
    with pytest.raises(DataValidationError, match="Total Charges: expected numbers"):
        validate(customers)


@pytest.mark.parametrize(("column", "value"), [("Monthly Charge", -1), ("Satisfaction Score", 6)])
def test_number_out_of_range(customers, column, value):
    customers.loc[0, column] = value
    with pytest.raises(DataValidationError, match=f"{column}: 1 value"):
        validate(customers)


# Rows: 0 = stayed, 1 = churned, 2 = phone only, 3 = internet only.
@pytest.mark.parametrize(
    ("row", "column", "value", "message"),
    [
        (0, "Churn Reason", "Moved", "Churn Reason must be filled"),
        (1, "Churn Reason", None, "Churn Reason must be filled"),
        (1, "Churn Category", None, "Churn Category must be filled"),
        (0, "Internet Type", "None", "Internet Type must be 'None'"),
        (2, "Internet Type", "DSL", "Internet Type must be 'None'"),
        (0, "Internet Type", None, "Internet Type: 1 unexpected missing"),
        (0, "Offer", None, "Offer: 1 unexpected missing"),
        (2, "Online Security", "Yes", "without internet"),
        (3, "Multiple Lines", "Yes", "without phone"),
        (0, "Customer Status", "Churned", "Customer Status 'Churned'"),
        (0, "Total Revenue", 861.0, "Total Revenue must equal"),
        (0, "Under 30", "Yes", "Under 30 must match"),
        (0, "Senior Citizen", "Yes", "Senior Citizen must match"),
        (0, "Dependents", "Yes", "Dependents must match"),
        (0, "Referred a Friend", "No", "Referred a Friend must match"),
    ],
)
def test_broken_consistency_rule(customers, row, column, value, message):
    customers.loc[row, column] = value
    issues = find_issues(customers)
    assert len(issues) == 1, issues
    assert message in issues[0]


def test_all_problems_are_reported_together(customers):
    customers.loc[0, "Churn Label"] = "Maybe"
    customers.loc[1, "Gender"] = "?"
    with pytest.raises(DataValidationError) as error:
        validate(customers)
    assert len(error.value.issues) == 2
