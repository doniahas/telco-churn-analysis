"""Synthetic customers, so the tests run without the real dataset."""

import re
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest


def make_customer(number: int, **changes) -> dict:
    """Return one invented, internally consistent customer with fiber and phone."""
    customer = {
        "Customer ID": f"TEST-{number:04d}",
        "Gender": "Female",
        "Age": 40,
        "Under 30": "No",
        "Senior Citizen": "No",
        "Married": "Yes",
        "Dependents": "No",
        "Number of Dependents": 0,
        "Country": "United States",
        "State": "California",
        "City": "Testville",
        "Zip Code": 90001,
        "Latitude": 34.0,
        "Longitude": -118.0,
        "Population": 1000,
        "Quarter": "Q3",
        "Referred a Friend": "Yes",
        "Number of Referrals": 2,
        "Tenure in Months": 10,
        "Offer": "Offer D",
        "Phone Service": "Yes",
        "Avg Monthly Long Distance Charges": 5.0,
        "Multiple Lines": "No",
        "Internet Service": "Yes",
        "Internet Type": "Fiber Optic",
        "Avg Monthly GB Download": 20,
        "Online Security": "No",
        "Online Backup": "Yes",
        "Device Protection Plan": "No",
        "Premium Tech Support": "No",
        "Streaming TV": "Yes",
        "Streaming Movies": "No",
        "Streaming Music": "No",
        "Unlimited Data": "Yes",
        "Contract": "Month-to-Month",
        "Paperless Billing": "Yes",
        "Payment Method": "Credit Card",
        "Monthly Charge": 80.0,
        "Total Charges": 800.0,
        "Total Refunds": 10.0,
        "Total Extra Data Charges": 20,
        "Total Long Distance Charges": 50.0,
        "Total Revenue": 860.0,
        "Satisfaction Score": 4,
        "Customer Status": "Stayed",
        "Churn Label": "No",
        "Churn Score": 30,
        "CLTV": 4000,
        "Churn Category": None,
        "Churn Reason": None,
    }
    unknown = set(changes) - set(customer)
    assert not unknown, f"Unknown columns: {unknown}"
    return customer | changes


CHURNED = {
    "Customer Status": "Churned",
    "Churn Label": "Yes",
    "Churn Score": 85,
    "Satisfaction Score": 2,
    "Churn Category": "Price",
    "Churn Reason": "Price too high",
}

PHONE_ONLY = {
    "Internet Service": "No",
    "Internet Type": "None",
    "Avg Monthly GB Download": 0,
    "Online Backup": "No",
    "Streaming TV": "No",
    "Unlimited Data": "No",
    "Offer": "None",
}

INTERNET_ONLY = {
    "Phone Service": "No",
    "Avg Monthly Long Distance Charges": 0.0,
    "Total Long Distance Charges": 0.0,
    "Total Revenue": 810.0,
    "Internet Type": "DSL",
}


@pytest.fixture
def customers() -> pd.DataFrame:
    """Four valid customers: a stayer, a churner, phone only and internet only."""
    return pd.DataFrame(
        [
            make_customer(1),
            make_customer(2, **CHURNED),
            make_customer(3, **PHONE_ONLY),
            make_customer(4, **INTERNET_ONLY),
        ]
    )


@pytest.fixture
def customers_csv(customers, tmp_path):
    """The same customers saved as a CSV file."""
    path = tmp_path / "customers.csv"
    customers.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def population() -> pd.DataFrame:
    """400 invented customers whose churn depends on contract, tenure and internet type."""
    rng = np.random.default_rng(0)
    rows = []
    for number in range(400):
        contract = str(rng.choice(["Month-to-Month", "One Year", "Two Year"], p=[0.5, 0.25, 0.25]))
        internet = str(rng.choice(["Fiber Optic", "DSL", "Cable", "None"]))
        tenure = int(rng.integers(1, 73))
        charge = float(np.round(rng.uniform(40, 110) if internet != "None" else 20, 2))
        total = round(charge * tenure, 2)
        details = {
            "Contract": contract,
            "Tenure in Months": tenure,
            "Age": int(rng.integers(30, 64)),
            "Gender": str(rng.choice(["Female", "Male"])),
            "Monthly Charge": charge,
            "Total Charges": total,
            "Total Refunds": 0.0,
            "Total Extra Data Charges": 0,
            "Total Long Distance Charges": round(5.0 * tenure, 2),
            "Total Revenue": round(total + 5.0 * tenure, 2),
        }
        base = PHONE_ONLY if internet == "None" else {}
        risk = 0.05 + 0.5 * (contract == "Month-to-Month") + 0.3 * (tenure < 13)
        outcome = CHURNED if rng.random() < risk else {}
        rows.append(
            make_customer(number, **(base | {"Internet Type": internet} | details | outcome))
        )
    return pd.DataFrame(rows)


def tableau_value(root, name: str, table: pd.DataFrame, where: str = "", **parameters) -> float:
    """Calculate a KPI from its Tableau formula in the workbook XML, translated to SQL.

    The formula, the calculated fields inside it and the parameter values come from ``root``.
    ``where`` is a fixed filter such as "Score Source = Held-out". ``parameters`` replaces
    parameter values, like the sliders do.
    """
    main = root.find("datasources/datasource[@name='federated.telco_customers']")
    calculated = {
        column.get("name"): (column.get("caption"), column.find("calculation").get("formula"))
        for column in main.findall("column")
        if column.find("calculation") is not None
    }
    values = {
        column.get("name"): float(parameters.get(column.get("caption"), column.get("value")))
        for column in root.findall("datasources/datasource[@name='Parameters']/column")
    }

    def field(match) -> str:
        token = match.group()
        return f"({sql(calculated[token][1])})" if token in calculated else f'"{token[1:-1]}"'

    def sql(formula: str) -> str:
        formula = re.sub(r"\[Parameters\]\.(\[[^\]]+\])", lambda m: str(values[m[1]]), formula)
        return re.sub(r"\[[^\]]+\]", field, re.sub(r"\bIF\b", "CASE WHEN", formula))

    if where:
        column, value = where.split(" = ")
        table = table[table[column].astype(str).eq(value)]
    formula = next(formula for caption, formula in calculated.values() if caption == name)
    # SQLite drops the remainder when it divides whole numbers. Tableau does not.
    data = table.astype({c: float if table[c].dtype.kind in "iuf" else str for c in table})
    with closing(sqlite3.connect(":memory:")) as connection:
        data.to_sql("customers", connection, index=False)
        return float(connection.execute(f"SELECT {sql(formula)} FROM customers").fetchone()[0])
