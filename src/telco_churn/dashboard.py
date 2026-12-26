"""Data, KPIs and documentation for the Tableau dashboard.

The CSV files hold one row per customer, without ID or location. Git ignores them.
"""

from collections.abc import Callable
from typing import NamedTuple

import pandas as pd

from telco_churn.business import Assumptions, risk_band
from telco_churn.data import PROJECT_ROOT
from telco_churn.modeling import target
from telco_churn.segmentation import SEGMENTS, addon_count, assign_segments

DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
DATA_DIR = DASHBOARD_DIR / "data"

TENURE_BANDS = ["0-3 months", "4-12 months", "13-24 months", "25-48 months", "49-72 months"]
SUPPORT_LEVELS = ["Neither", "One of them", "Both", "No internet"]

# Field name -> description. This is also the exact column order of the customer file.
CUSTOMER_FIELDS = {
    "Customers": "Always 1. Sum it to count customers.",
    "Churned": "1 if the customer churned, otherwise 0.",
    "Churn Status": "Churned or Retained.",
    "Customer Status": "Churned, Stayed or Joined (at most 3 months of tenure).",
    "Contract": "Month-to-Month, One Year or Two Year.",
    "Internet Type": "Fiber Optic, Cable, DSL or No internet.",
    "Tenure (Months)": "Months with the company at the end of the quarter, or when the customer left.",
    "Tenure Band": "Tenure in five groups.",
    "Segment": "One of the seven business segments (notebook 4).",
    "Age Group": "Under 30, 30-64 or 65+.",
    "Dependents": "Yes or No.",
    "Payment Method": "Bank Withdrawal, Credit Card or Mailed Check.",
    "Offer": "Last marketing offer accepted, or No offer.",
    "Support Add-ons": "How many of online security and premium tech support the customer has.",
    "Internet Add-ons": "Number of internet add-ons, 0 to 8.",
    "Monthly Charge": "Current monthly charge in dollars.",
    "Churned Monthly Charge": "Monthly charge if the customer churned, otherwise 0. Observed, historical.",
    "Churn Probability": "MODEL ESTIMATE between 0 and 1, from a model that never saw this customer.",
    "Risk Band": "MODEL ESTIMATE. Low below 20%, Moderate below 50%, High below 75%, Very high above.",
    "Score Source": "Out-of-fold (training customers) or Held-out (test customers).",
}
METRIC_FIELDS = {
    "Model": "Model name.",
    "Metric": "Metric name.",
    "Value": "Metric value.",
    "Evaluation": "Held-out test set, or Nested cross-validation (mean of 5 folds).",
    "Selected": "Yes for the chosen model.",
}
IMPORTANCE_FIELDS = {
    "Feature": "Input feature, with one-hot columns combined.",
    "Mean Absolute SHAP": "Average size of the feature's contribution, in log-odds, on held-out customers.",
    "Permutation Importance": "Fall in average precision when the feature is shuffled, on held-out customers.",
}
FIELDS = {
    "telco_customers": CUSTOMER_FIELDS,
    "telco_model_metrics": METRIC_FIELDS,
    "telco_feature_importance": IMPORTANCE_FIELDS,
}


def customer_table(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Return the customer-level dashboard data. ``scores`` comes from ``score_customers``."""
    churned = target(df)
    support = df[["Online Security", "Premium Tech Support"]].eq("Yes").sum(axis=1)
    no_internet = df["Internet Type"].eq("None")
    probability = scores["probability"].round(6)
    table = pd.DataFrame(
        {
            "Customers": 1,
            "Churned": churned,
            "Churn Status": churned.map({1: "Churned", 0: "Retained"}),
            "Customer Status": df["Customer Status"],
            "Contract": df["Contract"],
            "Internet Type": df["Internet Type"].replace("None", "No internet"),
            "Tenure (Months)": df["Tenure in Months"],
            "Tenure Band": pd.cut(df["Tenure in Months"], [0, 3, 12, 24, 48, 72], labels=TENURE_BANDS),
            "Segment": assign_segments(df),
            "Age Group": pd.cut(df["Age"], [0, 29, 64, 120], labels=["Under 30", "30-64", "65+"]),
            "Dependents": df["Dependents"],
            "Payment Method": df["Payment Method"],
            "Offer": df["Offer"].replace("None", "No offer"),
            "Support Add-ons": support.map(dict(enumerate(SUPPORT_LEVELS))).mask(
                no_internet, "No internet"
            ),
            "Internet Add-ons": addon_count(df),
            "Monthly Charge": df["Monthly Charge"],
            "Churned Monthly Charge": df["Monthly Charge"].where(churned.eq(1), 0.0),
            "Churn Probability": probability,
            "Risk Band": risk_band(probability),
            "Score Source": scores["source"],
        }
    )
    return table[list(CUSTOMER_FIELDS)]


METRIC_NAMES = {
    "roc_auc": "ROC AUC",
    "average_precision": "Average precision",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
}


def metric_table(modeling: dict) -> pd.DataFrame:
    """Return model metrics in long form, from the saved modelling results."""
    selected = modeling["decisions"]["model"]
    rows = [
        (row["index"], name, row[key], "Held-out test set")
        for row in modeling["test"]
        for key, name in METRIC_NAMES.items()
    ]
    rows += [
        (model, name, metrics[key]["mean"], "Nested cross-validation")
        for model, metrics in modeling["nested_cv"].items()
        for key, name in METRIC_NAMES.items()
    ]
    table = pd.DataFrame(rows, columns=["Model", "Metric", "Value", "Evaluation"])
    return table.assign(Selected=table["Model"].eq(selected).map({True: "Yes", False: "No"}))


def importance_table(modeling: dict) -> pd.DataFrame:
    """Return feature importance from the saved modelling results."""
    table = pd.DataFrame(modeling["importance"])[["feature", "shap", "permutation"]]
    return table.set_axis(list(IMPORTANCE_FIELDS), axis=1)


# --- KPIs: calculated here on the exported data, and in the workbook with Tableau formulas -----


class Kpi(NamedTuple):
    dashboard: str
    python: Callable[[pd.DataFrame], float]  # the Tableau calculation, on the exported file
    kind: str  # "count", "percent" or "money"
    status: str  # "Observed", "Model estimate" or "Hypothetical"
    filter: str = ""


# Workbook parameter -> field of ``Assumptions``.
PARAMETERS = {
    "Contact Cost": "contact_cost",
    "Effectiveness": "effectiveness",
    "Horizon (Months)": "horizon_months",
    "Margin": "margin",
}
BASE = Assumptions()


def _held_out(t: pd.DataFrame) -> pd.DataFrame:
    return t[t["Score Source"].eq("Held-out")]


def _contacted(t: pd.DataFrame) -> pd.DataFrame:
    t = _held_out(t)
    value = BASE.effectiveness * t["Monthly Charge"] * BASE.horizon_months * BASE.margin
    return t[t["Churn Probability"] * value > BASE.contact_cost]


def _benefit(t: pd.DataFrame) -> float:
    lost = _contacted(t)["Churned Monthly Charge"].sum()
    return lost * BASE.effectiveness * BASE.horizon_months * BASE.margin


_TEST_ONLY = "Score Source = Held-out"
_RETAINED = "Churn Status = Retained"

KPIS: dict[str, Kpi] = {
    "Total Customers": Kpi("1", lambda t: len(t), "count", "Observed"),
    "Churned Customers": Kpi("1", lambda t: t["Churned"].sum(), "count", "Observed"),
    "Churn Rate": Kpi("1, 2", lambda t: t["Churned"].mean(), "percent", "Observed"),
    "Monthly Charges Lost": Kpi(
        "1, 2", lambda t: t["Churned Monthly Charge"].sum(), "money", "Observed"
    ),
    "Share of Charges Lost": Kpi(
        "1",
        lambda t: t["Churned Monthly Charge"].sum() / t["Monthly Charge"].sum(),
        "percent",
        "Observed",
    ),
    "Average Predicted Risk": Kpi(
        "3",
        lambda t: _held_out(t)["Churn Probability"].mean(),
        "percent",
        "Model estimate",
        _TEST_ONLY,
    ),
    "Risk-Weighted Charges": Kpi(
        "3",
        lambda t: t.loc[t["Churned"].eq(0), "Churn Probability"].mul(t["Monthly Charge"]).sum(),
        "money",
        "Model estimate",
        _RETAINED,
    ),
    "Contacted Customers": Kpi(
        "3", lambda t: len(_contacted(t)), "count", "Hypothetical", _TEST_ONLY
    ),
    "Campaign Cost": Kpi(
        "3",
        lambda t: len(_contacted(t)) * BASE.contact_cost,
        "money",
        "Hypothetical",
        _TEST_ONLY,
    ),
    "Campaign Benefit": Kpi("3", _benefit, "money", "Hypothetical", _TEST_ONLY),
    "Net Value": Kpi(
        "3",
        lambda t: _benefit(t) - len(_contacted(t)) * BASE.contact_cost,
        "money",
        "Hypothetical",
        _TEST_ONLY,
    ),
}


def expected_kpis(exploration: dict, business: dict) -> dict[str, float]:
    """Return the same KPIs as calculated independently by the notebooks."""
    total = business["historical"]
    rule = next(r for r in business["scenario"] if r["policy"] == "Expected benefit above cost")
    current = next(
        r for r in business["current_customers"] if r["segment"] == "All current customers"
    )
    bands = pd.DataFrame(business["risk_bands_test"])
    return {
        "Total Customers": exploration["customers"],
        "Churned Customers": exploration["churned"],
        "Churn Rate": exploration["churn_rate"],
        "Monthly Charges Lost": total["churned_charges"],
        "Share of Charges Lost": exploration["revenue"]["share_monthly_charges_churned"],
        "Average Predicted Risk": (bands["predicted"] * bands["customers"]).sum()
        / bands["customers"].sum(),
        "Risk-Weighted Charges": current["risk_weighted_charges"],
        "Contacted Customers": rule["contacted"],
        "Campaign Cost": rule["cost"],
        "Campaign Benefit": rule["benefit"],
        "Net Value": rule["net_value"],
    }


def reconcile(table: pd.DataFrame, expected: dict[str, float]) -> pd.DataFrame:
    """Compare each KPI on the exported file with the notebook result."""
    rows = {name: (float(kpi.python(table)), float(expected[name])) for name, kpi in KPIS.items()}
    result = pd.DataFrame(rows, index=["dashboard_data", "notebooks"]).T
    result["match"] = (result["dashboard_data"] - result["notebooks"]).abs() <= (
        result["notebooks"].abs() * 1e-5
    )
    return result


def show(value: float, kind: str) -> str:
    """Format a KPI value for people."""
    if kind == "percent":
        return f"{value:.1%}"
    if kind == "money":
        return f"{'-' if value < 0 else ''}${abs(value):,.0f}"
    return f"{value:,.0f}"


def documentation(
    result: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    formulas: dict[str, str],
    parameters: dict[str, float],
) -> str:
    """Return the field dictionary, KPI formulas and reconciliation as Markdown.

    ``formulas`` and ``parameters`` come from the workbook (``telco_churn.workbook``).
    """
    lines = [
        "# Dashboard data: fields, KPIs and reconciliation",
        "",
        "Generated by `scripts/build_dashboard.py`.",
        "",
        "## KPI formulas and reconciliation",
        "",
        "The *Tableau formula* column is read from the workbook. "
        "The *dashboard data* column repeats each calculation in Python on the exported data. "
        "The *notebooks* column is the value calculated independently in the notebooks. "
        "Automated tests also translate the Tableau formulas in the workbook to SQL, run them and "
        "compare the results.",
        "",
        "| KPI | Type | Dashboard | Filter | Tableau formula | Dashboard data | Notebooks | Match |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for name, row in result.iterrows():
        kpi = KPIS[name]
        lines.append(
            f"| {name} | {kpi.status} | {kpi.dashboard} | {kpi.filter or 'None'} | `{formulas[name]}` "
            f"| {show(row['dashboard_data'], kpi.kind)} | {show(row['notebooks'], kpi.kind)} "
            f"| {'Yes' if row['match'] else '**NO**'} |"
        )
    lines += [
        "",
        f"`[Contact]` is a calculated field: `{formulas['Contact']}`",
        "",
        "The hypothetical KPIs use the default parameter values: "
        + ", ".join(f"{name} = {value:g}" for name, value in parameters.items())
        + ".",
    ]
    for file, fields in FIELDS.items():
        rows, columns = tables[file].shape
        lines += ["", f"## `{file}.csv` ({rows:,} rows, {columns} columns)", ""]
        lines += ["| Field | Meaning |", "|---|---|"]
        lines += [f"| {field} | {meaning} |" for field, meaning in fields.items()]
    lines += ["", "**Segment rules**", "", "| Segment | Rule |", "|---|---|"]
    lines += [f"| {name} | {rule} |" for name, rule in SEGMENTS.items()]
    return "\n".join(lines) + "\n"
