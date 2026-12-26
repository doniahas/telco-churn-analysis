"""Revenue exposure and hypothetical retention scenarios.

Historical figures come straight from the data. Scenario figures depend on the
assumptions below: the company is fictional, so they illustrate a method and are
not real savings.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

RISK_BANDS = {"Low": 0.0, "Moderate": 0.2, "High": 0.5, "Very high": 0.75}


class Assumptions(NamedTuple):
    """Inputs of the retention scenario. None of them can be estimated from the data."""

    contact_cost: float = 40.0  # dollars per contacted customer, including any incentive
    effectiveness: float = 0.20  # share of contacted would-be churners who stay
    horizon_months: int = 12  # how long a saved customer keeps paying
    margin: float = 0.50  # share of the monthly charge that is profit

    def value_if_saved(self, monthly_charge):
        """Profit from keeping one customer for the whole horizon."""
        return monthly_charge * self.horizon_months * self.margin

    def break_even_probability(self, monthly_charge):
        """Churn probability above which contacting a customer is expected to pay off."""
        return self.contact_cost / (self.effectiveness * self.value_if_saved(monthly_charge))


def risk_band(probability) -> pd.Series:
    """Turn churn probabilities into the four risk bands used in the dashboard."""
    edges = [*RISK_BANDS.values(), 1.0000001]
    return pd.cut(probability, edges, labels=list(RISK_BANDS), right=False)


def revenue_exposure(churned: pd.Series, monthly_charge: pd.Series, group: pd.Series):
    """Return the historical monthly charges linked to churned customers, per group."""
    data = pd.DataFrame({"churned": churned, "charge": monthly_charge, "group": group})
    data["lost"] = data["charge"].where(data["churned"].eq(1), 0.0)
    table = data.groupby("group", observed=True).agg(
        customers=("churned", "size"),
        churned=("churned", "sum"),
        monthly_charges=("charge", "sum"),
        churned_charges=("lost", "sum"),
    )
    table["churn_rate"] = table["churned"] / table["customers"]
    table["share_of_customers"] = table["customers"] / table["customers"].sum()
    table["share_of_churned_charges"] = table["churned_charges"] / table["churned_charges"].sum()
    return table


def campaign_value(churned, monthly_charge, contacted, assumptions=Assumptions()) -> dict:
    """Return the hypothetical result of contacting some customers, using observed churn.

    Benefits come only from contacted customers who did churn. Contacting a customer
    who would have stayed costs money and changes nothing.
    """
    churned, charge = np.asarray(churned), np.asarray(monthly_charge, float)
    contacted = np.asarray(contacted, bool)
    reached = contacted & (churned == 1)
    benefit = assumptions.effectiveness * assumptions.value_if_saved(charge[reached]).sum()
    cost = assumptions.contact_cost * contacted.sum()
    return {
        "contacted": int(contacted.sum()),
        "churners_reached": int(reached.sum()),
        "precision": float(reached.sum() / contacted.sum()) if contacted.any() else 0.0,
        "recall": float(reached.sum() / (churned == 1).sum()),
        "cost": float(cost),
        "benefit": float(benefit),
        "net_value": float(benefit - cost),
    }


def worth_contacting(probability, monthly_charge, assumptions=Assumptions()) -> np.ndarray:
    """Select customers whose expected benefit is larger than the contact cost."""
    return np.asarray(probability) > assumptions.break_even_probability(np.asarray(monthly_charge))


def value_by_threshold(churned, monthly_charge, probability, assumptions=Assumptions()):
    """Return the campaign result for each probability threshold from 0.05 to 0.95."""
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    rows = {
        t: campaign_value(churned, monthly_charge, np.asarray(probability) >= t, assumptions)
        for t in thresholds
    }
    return pd.DataFrame(rows).T.rename_axis("threshold")


def gains_table(churned, probability, groups: int = 10) -> pd.DataFrame:
    """Rank customers by risk and return churn, lift and captured churners per equal group."""
    data = pd.DataFrame({"churned": np.asarray(churned), "p": np.asarray(probability)})
    order = data["p"].rank(method="first", ascending=False)
    data["group"] = np.ceil(order * groups / len(data)).astype(int)
    table = data.groupby("group").agg(
        customers=("churned", "size"), churned=("churned", "sum"), predicted=("p", "mean")
    )
    table["rate"] = table["churned"] / table["customers"]
    table["lift"] = table["rate"] / data["churned"].mean()
    table["cumulative_share_of_churners"] = table["churned"].cumsum() / table["churned"].sum()
    return table
