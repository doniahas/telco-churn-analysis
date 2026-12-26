"""Segments must cover every customer once, and money must add up."""

import numpy as np
import pandas as pd
import pytest

from telco_churn import business, segmentation
from telco_churn.features import Role, columns_with_role
from telco_churn.modeling import target


def test_every_customer_gets_one_segment(population):
    segment = segmentation.assign_segments(population)
    assert segment.notna().all()
    assert list(segment.cat.categories) == list(segmentation.SEGMENTS)


@pytest.mark.parametrize(
    ("contract", "internet", "tenure", "expected"),
    [
        ("Month-to-Month", "Fiber Optic", 12, "New fiber, monthly"),
        ("Month-to-Month", "Fiber Optic", 13, "Established fiber, monthly"),
        ("Month-to-Month", "Cable", 1, "New DSL/cable, monthly"),
        ("Month-to-Month", "DSL", 40, "Established DSL/cable, monthly"),
        ("Month-to-Month", "None", 40, "Phone only, monthly"),
        ("One Year", "None", 1, "One-year contract"),
        ("Two Year", "Fiber Optic", 70, "Two-year contract"),
    ],
)
def test_segment_rules(customers, contract, internet, tenure, expected):
    row = customers.head(1).assign(
        **{"Contract": contract, "Internet Type": internet, "Tenure in Months": tenure}
    )
    assert segmentation.assign_segments(row).tolist() == [expected]


def test_segments_ignore_churn(population):
    changed = population.assign(**{"Churn Label": "No", "Customer Status": "Stayed"})
    assert segmentation.assign_segments(population).equals(segmentation.assign_segments(changed))


def test_clusters_use_no_target_or_leaking_column(population):
    columns = set(segmentation.cluster_features(population).columns) - {"Add-ons"}
    assert columns <= set(columns_with_role(Role.APPROVED))


def test_kmeans_is_repeatable_and_scored(population):
    features = segmentation.cluster_features(population)
    first = segmentation.fit_kmeans(features, 3).predict(features)
    np.testing.assert_array_equal(first, segmentation.fit_kmeans(features, 3).predict(features))
    table = segmentation.evaluate_kmeans(features, (2, 3), repeats=2)
    assert table.index.tolist() == [2, 3]
    assert table["stability"].between(-1, 1).all()


def test_revenue_exposure_adds_up(population):
    churned = target(population)
    charge = population["Monthly Charge"]
    table = business.revenue_exposure(churned, charge, population["Contract"])
    assert table["customers"].sum() == len(population)
    assert table["churned_charges"].sum() == pytest.approx(charge[churned.eq(1)].sum())
    assert table["share_of_churned_charges"].sum() == pytest.approx(1)


def test_campaign_value_by_hand():
    assumptions = business.Assumptions(10, 0.5, 10, 0.5)
    result = business.campaign_value([1, 1, 0, 0], [20, 40, 20, 20], [True, False, True, False], assumptions)
    # One churner reached: 0.5 x 20 x 10 months x 0.5 margin = 50, minus two contacts of 10.
    assert result["benefit"] == 50
    assert result["net_value"] == 30
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5


def test_contacting_nobody_is_worth_zero():
    assert business.campaign_value([1, 0], [50, 50], [False, False])["net_value"] == 0


def test_break_even_probability():
    assumptions = business.Assumptions(contact_cost=30, effectiveness=0.2, horizon_months=12, margin=0.5)
    assert assumptions.break_even_probability(50) == pytest.approx(0.5)
    assert business.worth_contacting([0.49, 0.51], [50, 50], assumptions).tolist() == [False, True]


def test_risk_bands_include_their_lower_limit():
    bands = business.risk_band(pd.Series([0, 0.19, 0.2, 0.5, 0.75, 1.0]))
    assert bands.tolist() == ["Low", "Low", "Moderate", "High", "Very high", "Very high"]


def test_gains_table_counts_every_customer(population):
    churned = target(population)
    table = business.gains_table(churned, churned + np.linspace(0, 0.1, len(churned)))
    assert table["customers"].sum() == len(population)
    assert table["cumulative_share_of_churners"].iloc[-1] == pytest.approx(1)
    assert table["rate"].iloc[0] == 1  # A perfect ranking puts churners first.
