"""Statistics are checked against values that can be worked out by hand or with SciPy."""

import numpy as np
import pandas as pd
import pytest

from telco_churn import inference


@pytest.fixture
def two_groups():
    """30 of 100 churned with the service, 20 of 100 without."""
    exposed = pd.Series([True] * 100 + [False] * 100)
    churned = pd.Series([1] * 30 + [0] * 70 + [1] * 20 + [0] * 80)
    return churned, exposed


def test_churn_rates(two_groups):
    churned, exposed = two_groups
    table = inference.churn_rates(churned, exposed.map({True: "yes", False: "no"}))
    assert table.loc["yes", ["customers", "churned", "rate"]].tolist() == [100, 30, 0.3]
    assert table.loc["yes", "low"] == pytest.approx(0.2189, abs=1e-4)  # Wilson interval
    assert table.loc["yes", "high"] == pytest.approx(0.3958, abs=1e-4)


def test_bootstrap_is_reproducible_and_centred(two_groups):
    first = inference.bootstrap_difference(*two_groups, repeats=4000, seed=1)
    np.testing.assert_array_equal(
        first, inference.bootstrap_difference(*two_groups, repeats=4000, seed=1)
    )
    assert not np.array_equal(
        first, inference.bootstrap_difference(*two_groups, repeats=4000, seed=2)
    )
    assert first.mean() == pytest.approx(0.10, abs=0.005)
    assert first.std() == pytest.approx(np.sqrt(0.3 * 0.7 / 100 + 0.2 * 0.8 / 100), abs=0.003)


def test_bootstrap_matches_resampling_rows(two_groups):
    """The fast version must agree with the row-by-row bootstrap."""
    churned, exposed = (np.asarray(x) for x in two_groups)
    rng = np.random.default_rng(3)
    slow = []
    for _ in range(3000):
        rows = rng.integers(0, 200, 200)
        y, x = churned[rows], exposed[rows]
        slow.append(y[x].mean() - y[~x].mean())
    fast = inference.bootstrap_difference(churned, exposed, repeats=3000, seed=3)
    np.testing.assert_allclose(
        np.percentile(fast, [2.5, 50, 97.5]), np.percentile(slow, [2.5, 50, 97.5]), atol=0.015
    )


def test_compare_two_rates(two_groups):
    result = inference.compare_two_rates(*two_groups)
    assert result["difference"] == pytest.approx(0.10)
    assert result["ci_low"] < 0 < result["ci_high"]
    assert result["z_p"] == pytest.approx(0.1025, abs=1e-3)
    assert result["fisher_p"] > result["z_p"]


def test_cramers_v_limits():
    x = pd.Series(["a", "b"] * 50)
    assert inference.cramers_v(x, x) == pytest.approx(1)
    assert inference.cramers_v(x, pd.Series([0, 0, 1, 1] * 25)) == pytest.approx(0)


def test_cramers_v_between_the_limits(two_groups):
    """At 0 and 1 a missing square root is invisible, so check values in between."""
    churned, exposed = two_groups
    # Expected counts are 25 and 75, so chi-square = 2 * 5**2 / 25 + 2 * 5**2 / 75 = 8 / 3.
    assert inference.cramers_v(exposed, churned) == pytest.approx(np.sqrt(8 / 3 / 200))
    # Three categories against two: chi-square = 60 * 2 / 3 = 40, and min(3, 2) - 1 = 1.
    x = pd.Series(["a"] * 20 + ["b"] * 20 + ["c"] * 20)
    y = pd.Series([1] * 20 + [0] * 20 + [1] * 10 + [0] * 10)
    assert inference.cramers_v(x, y) == pytest.approx(np.sqrt(40 / 60))
    assert inference.cramers_v(y, x) == pytest.approx(np.sqrt(40 / 60))


def test_cliffs_delta_limits():
    assert inference.cliffs_delta([4, 5, 6], [1, 2, 3]) == 1
    assert inference.cliffs_delta([1, 2, 3], [4, 5, 6]) == -1
    assert inference.cliffs_delta([1, 2, 3], [1, 2, 3]) == 0


@pytest.mark.parametrize("numeric", [True, False])
def test_association_test_picks_the_right_method(numeric, two_groups):
    churned, exposed = two_groups
    feature = exposed.astype(int) if numeric else exposed.map({True: "yes", False: "no"})
    result = inference.association_test(churned, feature, repeats=50)
    assert result["test"] == ("Mann-Whitney U" if numeric else "Chi-square")
    assert result["low"] <= result["effect"] <= result["high"]
    assert result["n"] == 200


def test_holm_adjustment():
    np.testing.assert_allclose(inference.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_effect_labels():
    assert inference.effect_label("Cramér's V", 0.45) == "medium"
    assert inference.effect_label("Cliff's delta", -0.48) == "large"
    assert inference.effect_label("Cramér's V", 0.01) == "negligible"


@pytest.mark.filterwarnings("ignore:invalid value")  # homogeneity test at an odds ratio of 1
def test_stratified_comparison_removes_confounding():
    """Exposure is unrelated to churn inside each stratum but not overall."""
    rows = []
    for stratum, rate, exposed_n, other_n in (("a", 0.5, 200, 40), ("b", 0.1, 40, 200)):
        for exposed, n in ((True, exposed_n), (False, other_n)):
            rows += [(stratum, exposed, int(i < rate * n)) for i in range(n)]
    data = pd.DataFrame(rows, columns=["stratum", "exposed", "churned"])
    assert inference.compare_two_rates(data["churned"], data["exposed"])["z_p"] < 0.001
    result = inference.stratified_comparison(data["churned"], data["exposed"], data["stratum"])
    assert result["odds_ratio"] == pytest.approx(1)
    assert result["p"] == pytest.approx(1)


def test_adjusted_model_and_standardised_rates(population):
    # The invented customers differ only in these fields, so a shorter formula is needed.
    frame = inference.adjusted_frame(population)
    model = inference.fit_adjusted_model(
        frame, "churned ~ C(contract, Treatment('Two Year')) + tenure_years"
    )
    table = inference.odds_ratios(model)
    monthly = table.loc[[name for name in table.index if "Month" in name]].iloc[0]
    assert monthly["low"] > 1
    rates = inference.standardised_rates(model, frame, "contract", ["Month-to-Month", "Two Year"])
    assert rates.loc["Month-to-Month", "rate"] > rates.loc["Two Year", "rate"]
    assert rates["low"].le(rates["rate"]).all() and rates["rate"].le(rates["high"]).all()


def test_referral_groups_do_not_overlap(population):
    frame = inference.adjusted_frame(population)
    assert (frame["referrals_none"] + frame["referrals_one"]).max() <= 1
