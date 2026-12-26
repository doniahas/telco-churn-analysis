"""Statistical tests, effect sizes and intervals used in the analysis."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    proportions_ztest,
)

ALPHA = 0.05


def churn_rates(churned: pd.Series, group: pd.Series) -> pd.DataFrame:
    """Return customers, churners and the churn rate with a 95% Wilson interval per group."""
    table = churned.groupby(group, observed=True).agg(customers="size", churned="sum")
    table["rate"] = table["churned"] / table["customers"]
    table["low"], table["high"] = proportion_confint(
        table["churned"], table["customers"], alpha=ALPHA, method="wilson"
    )
    return table


def bootstrap_difference(
    churned: pd.Series, exposed: pd.Series, *, repeats: int = 5000, seed: int = 42
) -> np.ndarray:
    """Return bootstrap differences in churn rate (exposed minus not exposed).

    Drawing how often each of the four churn-by-group combinations appears is
    equivalent to resampling whole customers, only faster.
    """
    churned, exposed = np.asarray(churned, bool), np.asarray(exposed, bool)
    cells = np.array(
        [
            (exposed & churned).sum(),
            (exposed & ~churned).sum(),
            (~exposed & churned).sum(),
            (~exposed & ~churned).sum(),
        ]
    )
    draws = np.random.default_rng(seed).multinomial(cells.sum(), cells / cells.sum(), repeats)
    a, b, c, d = draws.T
    return a / (a + b) - c / (c + d)


def compare_two_rates(churned: pd.Series, exposed: pd.Series) -> dict[str, float]:
    """Compare two churn rates: z-test, Fisher's exact test, Newcombe interval, Cohen's h."""
    exposed = np.asarray(exposed, bool)
    values = np.asarray(churned)
    a, n1 = values[exposed].sum(), exposed.sum()
    c, n2 = values[~exposed].sum(), (~exposed).sum()
    low, high = confint_proportions_2indep(a, n1, c, n2, method="newcomb")
    rate1, rate2 = a / n1, c / n2
    return {
        "n_exposed": int(n1),
        "n_unexposed": int(n2),
        "rate_exposed": rate1,
        "rate_unexposed": rate2,
        "difference": rate1 - rate2,
        "ci_low": low,
        "ci_high": high,
        "z_p": proportions_ztest([a, c], [n1, n2])[1],
        "fisher_p": stats.fisher_exact([[a, n1 - a], [c, n2 - c]])[1],
        "cohens_h": 2 * np.arcsin(np.sqrt(rate1)) - 2 * np.arcsin(np.sqrt(rate2)),
    }


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Strength of association between two categories, from 0 (none) to 1 (complete)."""
    table = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))


def cliffs_delta(churned_values, retained_values) -> float:
    """Chance that a churner has the higher value minus the chance of the reverse (-1 to 1)."""
    u = stats.mannwhitneyu(churned_values, retained_values)[0]
    return float(2 * u / (len(churned_values) * len(retained_values)) - 1)


def bootstrap_effect(df: pd.DataFrame, effect, *, repeats: int = 1000, seed: int = 42):
    """Return a 95% percentile interval for ``effect(sample)``, resampling customers."""
    rng = np.random.default_rng(seed)
    draws = [effect(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(repeats)]
    return tuple(np.percentile(draws, [2.5, 97.5]))


def association_test(churned: pd.Series, feature: pd.Series, *, repeats: int = 1000) -> dict:
    """Test one feature against churn and return the test, p-value and effect size.

    Text features use the chi-square test and Cramér's V. Numeric features use the
    Mann-Whitney test and Cliff's delta, because charges and tenure are not normal.
    """
    data = pd.DataFrame({"churned": np.asarray(churned), "x": np.asarray(feature)})
    if pd.api.types.is_numeric_dtype(data["x"]):

        def effect(sample):
            is_churned = sample["churned"] == 1
            return cliffs_delta(sample.loc[is_churned, "x"], sample.loc[~is_churned, "x"])

        groups = [data.loc[data["churned"] == value, "x"] for value in (1, 0)]
        statistic, p = stats.mannwhitneyu(*groups)
        test, measure = "Mann-Whitney U", "Cliff's delta"
    else:

        def effect(sample):
            return cramers_v(sample["x"], sample["churned"])

        table = pd.crosstab(data["x"], data["churned"])
        statistic, p, *_ = stats.chi2_contingency(table, correction=False)
        test, measure = "Chi-square", "Cramér's V"
    low, high = bootstrap_effect(data, effect, repeats=repeats)
    return {
        "test": test,
        "n": len(data),
        "statistic": float(statistic),
        "p": float(p),
        "measure": measure,
        "effect": effect(data),
        "low": low,
        "high": high,
    }


def holm(p_values) -> np.ndarray:
    """Return Holm-adjusted p-values, which control the chance of any false positive."""
    return multipletests(p_values, method="holm")[1]


def effect_label(measure: str, effect: float) -> str:
    """Return a conventional size label (Cohen for V, Romano et al. for Cliff's delta)."""
    limits = (0.147, 0.33, 0.474) if measure == "Cliff's delta" else (0.1, 0.3, 0.5)
    names = ("negligible", "small", "medium", "large")
    return names[sum(abs(effect) >= limit for limit in limits)]


def stratified_comparison(churned: pd.Series, exposed: pd.Series, strata: pd.Series) -> dict:
    """Mantel-Haenszel comparison: is churn related to exposure within the same stratum?"""
    exposed = pd.Series(np.asarray(exposed, bool), index=churned.index)
    tables = []
    for _, index in churned.groupby(strata, observed=True).groups.items():
        y, x = churned.loc[index].eq(1), exposed.loc[index]
        counts = [[(x & y).sum(), (x & ~y).sum()], [(~x & y).sum(), (~x & ~y).sum()]]
        tables.append(np.array(counts, dtype=float))
    result = StratifiedTable(tables)  # A list: one 2 x 2 table per stratum.
    low, high = result.oddsratio_pooled_confint()
    return {
        "odds_ratio": float(result.oddsratio_pooled),
        "ci_low": float(low),
        "ci_high": float(high),
        "p": float(result.test_null_odds(correction=False).pvalue),
        "homogeneity_p": float(result.test_equal_odds().pvalue),
    }


# --- Adjusted associations -------------------------------------------------------------------

# Monthly charge is left out: the services in the model explain it almost completely.
ADJUSTED_FORMULA = (
    "churned ~ C(contract, Treatment('Two Year')) + C(internet, Treatment('DSL')) + tenure_years"
    " + referrals_none + referrals_one + online_security + tech_support + phone_service"
    " + C(payment, Treatment('Credit Card')) + paperless + senior + dependents + married + female"
)


def adjusted_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the variables of the adjusted logistic regression with simple names."""
    yes = {
        "churned": "Churn Label",
        "online_security": "Online Security",
        "tech_support": "Premium Tech Support",
        "phone_service": "Phone Service",
        "paperless": "Paperless Billing",
        "senior": "Senior Citizen",
        "dependents": "Dependents",
        "married": "Married",
    }
    frame = pd.DataFrame({name: df[column].eq("Yes").astype(int) for name, column in yes.items()})
    frame["contract"] = df["Contract"]
    frame["internet"] = df["Internet Type"]
    frame["payment"] = df["Payment Method"]
    frame["tenure_years"] = df["Tenure in Months"] / 12
    # Churn is highest with exactly one referral, so a straight line would mislead.
    frame["referrals_none"] = df["Number of Referrals"].eq(0).astype(int)
    frame["referrals_one"] = df["Number of Referrals"].eq(1).astype(int)
    frame["female"] = df["Gender"].eq("Female").astype(int)
    return frame


def fit_adjusted_model(frame: pd.DataFrame, formula: str = ADJUSTED_FORMULA):
    """Fit a logistic regression that adjusts every association for the others."""
    return smf.logit(formula, frame).fit(disp=False, maxiter=200)


def odds_ratios(model) -> pd.DataFrame:
    """Return odds ratios with 95% intervals and p-values, without the intercept."""
    table = np.exp(model.conf_int())
    table.columns = ["low", "high"]
    table.insert(0, "odds_ratio", np.exp(model.params))
    table["p"] = model.pvalues
    return table.drop(index="Intercept")


def standardised_rates(
    model, frame: pd.DataFrame, column: str, values, *, draws: int = 1000, seed: int = 42
) -> pd.DataFrame:
    """Return the churn rate the model expects if every customer had each value of ``column``.

    All other characteristics keep their real values, so the groups are comparable.
    Intervals come from simulating the coefficients. This is adjustment, not proof of cause.
    """
    rng = np.random.default_rng(seed)
    coefficients = rng.multivariate_normal(model.params, model.cov_params(), draws)
    design = model.model.data.model_spec
    rows = {}
    for value in values:
        matrix = np.asarray(build_design_matrices([design], frame.assign(**{column: value}))[0])
        simulated = (1 / (1 + np.exp(-coefficients @ matrix.T))).mean(axis=1)
        rate = (1 / (1 + np.exp(-matrix @ model.params.to_numpy()))).mean()
        rows[value] = {"rate": rate, **dict(zip(("low", "high"), np.percentile(simulated, [2.5, 97.5])))}
    return pd.DataFrame(rows).T
