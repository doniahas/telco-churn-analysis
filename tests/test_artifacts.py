"""Do the README, dashboard files, notebooks and saved results agree?

Only the group "Saved results against a new model run" needs the dataset. It is skipped
when ``telco.csv`` is missing.
"""

import json
import re
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
import pytest
from conftest import tableau_value

from telco_churn.dashboard import (
    CUSTOMER_FIELDS,
    KPIS,
    customer_table,
    documentation,
    expected_kpis,
    importance_table,
    metric_table,
    reconcile,
)
from telco_churn.data import DEFAULT_DATA_PATH, PROJECT_ROOT, load_telco
from telco_churn.features import FEATURE_POLICY, Role
from telco_churn.modeling import evaluate, score_customers, target
from telco_churn.results import load_results
from telco_churn.workbook import WORKBOOK, formulas, parameters, read_workbook

NOTEBOOKS = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))
README = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
DASHBOARD_README = (PROJECT_ROOT / "dashboard" / "README.md").read_text(encoding="utf-8")
RESULTS = ("exploration", "inference", "modeling", "segmentation", "business")


# --- Number formats of the documents ---------------------------------------------------------


def num(value: float, digits: int = 2, sign: str = "") -> str:
    """Round halves up (64.425 becomes 64.43) and use a real minus sign."""
    rounded = Decimal(str(round(value, 9))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    return f"{rounded:{sign},f}".replace("-", "\N{MINUS SIGN}")


def pct(value: float, digits: int = 0) -> str:
    return num(value * 100, digits) + "%"


def points(value: float) -> str:
    """A difference between two rates, in percentage points."""
    return num(value * 100, 1, "+")


def money(value: float) -> str:
    return f"${num(value, 0)}"


def row(rows: list[dict], name: str) -> dict:
    """Return the row whose first field is ``name``."""
    return next(item for item in rows if next(iter(item.values())) == name)


@pytest.fixture(scope="module")
def results():
    return {name: load_results(name) for name in RESULTS}


# --- README ----------------------------------------------------------------------------------


def test_readme_model_table_matches_the_results(results):
    selected = results["modeling"]["decisions"]["model"]
    keys = ("roc_auc", "average_precision", "precision", "recall", "f1", "accuracy")
    for result in results["modeling"]["test"]:
        bold = "**" if result["index"] == selected else ""
        name = f"{bold}{result['index']}{' (selected)' if bold else ''}{bold}"
        cells = [f"{bold}{num(result[key], 3)}{bold}" for key in keys]
        assert f"| {' | '.join([name, *cells])} |" in README


def test_readme_headline_numbers_match_the_results(results):
    exploration, modeling = results["exploration"], results["modeling"]
    phone, business = results["inference"]["phone_service"], results["business"]
    contract = exploration["contract"]
    adjusted = [r for r in results["inference"]["standardised_rates"] if r["feature"] == "Contract"]
    family = results["inference"]["family"]
    lost = row(business["scenario"], "Contact everyone")["net_value"]
    interval = modeling["test_intervals"]["roc_auc"]
    experiment = modeling["availability_experiment"]
    selected = row(modeling["test"], modeling["decisions"]["model"])
    expected = [
        f"| **{num(selected['roc_auc'], 3)}** | ROC AUC of the final model",
        f"{exploration['customers']:,} customers",
        f"**{pct(exploration['churn_rate'], 1)}**",
        f"{pct(contract[0]['rate'], 1)} → {pct(contract[2]['rate'], 1)}",
        f"{pct(exploration['fiber_monthly']['share_of_customers'])} → "
        f"{pct(results['segmentation']['fiber_monthly_share_of_churned_charges'])}",
        f"| With both scores | {pct(row(experiment, 'With both scores, k = 5')['accuracy'], 1)} | **No:**",
        f"| Without them | {pct(row(experiment, 'Without both, k = 5')['accuracy'], 1)} | Yes |",
        f'"no churn" | {pct(modeling["experiment_majority_accuracy"], 1)} | Reference |',
        f"{num(interval['low'], 3)} to {num(interval['high'], 3)}",
        f"the second evaluation ({num(selected['roc_auc'], 3)})",
        f"{pct(phone['rate_exposed'], 1)} with and {pct(phone['rate_unexposed'], 1)} without",
        f"{points(phone['bootstrap_low'])} to {points(phone['bootstrap_high'])}",
        f"Cliff's delta {num(row(family, 'Tenure')['effect'])}",
        f"Cramér's V {num(row(family, 'Contract')['effect'])}",
        f"{pct(adjusted[0]['rate'], 1)} churn, against {pct(adjusted[2]['rate'], 1)}",
        f"{money(business['historical']['churned_charges'])} a month, "
        f"{pct(exploration['revenue']['share_monthly_charges_churned'], 1)}",
        f"*lose* {money(-lost)}",
        f"gain {money(row(business['scenario'], 'Expected benefit above cost')['net_value'])}",
    ]
    for text in expected:
        assert text in README, text
    assert sum(test["reject"] for test in family) == 9 and len(family) == 11


def test_dashboard_check_values_match_the_results(results):
    """The expected values listed in dashboard/README.md."""
    kpis = expected_kpis(results["exploration"], results["business"])
    longer = results["segmentation"]["profile"][-2:]  # the segments with one- and two-year contracts
    assert [s["segment"] for s in longer] == ["One-year contract", "Two-year contract"]
    customers, churned, lost, charges = (
        sum(s[key] for s in longer)
        for key in ("customers", "churned", "churned_charges", "monthly_charges")
    )
    rule = row(results["business"]["scenario"], "Expected benefit above cost")
    for expected in (
        f"should read **{kpis['Total Customers']:,}**, **{kpis['Churned Customers']:,}**, "
        f"**{pct(kpis['Churn Rate'], 1)}**, **{money(kpis['Monthly Charges Lost'])}** and "
        f"**{pct(kpis['Share of Charges Lost'], 1)}**.",
        f"should read {customers:,}, {churned}, {pct(churned / customers, 1)}, {money(lost)} and "
        f"{pct(lost / charges, 1)}.",
        f"**{rule['contacted']:.0f}** customers, **{money(rule['cost'])}** cost, "
        f"**{money(rule['benefit'])}** benefit and **{money(rule['net_value'])}** net value",
    ):
        assert expected in DASHBOARD_README, expected


def test_data_dictionary_is_what_the_saved_results_produce(results):
    """The whole generated file: every KPI value, workbook formula and field description."""
    kpis = expected_kpis(results["exploration"], results["business"])
    values = pd.DataFrame({"dashboard_data": kpis, "notebooks": kpis}).assign(match=True)
    customers = range(results["exploration"]["customers"])
    tables = {
        "telco_customers": pd.DataFrame(index=customers, columns=list(CUSTOMER_FIELDS)),
        "telco_model_metrics": metric_table(results["modeling"]),
        "telco_feature_importance": importance_table(results["modeling"]),
    }
    saved = (PROJECT_ROOT / "dashboard" / "data_dictionary.md").read_text(encoding="utf-8")
    root = read_workbook()
    assert saved == documentation(values, tables, formulas(root), parameters(root))


def test_dashboard_text_cards_match_the_results(results):
    """The insight cards hold fixed text, so they must not become outdated."""
    workbook = WORKBOOK.read_text(encoding="utf-8")
    exploration, segments = results["exploration"], results["segmentation"]
    monthly, _, two_year = exploration["contract"]
    held_out = sum(band["customers"] for band in results["business"]["risk_bands_test"])
    for expected in (
        f">{pct(monthly['churned'] / exploration['churned'], 1)}<",
        f"({pct(monthly['customers'] / exploration['customers'], 1)} of all customers)",
        f"Churn was {pct(monthly['rate'], 1)}, against {pct(two_year['rate'], 1)}",
        f">{pct(row(segments['profile'], 'New fiber, monthly')['churn_rate'], 1)}<",
        f">{pct(segments['fiber_monthly_share_of_churned_charges'], 1)}<",
        f"{pct(segments['fiber_monthly_share_of_customers'], 1)} of customers",
        f"{held_out:,} held-out customers",
    ):
        assert expected in workbook, expected


def test_numbers_in_the_modelling_notebook_text_match_the_results(results):
    modeling = results["modeling"]
    text = (PROJECT_ROOT / "notebooks" / "03_churn_modelling.ipynb").read_text(encoding="utf-8")
    nested = {k: v["average_precision"]["mean"] for k, v in modeling["nested_cv"].items()}
    checks = {r["index"]: r["average_precision"] for r in modeling["sensitivity"]}
    referrals = checks["Primary model (26 features)"] - checks["Without number of referrals"]
    selected = row(modeling["test"], modeling["decisions"]["model"])
    for expected in (
        f"({num(nested['XGBoost'] - nested['Random forest'], 3)} in average precision)",
        f"average precision falls by about {num(referrals)}",
        f"Accuracy is about {pct(selected['accuracy'])}, compared with",
    ):
        assert expected in text, expected


def test_readme_links_and_images_exist():
    for link in re.findall(r"\]\(([^)#]+)\)", README):
        if not link.startswith("http"):
            assert (PROJECT_ROOT / link).exists(), link


# --- Results ---------------------------------------------------------------------------------


def test_results_agree_across_notebooks(results):
    exploration, business = results["exploration"], results["business"]
    segments = results["segmentation"]["profile"]
    test = row(results["modeling"]["test"], "XGBoost")
    policy = next(r for r in business["scenario"] if "best F1" in r["policy"])
    assert sum(s["customers"] for s in segments) == exploration["customers"]
    assert sum(s["churned"] for s in segments) == exploration["churned"]
    assert business["historical"]["churned_charges"] == pytest.approx(
        exploration["revenue"]["monthly_charges_churned"]
    )
    # The best-F1 policy contacts exactly the customers the model flags on the test set.
    assert policy["contacted"] == test["tp"] + test["fp"]
    assert policy["churners_reached"] == test["tp"]


def test_reported_performance_shows_no_sign_of_leakage(results):
    for result in results["modeling"]["test"]:
        assert result["accuracy"] < 0.90
        assert result["roc_auc"] < 0.95
    used = {item["feature"] for item in results["modeling"]["importance"]}
    assert len(used) == results["modeling"]["decisions"]["features"]
    assert all(FEATURE_POLICY[name].role is Role.APPROVED for name in used)


# --- Saved results against a new model run ---------------------------------------------------


@pytest.fixture(scope="module")
def fresh_run(results):
    """KPIs and metrics after fitting the selected model again. Holds totals only."""
    if not DEFAULT_DATA_PATH.is_file():
        pytest.skip("needs the dataset")
    df, decisions = load_telco(), results["modeling"]["decisions"]
    scores = score_customers(df, decisions)
    table = customer_table(df, scores)
    kpis = reconcile(table, expected_kpis(results["exploration"], results["business"]))
    workbook = read_workbook()
    kpis["tableau"] = [tableau_value(workbook, name, table, KPIS[name].filter) for name in kpis.index]
    names = ("Contacted Customers", "Campaign Cost", "Campaign Benefit", "Net Value")
    cheaper = [
        tableau_value(workbook, name, table, KPIS[name].filter, **{"Contact Cost": 35})
        for name in names
    ]
    test = scores["source"].eq("Held-out")
    metrics = evaluate(target(df)[test], scores["probability"][test], decisions["threshold"])
    return kpis, metrics, cheaper


def test_dashboard_kpis_recomputed_here_match_the_saved_results(fresh_run):
    kpis = fresh_run[0]
    assert len(kpis) == 11
    assert not list(kpis.index[~kpis["match"]]), "\n" + kpis.to_string()


def test_saved_tableau_formulas_give_the_saved_results(fresh_run):
    """Runs the formulas of the saved workbook on the real customers."""
    kpis = fresh_run[0]
    assert kpis["tableau"].tolist() == pytest.approx(kpis["notebooks"].tolist(), rel=1e-5)


def test_dashboard_check_values_for_another_contact_cost(fresh_run):
    contacted, cost, benefit, net = fresh_run[2]
    expected = f"should read {contacted:.0f}, {money(cost)}, {money(benefit)} and {money(net)}."
    assert expected in DASHBOARD_README, expected


def test_model_metrics_recomputed_here_match_the_saved_results(results, fresh_run):
    metrics = fresh_run[1]
    saved = row(results["modeling"]["test"], results["modeling"]["decisions"]["model"])
    # The saved values are rounded to six decimals.
    assert metrics == pytest.approx({name: saved[name] for name in metrics}, abs=2e-6)


# --- Notebooks -------------------------------------------------------------------------------


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebooks_ran_from_top_to_bottom_without_errors(path):
    cells = [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in cells] == list(range(1, len(cells) + 1))
    outputs = [output for cell in cells for output in cell["outputs"]]
    assert not [output for output in outputs if output["output_type"] == "error"]
    source = "".join("".join(cell["source"]) for cell in cells)
    assert "pip install" not in source
