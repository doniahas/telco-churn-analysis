"""Refresh the data behind the Tableau workbook in ``dashboard/``.

    python scripts/build_dashboard.py                  # score every customer, then export
    python scripts/build_dashboard.py --reuse-scores   # keep the scores already exported

Run the notebooks first: the scores and expected KPI values come from their results.
Writes the CSV files, the extracts (.hyper), the data dictionary and the packaged workbook
(.twbx). The workbook itself (.twb) is maintained in Tableau Desktop and is only read here.
"""

import argparse
from pathlib import Path

import pandas as pd

from telco_churn.dashboard import (
    DATA_DIR,
    KPIS,
    customer_table,
    documentation,
    expected_kpis,
    importance_table,
    metric_table,
    reconcile,
)
from telco_churn.data import load_telco
from telco_churn.extracts import write_extracts
from telco_churn.modeling import score_customers
from telco_churn.results import load_results
from telco_churn.workbook import WORKBOOK, formulas, package_workbook, parameters, read_workbook


def exported_scores(index: pd.Index) -> pd.DataFrame:
    """Return the scores of the last full build. The export keeps the order of the dataset."""
    exported = pd.read_csv(DATA_DIR / "telco_customers.csv", keep_default_na=False)
    columns = {"Churn Probability": "probability", "Score Source": "source"}
    return exported[list(columns)].rename(columns=columns).set_index(index)


def refresh(tables: dict[str, pd.DataFrame], expected: dict[str, float], workbook: Path) -> int:
    """Check the KPIs, then write every file next to ``workbook``, which stays unchanged."""
    result = reconcile(tables["telco_customers"], expected)
    print(result.to_string())
    if not result["match"].all():
        print("KPI reconciliation FAILED: nothing written.")
        return 1
    root = read_workbook(workbook)
    fields = formulas(root)
    if missing := [name for name in (*KPIS, "Contact") if name not in fields]:
        print(f"The workbook has no calculated field {', '.join(missing)}: nothing written.")
        return 1

    folder = workbook.parent / "data"
    folder.mkdir(exist_ok=True)
    extracts = write_extracts(tables, folder)
    csv_files = [folder / f"{name}.csv" for name in tables]
    for path, table in zip(csv_files, tables.values(), strict=True):
        table.to_csv(path, index=False, lineterminator="\n")
    text = documentation(result, tables, fields, parameters(root))
    (workbook.parent / "data_dictionary.md").write_text(text, encoding="utf-8", newline="\n")
    package = package_workbook(workbook, [*extracts, *csv_files])
    print(f"Wrote {len(tables)} data files and extracts, {package.name} and the data dictionary.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh the data of the Tableau workbook.")
    parser.add_argument("--reuse-scores", action="store_true", help="fit no model")
    reuse = parser.parse_args().reuse_scores

    df, modeling = load_telco(), load_results("modeling")
    scores = exported_scores(df.index) if reuse else score_customers(df, modeling["decisions"])
    tables = {
        "telco_customers": customer_table(df, scores),
        "telco_model_metrics": metric_table(modeling),
        "telco_feature_importance": importance_table(modeling),
    }
    expected = expected_kpis(load_results("exploration"), load_results("business"))
    return refresh(tables, expected, WORKBOOK)


if __name__ == "__main__":
    raise SystemExit(main())
