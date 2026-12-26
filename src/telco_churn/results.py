"""Save and read the summary numbers used by the README, the report and the dashboard.

The files hold aggregated results only.
"""

import json

import numpy as np
import pandas as pd

from telco_churn.data import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "reports" / "results"


def _plain(value):
    """Turn pandas and NumPy objects into JSON types, rounded to 6 decimals."""
    if isinstance(value, pd.DataFrame):
        return [_plain(row) for row in value.reset_index().to_dict("records")]
    if isinstance(value, pd.Series):
        return _plain(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        # Very small p-values must not become zero.
        if not np.isfinite(value):
            return None
        return round(float(value), 6) if abs(value) >= 1e-4 else float(f"{value:.3g}")
    return value if value is None else str(value)


def save_results(name: str, results: dict) -> None:
    """Write one notebook's results to ``reports/results/<name>.json``."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(results), indent=2, ensure_ascii=False)
    (RESULTS_DIR / f"{name}.json").write_text(
        text + "\n", encoding="utf-8", newline="\n"
    )


def load_results(name: str) -> dict:
    """Read the results saved by a notebook."""
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
