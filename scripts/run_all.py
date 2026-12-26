"""Rebuild every result from the raw data: notebooks, figures and Tableau data.

    python scripts/run_all.py

Takes 10 to 20 minutes, depending on the computer, and needs ``telco.csv``.
"""

import subprocess
import sys
import time

from telco_churn.data import PROJECT_ROOT

# Not "-m jupyter nbconvert": that starts the first jupyter-nbconvert on PATH, which can
# belong to another Python installation.
NBCONVERT = ["-m", "nbconvert", "--to", "notebook", "--execute", "--inplace"]
NBCONVERT += ["--ExecutePreprocessor.timeout=3600", "--ExecutePreprocessor.record_timing=False"]


def main() -> int:
    notebooks = sorted((PROJECT_ROOT / "notebooks").glob("0*.ipynb"))
    steps = {"Check the dataset": ["-m", "telco_churn.data"]}
    steps |= {f"Run {path.name}": [*NBCONVERT, str(path)] for path in notebooks}
    steps |= {
        "Refresh the Tableau data": ["scripts/build_dashboard.py"],
        "Run the tests": ["-m", "pytest", "-q"],
    }
    for name, arguments in steps.items():
        start = time.time()
        result = subprocess.run(
            [sys.executable, *arguments],
            cwd=PROJECT_ROOT,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        state = "ok" if result.returncode == 0 else "FAILED"
        print(f"{name:<45} {state:<7} {time.time() - start:5.0f} s", flush=True)
        if result.returncode:
            print(result.stdout[-3000:], result.stderr[-3000:])
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
