"""The full rebuild must use the Python that starts it, whatever else is installed."""

import json
import os
import runpy
import subprocess
import sys

from telco_churn.data import PROJECT_ROOT


def test_notebooks_run_in_the_same_python_environment(tmp_path, monkeypatch):
    """Another Jupyter that comes first on PATH must not be used."""
    decoys = tmp_path / "other installation"
    decoys.mkdir()
    for name, text in {
        "jupyter-nbconvert": "#!/bin/sh\nexit 1\n",
        "jupyter-nbconvert.bat": "@exit /b 1\n",
    }.items():
        (decoys / name).write_text(text)
        (decoys / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{decoys}{os.pathsep}{os.environ['PATH']}")

    cell = {"cell_type": "code", "id": "a", "execution_count": None, "metadata": {}, "outputs": []}
    cell["source"] = "import sys\nprint(sys.prefix)"
    kernel = {"name": "python3", "display_name": "Python 3", "language": "python"}
    notebook = tmp_path / "check.ipynb"
    content = {"cells": [cell], "metadata": {"kernelspec": kernel}, "nbformat": 4, "nbformat_minor": 5}
    notebook.write_text(json.dumps(content), encoding="utf-8")

    command = runpy.run_path(str(PROJECT_ROOT / "scripts" / "run_all.py"))["NBCONVERT"]
    run = subprocess.run([sys.executable, *command, str(notebook)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    output = json.loads(notebook.read_text(encoding="utf-8"))["cells"][0]["outputs"][0]["text"]
    assert "".join(output).strip() == sys.prefix
