#!/usr/bin/env bash
# Create .venv with the pinned Linux environment. Works on Ubuntu 24.04.
# Safe to run again.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if command -v uv >/dev/null; then
    [ -d .venv ] || uv venv --python python3 .venv
    uv pip install --python .venv/bin/python -r requirements-lock-linux.txt
    uv pip install --python .venv/bin/python --no-deps -e .
else
    [ -x .venv/bin/pip ] || python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements-lock-linux.txt
    .venv/bin/python -m pip install --no-deps -e .
fi

.venv/bin/python -m pytest -q
echo "Environment ready. Next: get the dataset (see README.md)."
