#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.14 .venv
fi
uv pip install --python .venv/bin/python -r requirements-dev.txt
MYPYPATH=code .venv/bin/python -m pytest -q
MYPYPATH=code .venv/bin/python -m mypy code
.venv/bin/python code/main.py >/dev/null
.venv/bin/python code/main.py --sweep >/dev/null
.venv/bin/python code/main.py --json >/dev/null
