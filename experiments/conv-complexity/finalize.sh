#!/bin/bash
# conv-complexity: refit and regenerate the report in one step, then verify the report is fresh (codex-code-3 item 10).
#     bash experiments/conv-complexity/finalize.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=/home/tahmid/Dev/.venv/bin/python
$PY -W error::RuntimeWarning fits.py
$PY make_report.py
$PY make_report.py --check
