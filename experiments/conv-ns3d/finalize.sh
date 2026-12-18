#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash local.sh -W error::RuntimeWarning fits.py
bash local.sh make_report.py
bash local.sh make_report.py --check
