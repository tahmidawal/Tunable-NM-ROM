#!/bin/bash
# Offline consistency checks, using the same local admission guard as the smoke.
set -euo pipefail
cd "$(dirname "$0")"
for file in local.sh smoke.sh cluster/*.sh; do bash -n "$file"; done
bash local.sh test_fits.py
bash local.sh process.py --check
bash local.sh crosscheck.py
bash local.sh shear_context.py --check
bash local.sh make_report.py --check
