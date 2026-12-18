#!/bin/bash
# Adapted from conv-complexity/finalize.sh. No local simulations.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c LARGE_FILES.sha256
bash local.sh test_fits.py
bash local.sh test_panels.py
bash local.sh -W error::RuntimeWarning fits.py
bash local.sh make_report.py
bash local.sh make_report.py --check
