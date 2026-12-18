#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash local.sh test_fits.py
bash local.sh fits.py
bash local.sh check_matches.py
bash local.sh make_report.py
bash local.sh make_report.py --check
find runs -type f -size +50000000c -print0 | sort -z | xargs -0 -r sha256sum > LARGE_FILES.sha256
