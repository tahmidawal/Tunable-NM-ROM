#!/bin/bash
# Recompute all checks and derived quantities offline using the verified archives.
set -euo pipefail
cd "$(dirname "$0")"
bash local.sh test_fits.py
bash local.sh audit.py pilot pilot
grep -Fq "$(head -n3 checks/pilot.md | tail -1)" DESIGN.md
bash local.sh verify_panels.py train
bash local.sh audit.py ref ref{0..5}
bash local.sh verify_panels.py scale
bash local.sh offgrid.py
bash local.sh verify_panels.py match
bash local.sh fits.py
bash local.sh crosscheck.py
bash v2/reproduce.sh
bash local.sh publish.py --check
