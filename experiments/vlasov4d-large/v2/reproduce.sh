#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash local.sh test_fits.py
bash local.sh audit.py pilot v2p
grep -Fq "$(head -n3 checks/pilot.md | tail -1)" ../DESIGN-v2.md
bash local.sh verify_panels.py train
bash local.sh audit.py ref v2r{0..5}
bash local.sh rejected.py
bash local.sh verify_panels.py v2s
bash local.sh verify_panels.py v2ma
bash local.sh fits.py
bash local.sh crosscheck.py
bash local.sh validate_delta.py a3val
bash local.sh verify_panels.py a3time
bash local.sh amendment.py
