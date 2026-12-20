#!/bin/bash
# CPU analysis only. All input paths are read-only in check mode.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:---check}
[[ $mode == --check || $mode == --write ]]
export OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.cache"
PY=/home/tahmid/Dev/.venv/bin/python
args=()
if [[ $mode == --check ]]; then args=(--check); fi
if [[ -s LARGE_FILES.sha256 ]]; then sha256sum --quiet -c LARGE_FILES.sha256; fi
"$PY" audit.py oldL oldT dL dT aL aT aN ord "${args[@]}"
if test -f runs/bN/accounting.txt; then
  (cd runs/bN
   sha256sum --quiet -c MANIFEST.sha256 LOGS.sha256 PULL.sha256
   grep -qi 'out of memory' logs/*.err)
fi
for a in bL bT bNr cL fitN longN fOrder obfit sym obtest; do
  if test -f runs/$a/output/COMPLETE; then "$PY" audit.py "$a" "${args[@]}"; fi
done
if test -s checks/bL.json && test -s checks/bT.json && test -s checks/bNr.json; then
  "$PY" matched.py "${args[@]}"
fi
if [[ $mode == --write ]]; then "$PY" figures.py; fi
"$PY" report.py "${args[@]}"
"$PY" report.py --check
