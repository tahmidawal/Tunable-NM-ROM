#!/bin/bash
# CPU analysis only. Restore missing large archives from verified mirror copies.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:---check}
[[ $mode == --check || $mode == --write ]]
export OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.cache"
PY=/home/tahmid/Dev/.venv/bin/python
args=()
if [[ $mode == --check ]]; then args=(--check); fi
bash pack.sh --check
if [[ -s LARGE_FILES.sha256 ]]; then sha256sum --quiet -c LARGE_FILES.sha256; fi
"$PY" audit.py oldL oldT dL dT aL aT aN ord "${args[@]}"
if test -f runs/bN/accounting.txt; then
  (cd runs/bN
   sha256sum --quiet -c MANIFEST.sha256 LOGS.sha256 PULL.sha256
   grep -qi 'out of memory' logs/*.err)
fi
for a in bL bT bNr cL fitN longN fOrder obfit sym obtest morefit moretest; do
  if test -f runs/$a/output/COMPLETE; then "$PY" audit.py "$a" "${args[@]}"; fi
done
for a in runs/[ru][NLT][0-9]* runs/s[A-Z]* runs/w[A-Z]* runs/x[A-Z]*; do
  if [[ "$a" == runs/xFit3 ]]; then
    (cd "$a"; sha256sum -c MANIFEST.sha256 LOGS.sha256 PULL.sha256 --quiet; grep -qi 'out of memory' logs/*.err)
  elif test -f "$a/output/COMPLETE"; then
    "$PY" audit.py "${a#runs/}" "${args[@]}"
  elif test -f "$a/accounting.txt"; then
    (cd "$a"; sha256sum --quiet -c MANIFEST.sha256 LOGS.sha256; if test -s PULL.sha256; then sha256sum --quiet -c PULL.sha256; fi)
  fi
done
"$PY" freeze_wide.py "${args[@]}"
if test -f checks/three_freeze.json; then "$PY" freeze_three.py "${args[@]}"; fi
if test -f checks/final_freeze.json; then "$PY" verify_final.py "${args[@]}"; fi
if test -f checks/xTime.json; then "$PY" stats_three.py "${args[@]}"; "$PY" check_three.py; "$PY" plot_three.py "${args[@]}"; fi
"$PY" wide_shortlist.py "${args[@]}"
"$PY" wide_stats.py "${args[@]}"
"$PY" check_wide_ratios.py
"$PY" match_warm.py "${args[@]}"
"$PY" verify_selection.py "${args[@]}"
"$PY" revise.py "${args[@]}"
if test -s checks/bL.json && test -s checks/bT.json && test -s checks/bNr.json; then
  "$PY" matched.py "${args[@]}"
fi
"$PY" figures.py "${args[@]}"
"$PY" plots_revision.py "${args[@]}"
"$PY" plot_warm.py "${args[@]}"
"$PY" plot_wide.py "${args[@]}"
if test -f checks/sites_stats.json; then
  (cd runs/yD324; sha256sum -c MANIFEST.sha256 LOGS.sha256 --quiet; grep -iq "out of memory" logs/*.err)
  "$PY" verify_sites.py --freeze --repeat "${args[@]}"
  "$PY" stats_sites.py "${args[@]}"
  "$PY" check_sites.py
  "$PY" plot_sites.py "${args[@]}"
fi
if test -f checks/empirical_freeze.json; then
  "$PY" verify_empirical.py --freeze "${args[@]}"
  "$PY" stats_empirical.py "${args[@]}"
  "$PY" check_empirical.py
  "$PY" plot_empirical.py "${args[@]}"
fi
"$PY" report.py "${args[@]}"
"$PY" report.py --check
