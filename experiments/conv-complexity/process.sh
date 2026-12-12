#!/bin/bash
# conv-complexity: after an attempt finished on the cluster (ALL-DONE), pull it, verify outputs and the job's own log
# (GPU preflight, precision, completion), run the G-score gate, score against the E0 references and compute the
# self-convergence distances. Stops at the first failure (A2.6).
#     bash experiments/conv-complexity/process.sh <attempt>          (one of the eight production attempts)
set -euo pipefail
A="$1"
case "$A" in c2oR128|c2oR256|c2oR384|c2oR512|c3fW256|c3fW512|c3fW768|c3fW1024) ;; *) echo "not a production attempt: $A"; exit 2;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home/tahmid/Dev/.venv/bin/python
cd "$HERE"
rm -f "checks/accept-$A.json"                     # acceptance is re-earned on every (re)processing (codex-code-3 item 2)
[ -f "runs/$A/archive/output/COMPLETE" ] || bash cluster/collect.sh "$A"
D="runs/$A/archive"
R="$D/output"
[ -f "$R/COMPLETE" ] || { echo "no COMPLETE marker"; exit 3; }
(cd "$D" && sha256sum -c OUTPUTS.sha256 --quiet) || { echo "OUTPUTS.sha256 mismatch"; exit 3; }
JOB=$($PY -c "import json,sys; r=json.load(open(sys.argv[1])); c=r['config']; assert c.get('attempt', sys.argv[2]) == sys.argv[2] and not c.get('smoke') and r.get('complete'), 'config/attempt mismatch or incomplete'; print(r['job_id'])" "$R/result.json" "$A")
LOG="$D/logs/$JOB.out"
[ -f "$LOG" ] || { echo "no log for job $JOB"; exit 3; }
for pat in '^jax_backend=gpu$' 'x64=True' 'precision=highest' '^ALL-DONE$'; do
  grep -qE "$pat" "$LOG" || { echo "log $LOG lacks: $pat"; exit 3; }
done
set +e; grep -qiE 'out of memory|captured.*constant|No space left' "$D/logs/$JOB.out" "$D/logs/$JOB.err"; g=$?; set -e
[ $g -eq 1 ] || { echo "log warning found or log unreadable (grep status $g)"; exit 3; }
if [[ "$A" == c2o* ]]; then
  $PY gscore2d.py --run "$R" --out "checks/gscore-$A.json"
  $PY ../jcp-combined/score.py --refs 2d_e0 --run "$R" --out "checks/scores-$A-2d_e0.json"
  $PY selfconv.py --dim 2 --run "$R" --out "checks/selfconv-$A.json"
else
  $PY ../jcp-combined/score.py --refs 3d_first_order --run "$R" --check --out "checks/scores-$A-3d_first_order.json"
  $PY ../jcp-combined/score.py --refs 3d_e0 --run "$R" --out "checks/scores-$A-3d_e0.json"
  $PY selfconv.py --dim 3 --run "$R" --out "checks/selfconv-$A.json"
fi
$PY accept.py --attempt "$A"
echo "PROCESSED $A"
