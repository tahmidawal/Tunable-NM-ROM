#!/bin/bash
# conv-complexity: after an attempt finished on the cluster (ALL-DONE), pull it, check the GPU preflight, run the G-score
# gate, score against the E0 references and compute the self-convergence distances. Stops at the first failure.
#     bash experiments/conv-complexity/process.sh <attempt>          (c2oR* or c3fW*)
set -euo pipefail
A="$1"; [[ "$A" =~ ^(c2oR|c3fW)[0-9]+$ ]] || { echo "not a production attempt: $A"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home/tahmid/Dev/.venv/bin/python
cd "$HERE"
[ -d "runs/$A/archive/output" ] || bash cluster/collect.sh "$A"
R="runs/$A/archive/output"
grep -q '^jax_backend=gpu$' runs/$A/archive/logs/*.out || { echo "no jax_backend=gpu in the job log"; exit 3; }
! grep -qiE 'out of memory|captured.*constant|No space left' runs/$A/archive/logs/* || { echo "log contains OOM/constant/disk warnings"; exit 3; }
if [[ "$A" == c2o* ]]; then
  $PY gscore2d.py --run "$R" --out "checks/gscore-$A.json"
  $PY ../jcp-combined/score.py --refs 2d_e0 --run "$R" --out "checks/scores-$A-2d_e0.json"
  $PY selfconv.py --dim 2 --run "$R" --out "checks/selfconv-$A.json"
else
  $PY ../jcp-combined/score.py --refs 3d_first_order --run "$R" --check --out "checks/scores-$A-3d_first_order.json"
  $PY ../jcp-combined/score.py --refs 3d_e0 --run "$R" --out "checks/scores-$A-3d_e0.json"
  $PY selfconv.py --dim 3 --run "$R" --out "checks/selfconv-$A.json"
fi
echo "PROCESSED $A"
