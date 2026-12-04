#!/bin/bash
# sub.sh NAME MINUTES DRIVER "ARGS": submit a job of this folder through the lane tool (cluster/run.py, unchanged) and commit its script and the
# ledger at once, so that this session's untracked job script never blocks other sessions. If another session's uncommitted file blocks the
# tool's cleanliness check, wait for it (the check is not bypassed).
cd "$(dirname "$0")/../.." || exit 1; N=$1; M=$2; D=$3; A=$4; L=$(mktemp)
for i in $(seq 1 2000); do
  if grep -q "\"name\": \"$N\"" cluster/ledger.json; then echo "already in ledger: $N"; exit 0; fi
  if [ "$(ssh -o BatchMode=yes tufts-login 'squeue -u tawal01 -h -o %j' | grep -c '^bte_nsd')" -ge 3 ]; then sleep 30; continue; fi   # at most 3 of this folder's jobs at once
  if [ -z "$(git -c gc.auto=0 status --porcelain -- . | grep -v 'cluster/ledger.json$' | grep -v '/nonlinear/' | grep -v '/paper/' | grep -v '.submit.lock')" ]; then
    if /home/tahmid/Dev/.venv/bin/python cluster/run.py submit --name "$N" --minutes "$M" --gpu a100 --driver "$D" --env ATREE_REFS=/cluster/tufts/paralab/tawal01/ptb-shared/refs --args "$A" > "$L" 2>&1; then
      for j in 1 2 3 4 5; do git -c gc.auto=0 add cluster/ledger.json "cluster/$N.sbatch" && git -c gc.auto=0 commit -q -m "nsdec: submit $N

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -- cluster/ledger.json "cluster/$N.sbatch" && break; sleep 4; done
      echo "submitted $N: $(grep -E '^[0-9]+$' "$L" | tail -1)"; git log --oneline | head -1; exit 0
    else tail -1 "$L" | cut -c1-300; if ! grep -q "Commit and mirror\|max_concurrent\|assert sum" "$L"; then tail -5 "$L"; exit 1; fi; fi
  fi
  sleep 12
done; echo "gave up: $N"; exit 1
