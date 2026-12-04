#!/bin/bash
# sub.sh NAME MINUTES STAGE: submit job.py --stage STAGE through the lane tool (cluster/run.py, unchanged) and commit the job script and
# ledger at once. If another session's uncommitted file blocks the tool's cleanliness check, wait for it (the check is not bypassed).
cd "$(dirname "$0")/../.." || exit 1; N=$1; M=$2; S=$3; L=$(mktemp)
for i in $(seq 1 300); do
  if grep -q "\"name\": \"$N\"" cluster/ledger.json; then echo "already in ledger: $N"; exit 0; fi
  if [ -z "$(git -c gc.auto=0 status --porcelain -- . | grep -v 'cluster/ledger.json$' | grep -v '/nonlinear/' | grep -v '/paper/' | grep -v '.submit.lock')" ]; then
    if /home/tahmid/Dev/.venv/bin/python cluster/run.py submit --name "$N" --minutes "$M" --gpu a100 --driver nonlinear/podleaf/job.py --env ATREE_REFS=/cluster/tufts/paralab/tawal01/ptb-shared/refs --args "--stage $S" > "$L" 2>&1; then
      for j in 1 2 3 4 5; do git -c gc.auto=0 add cluster/ledger.json "cluster/$N.sbatch" && git -c gc.auto=0 commit -q -m "podleaf: submit $N

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -- cluster/ledger.json "cluster/$N.sbatch" && break; sleep 4; done
      echo "submitted $N: $(grep -E '^[0-9]+$' "$L" | tail -1)"; git log --oneline | head -1; exit 0
    else tail -1 "$L" | cut -c1-300; if ! grep -q "Commit and mirror\|max_concurrent\|assert sum" "$L"; then tail -5 "$L"; exit 1; fi; fi
  fi
  sleep 12
done; echo "gave up: $N"; exit 1
