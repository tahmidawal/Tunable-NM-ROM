#!/bin/bash
# get.sh NAME...: retrieve finished jobs with the lane's collect tool, commit the bookkeeping as the rules ask, copy the JSON into out/cluster/NAME.
set -e; cd "$(dirname "$0")/../.."
for N in "$@"; do
  /home/tahmid/Dev/.venv/bin/python cluster/collect.py "$N" | tail -1
  for i in 1 2 3 4 5; do git -c gc.auto=0 add cluster/ledger.json "cluster/$N.sbatch" manifests/retention-$N.json && git -c gc.auto=0 commit -q -m "deriv: collect $N

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -- cluster/ledger.json "cluster/$N.sbatch" manifests/retention-$N.json && break; sleep 4; done
  mkdir -p nonlinear/deriv/out/cluster/$N && (cd results/$N/output && find . -name '*.json' | cpio -pdm --quiet ../../../nonlinear/deriv/out/cluster/$N)
  ls nonlinear/deriv/out/cluster/$N | head -20
done
