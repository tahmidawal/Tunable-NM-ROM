#!/bin/bash
# fetch.sh NAME...: collect finished jobs with the lane tool, copy their JSON results into out/cluster/NAME/, commit ledger, job script, manifest and results.
cd "$(dirname "$0")/../.." || exit 1
for N in "$@"; do
  /home/tahmid/Dev/.venv/bin/python cluster/collect.py "$N" | tail -1 || exit 1
  mkdir -p "nonlinear/podleaf/out/cluster/$N"; (cd "results/$N/output" && find . -name '*.json' | cpio -pdm --quiet "../../../nonlinear/podleaf/out/cluster/$N")
  for j in 1 2 3 4 5; do git -c gc.auto=0 add cluster/ledger.json "cluster/$N.sbatch" "manifests/retention-$N.json" "nonlinear/podleaf/out/cluster/$N" && git -c gc.auto=0 commit -q -m "podleaf: results of $N

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -- cluster/ledger.json "cluster/$N.sbatch" "manifests/retention-$N.json" "nonlinear/podleaf/out/cluster/$N" && break; sleep 4; done
done; git log --oneline | head -2
