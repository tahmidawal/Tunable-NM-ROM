#!/bin/bash
# conv-complexity: pull a finished attempt into runs/<attempt>/archive (logs, output, manifests, provenance; not refs, cache,
# tmp), verify OUTPUTS.sha256, record files > 50 MB in LARGE_FILES.sha256, then delete the cluster job directory.
set -euo pipefail
# one multiplexed connection (intermittent login-node connection drops, 2026-10-13)
CM="${JCP_SSH_CM:-/tmp/convcx-cm-%r@%h}"
SSH="ssh -o ControlMaster=auto -o ControlPath=$CM -o ControlPersist=900 -o ConnectTimeout=30"
A="$1"; [[ "$A" =~ ^[a-zA-Z0-9]+$ ]]
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
NS=/cluster/tufts/paralab/tawal01/conv-cx
L="$ROOT/experiments/conv-complexity/runs/$A/archive"
mkdir -p "$L"
$SSH tufts-login "grep -q ALL-DONE $NS/$A/logs/*.out" || { echo "job not finished with ALL-DONE"; exit 2; }
rsync -e "$SSH" -a --exclude refs --exclude cache --exclude tmp --exclude '*.pkl' "tufts-login:$NS/$A/" "$L/"
(cd "$L" && sha256sum -c OUTPUTS.sha256 --quiet && echo "outputs verified")
# before deleting the cluster copy (codex-code-3 item 3): manifest lists exactly the output files; the result's own job
# log shows GPU, x64, highest precision and completion
(cd "$L" && diff <(awk '{print $2}' OUTPUTS.sha256 | sort) <(find output -maxdepth 1 -type f | sort)) || { echo "manifest != output files"; exit 3; }
for need in output/COMPLETE output/result.json; do grep -q " $need\$" "$L/OUTPUTS.sha256" || { echo "manifest lacks $need; cluster copy kept"; exit 3; }; done
grep -qE ' output/W_[A-Za-z0-9]+\.npz$' "$L/OUTPUTS.sha256" || { echo "manifest lacks a coefficient archive; cluster copy kept"; exit 3; }
JOB=$(/home/tahmid/Dev/.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['job_id'])" "$L/output/result.json")
for pat in '^jax_backend=gpu$' 'x64=True' 'precision=highest' '^ALL-DONE$'; do
  grep -qE "$pat" "$L/logs/$JOB.out" || { echo "job log $JOB lacks $pat; cluster copy kept"; exit 3; }
done
(cd "$ROOT/experiments/conv-complexity" && find "runs/$A" -type f -size +50M -print0 | xargs -0 -r sha256sum >> LARGE_FILES.sha256 && sort -u -o LARGE_FILES.sha256 LARGE_FILES.sha256)
$SSH tufts-login "rm -rf $NS/$A"
echo "pulled to $L; cluster directory removed"
