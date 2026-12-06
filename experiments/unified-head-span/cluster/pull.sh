#!/usr/bin/env bash
# usage: pull.sh <run>  -- copy output, log and sacct of a finished job, then remove the cluster dir
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel); RUN=${1:?run}
LOCAL="$ROOT/experiments/unified-head-span/runs/$RUN"; REMOTE=$(cat "$LOCAL/REMOTE.txt"); JOB=$(cat "$LOCAL/JOB_ID.txt")
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ && "$JOB" =~ ^[0-9]+$ && "$REMOTE" == "/cluster/tufts/paralab/tawal01/hard-dhead-20261206/$RUN" ]] || { echo 'unsafe run identity' >&2; exit 2; }
STATE=$(ssh tufts-login "sacct -j $JOB -X -n -P -o State" | head -1)
[[ "$STATE" == COMPLETED || "$STATE" == FAILED || "$STATE" == TIMEOUT || "$STATE" == OUT_OF_MEMORY || "$STATE" == CANCELLED* ]] || { echo "$RUN $JOB $STATE"; exit 0; }
[[ -z "$(ssh tufts-login "squeue -j $JOB -h -o '%i'")" ]] || { echo 'job still queued'; exit 2; }
ssh tufts-login "sacct -j $JOB -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocTRES,NodeList" > "$LOCAL/sacct.txt"
ssh tufts-login "cd '$REMOTE' && mkdir -p output && find output job.log -type f -print0 | sort -z | xargs -0 sha256sum" > "$LOCAL/REMOTE-RESULTS.sha256"
rsync -a "tufts-login:$REMOTE/job.log" "tufts-login:$REMOTE/output" "$LOCAL/"
(cd "$LOCAL" && find output job.log -type f -print0 | sort -z | xargs -0 sha256sum > RESULTS.sha256)
cmp "$LOCAL/REMOTE-RESULTS.sha256" "$LOCAL/RESULTS.sha256"
ssh tufts-login "rm -rf '$REMOTE'"
echo "$RUN $JOB $STATE pulled"
