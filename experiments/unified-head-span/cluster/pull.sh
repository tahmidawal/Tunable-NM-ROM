#!/usr/bin/env bash
# usage: pull.sh <run>  -- copy output, log and sacct of a finished job, then remove the cluster dir
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel); RUN=${1:?run}
LOCAL="$ROOT/experiments/unified-head-span/runs/$RUN"; REMOTE=$(cat "$LOCAL/REMOTE.txt"); JOB=$(cat "$LOCAL/JOB_ID.txt")
STATE=$(ssh tufts-login "sacct -j $JOB -X -n -P -o State" | head -1)
[[ "$STATE" == COMPLETED || "$STATE" == FAILED || "$STATE" == TIMEOUT || "$STATE" == CANCELLED* ]] || { echo "$RUN $JOB $STATE"; exit 0; }
ssh tufts-login "sacct -j $JOB -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocTRES,NodeList" > "$LOCAL/sacct.txt"
[[ "$REMOTE" == /cluster/tufts/paralab/tawal01/ns-costho-20261206/"$RUN" ]] || { echo "namespace mismatch"; exit 3; }
ssh tufts-login "cd '$REMOTE' && find output job.log -type f -print0 | sort -z | xargs -0 sha256sum" > "$LOCAL/REMOTE_RESULTS.sha256"
rsync -a "tufts-login:$REMOTE/job.log" "tufts-login:$REMOTE/output" "$LOCAL/"
(cd "$LOCAL" && find output job.log -type f -print0 | sort -z | xargs -0 sha256sum > RESULTS.sha256)
(cd "$LOCAL" && sha256sum -c --quiet REMOTE_RESULTS.sha256)
diff -u "$LOCAL/REMOTE_RESULTS.sha256" "$LOCAL/RESULTS.sha256"
ssh tufts-login "rm -rf '$REMOTE'"
echo "$RUN $JOB $STATE pulled"
