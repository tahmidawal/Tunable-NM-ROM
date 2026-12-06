#!/usr/bin/env bash
# usage: pull.sh <run>  -- copy output, log and sacct of a finished job, then remove the cluster dir
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel); RUN=${1:?run}
LOCAL="$ROOT/experiments/unified-head-span/runs/$RUN"; REMOTE=$(cat "$LOCAL/REMOTE.txt"); JOB=$(cat "$LOCAL/JOB_ID.txt")
STATE=$(ssh tufts-login "sacct -j $JOB -X -n -P -o State" | awk 'NF {last=$0} END {print last}')
[[ "$STATE" == COMPLETED || "$STATE" == FAILED || "$STATE" == TIMEOUT || "$STATE" == OUT_OF_MEMORY || "$STATE" == NODE_FAIL || "$STATE" == CANCELLED* ]] || { echo "$RUN $JOB $STATE"; exit 0; }
ssh tufts-login "sacct -j $JOB -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocTRES,NodeList" > "$LOCAL/sacct.txt"
[[ "$REMOTE" == /cluster/tufts/paralab/tawal01/ns-costho-20261206/"$RUN" ]] || { echo "namespace mismatch"; exit 3; }
ssh tufts-login "cd '$REMOTE' && find . -type f \( -path './output/*' -o -path './job.log' \) -printf '%P\0' | sort -z | xargs -0 sha256sum" > "$LOCAL/REMOTE_RESULTS.sha256"
rsync -a --files-from=<(sed 's/^[0-9a-f]*  //' "$LOCAL/REMOTE_RESULTS.sha256") "tufts-login:$REMOTE/" "$LOCAL/"
(cd "$LOCAL" && find . -type f \( -path './output/*' -o -path './job.log' \) -printf '%P\0' | sort -z | xargs -0 sha256sum > RESULTS.sha256)
(cd "$LOCAL" && sha256sum -c --quiet REMOTE_RESULTS.sha256)
diff -u "$LOCAL/REMOTE_RESULTS.sha256" "$LOCAL/RESULTS.sha256"
ssh tufts-login "rm -rf '$REMOTE'"
echo "$RUN $JOB $STATE pulled"
