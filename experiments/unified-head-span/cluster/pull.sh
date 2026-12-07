#!/usr/bin/env bash
# usage: pull.sh <run>  -- copy output, log and sacct of a finished job, then remove the cluster dir
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel); RUN=${1:?run}
LOCAL="$ROOT/experiments/unified-head-span/runs/$RUN"; REMOTE=$(cat "$LOCAL/REMOTE.txt"); JOB=$(cat "$LOCAL/JOB_ID.txt")
[[ "$REMOTE" == "/cluster/tufts/paralab/tawal01/hard-hoat-20261206/$RUN" && "$JOB" =~ ^[0-9]+$ ]] || { echo 'run receipt is outside this lane' >&2; exit 2; }
STATE=$(ssh tufts-login "sacct -j $JOB -X -n -P -o State" | head -1)
[[ "$STATE" == COMPLETED || "$STATE" == FAILED || "$STATE" == TIMEOUT || "$STATE" == OUT_OF_MEMORY || "$STATE" == CANCELLED* ]] || { echo "$RUN $JOB $STATE"; exit 0; }
ssh tufts-login "sacct -j $JOB -P -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocTRES,NodeList" > "$LOCAL/sacct.txt"
ssh tufts-login "cd '$REMOTE' && find . -type f \( -path './output/*' -o -path './job.log' \) -print0 | sort -z | xargs -0 sha256sum" > "$LOCAL/REMOTE-RESULTS.sha256"
rsync -a --include='/job.log' --include='/output/***' --exclude='*' "tufts-login:$REMOTE/" "$LOCAL/"
(cd "$LOCAL" && find . -type f \( -path './output/*' -o -path './job.log' \) -print0 | sort -z | xargs -0 sha256sum > RESULTS.sha256)
(cd "$LOCAL" && sha256sum -c --quiet REMOTE-RESULTS.sha256)
ssh tufts-login "rm -rf '$REMOTE'"
echo "$RUN $JOB $STATE pulled"
