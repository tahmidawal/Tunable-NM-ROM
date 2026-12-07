#!/usr/bin/env bash
# Observe only jobs with local lane receipts. Never cancel; check every five minutes.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
while true; do
  ids=$(find experiments/unified-head-span/runs -path '*/hoat-*/JOB_ID.txt' -exec cat {} \; | paste -sd, -)
  [[ -n "$ids" ]] || exit 0
  queue=$(ssh tufts-login "squeue -h -u tawal01 -o '%i|%j|%T|%M|%N'")
  live=$(awk -F'|' -v ids="$ids" 'BEGIN {split(ids,a,","); for(i in a) wanted[a[i]]=1} wanted[$1]' <<< "$queue")
  date -Is
  if [[ -z "$live" ]]; then echo HOAT_NO_LIVE_JOBS; exit 0; fi
  echo "$live"
  sleep 300
done
