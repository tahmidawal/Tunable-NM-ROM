#!/usr/bin/env bash
# Observe only jobs with local lane receipts. Never cancel; check every five minutes.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
while true; do
  ids=$(find experiments/unified-head-span/runs -path '*/hoat-*/JOB_ID.txt' -exec cat {} \; | paste -sd, -)
  [[ -n "$ids" ]] || exit 0
  live=$(ssh tufts-login "squeue -h -j '$ids' -o '%i|%j|%T|%M|%N'" 2>/dev/null || true)
  date -Is
  if [[ -z "$live" ]]; then echo HOAT_NO_LIVE_JOBS; exit 0; fi
  echo "$live"
  sleep 300
done
