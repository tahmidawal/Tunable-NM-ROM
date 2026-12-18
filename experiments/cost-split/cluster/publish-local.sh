#!/bin/bash
# Install only a byte-checked render from an already collected report attempt.
source "$(dirname "$0")/common.sh"
test "$TAG" = report && test -s "$L/removed.txt"
D="$L/archive"
grep -q '^REPORT CHECKED$' "$D/logs/$(cat "$L/job.id").out"
(cd "$D"; sha256sum -c ARCHIVE.sha256 --quiet; sha256sum -c OUTPUTS.sha256 --quiet)
mkdir -p checks figures
cp "$D/output/checks/summary.json" checks/
cp "$D/output/figures/"{*.png,*.json} figures/
cp "$D/output/"{REPORT,LAB-LOG-ENTRY}.md .
jq -Rn '[inputs|split("|")|{id:.[0],name:.[1],state:.[2],seconds:(.[3]|tonumber)}] |
    {jobs:.,gpu_seconds:(map(.seconds)|add),gpu_hours:((map(.seconds)|add)/3600)}' runs/*/accounting.txt > checks/accounting.json
jq -e '.gpu_seconds<=144000' checks/accounting.json
