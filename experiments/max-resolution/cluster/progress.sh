#!/bin/bash
# Read-only snapshot for monitoring. Never feed an interim file to final reporting.
source "$(dirname "$0")/common.sh"
job=$(cat "$L/job.id")
[[ "$job" =~ ^[0-9]+$ ]]
tmp=".tmp/$A.json"
$SSH tufts-login "cat $R/output/result.json" > "$tmp"
jq -e --arg j "$job" --arg t "${TAG%[szqp]}" '.job==$j and .panel==$t and .jax_backend=="gpu" and .dtype=="float64" and .precision=="highest"' "$tmp" >/dev/null
jq -c '{panel,job,commit,choices,coarse,rows:(.rows|length),last:(.rows[-1]|{method,mesh,steps,side})}' "$tmp"
