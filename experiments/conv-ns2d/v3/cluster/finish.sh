#!/bin/bash
# One local verification process at a time. No new submissions.
set -euo pipefail
cd "$(dirname "$0")/.."
while true; do
    active=$(ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.n2-cm-v3-%r@%h -o ControlPersist=600 tufts-login 'squeue -h -u "$USER" -o "%i %j %T %M"' )
    todo=0
    for attempt in "$@"; do
        [[ "$attempt" =~ ^w(pilot|refine|train|span|scale|match|classical|floor)[0-9]*$ ]]
        if test -f "runs/$attempt/deleted"; then continue; fi
        id=$(awk '/^Submitted batch job / {print $NF}' "runs/$attempt/submit.log")
        [[ "$id" =~ ^[0-9]+$ ]]
        if grep -q "^$id n2_$attempt " <<<"$active"; then
            todo=1
        else
            echo "Collecting $attempt"
            bash cluster/collect.sh "$attempt" |cut -c1-125
        fi
    done
    if test "$todo" = 0; then break; fi
    sleep 30
done
