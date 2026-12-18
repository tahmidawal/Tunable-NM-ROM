#!/bin/bash
# Wait only for this named attempt. Never treat a failed ssh or squeue as completion.
set -euo pipefail
cd "$(dirname "$0")/.."
A=$1 id=$2
[[ $A =~ ^[a-zA-Z0-9]+$ && $id =~ ^[0-9]+$ ]]
while true; do
    if q=$(ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.cm-vl2 -o ControlPersist=90 -o ConnectTimeout=30 tufts-login 'squeue -u $USER -h -o "%i %j %T %M %S"'); then
        row=$(awk -v id="$id" '$1==id' <<<"$q")
        if [[ -z $row ]]; then break; fi
        [[ $row == "$id vl_$A "* ]] || { echo "$row"; exit 3; }
        echo "$row"
    fi
    sleep "${INTERVAL:-90}"
done
sleep 3
bash cluster/collect.sh "$A" "$id"
