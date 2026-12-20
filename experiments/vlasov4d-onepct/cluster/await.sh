#!/bin/bash
# Wait only for the named lane job. Collection rechecks accounting and hashes.
source "$(dirname "$0")/common.sh"
id=$2
[[ "$id" =~ ^[0-9]+$ ]]
while true; do
  if ! q=$(remote "squeue -h -u tawal01 -o '%i %j %T %Z'"); then
    sleep 60
    continue
  fi
  line=$(awk -v id="$id" '$1==id' <<<"$q")
  if [[ -z "$line" ]]; then break; fi
  [[ "$line" == "$id v1_$A "*\ "$NS/$A" ]] || exit 2
  sleep 90
done
bash cluster/collect.sh "$A" "$id"
