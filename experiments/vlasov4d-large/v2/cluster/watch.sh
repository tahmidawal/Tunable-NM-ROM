#!/bin/bash
# One account query per interval. Collect terminal attempts individually.
set -euo pipefail
cd "$(dirname "$0")/.."
while true; do
  if ! q=$(ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.cm-vl2 -o ControlPersist=90 -o ConnectTimeout=30 tufts-login 'squeue -u $USER -h -o "%i %j %T %M %S"'); then
    sleep 60
    continue
  fi
  live=0
  while read -r a id; do
    if [[ -f ".tmp/pulled-$id" ]]; then continue; fi
    row=$(awk -v id="$id" '$1==id' <<<"$q")
    if [[ -n "$row" ]]; then
      [[ $row == "$id vl_$a "* ]] || { echo "$row"; exit 3; }
      live=$((live+1))
    else
      sleep 3
      bash cluster/collect.sh "$a" "$id" </dev/null
      touch ".tmp/pulled-$id"
    fi
  done < cluster/evaluation.tsv
  if [[ $live -eq 0 ]]; then break; fi
  sleep 60
done
