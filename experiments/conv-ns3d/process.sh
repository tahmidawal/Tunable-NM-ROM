#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A="$1"
case "$A" in mesh1|mesh2|core2) ;; *) echo "unknown production attempt"; exit 2;; esac
[ -e "runs/$A/removed.txt" ] || bash cluster/collect.sh "$A"
bash local.sh accept.py "$A"
