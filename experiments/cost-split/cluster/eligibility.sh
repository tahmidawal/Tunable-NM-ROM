#!/bin/bash
# Expand the available >=80 GB devices without creating another attempt.
source "$(dirname "$0")/common.sh"
case "$TAG" in b2|landau|stream) ;; *) exit 2 ;; esac
JOB=$(cat "$L/job.id")
[[ "$JOB" =~ ^[0-9]+$ ]]
test ! -f "$L/eligibility.log"
$SSH tufts-login "bash -s -- '$JOB' 'cs_$A' '$R'" <<'REMOTE' | tee "$L/eligibility.log"
set -euo pipefail
jid=$1
q=$(squeue -u "$USER" -h -j "$jid" -o "%i %j %T %Z %P %b %f")
echo "before $q"
read -r id name state dir part req flags <<< "$q"
[[ "$id" == "$jid" && "$name" == "$2" && "$dir" == "$3" && "$part" == gpu ]]
[[ "$state" == PENDING && "$req" =~ ^gres/gpu:h(100|200):1$ ]]
echo 'Request one GPU with a100-80G|h100-80G|h200-141G'
scontrol update JobId="$jid" Gres=gpu:1 'Features=a100-80G|h100-80G|h200-141G'
squeue -u "$USER" -h -j "$jid" -o "after %i %j %T %Z %P %b %f"
scontrol show job "$jid" | grep -E 'Features=|ReqTRES=|TresPerNode=|TimeLimit='
REMOTE
