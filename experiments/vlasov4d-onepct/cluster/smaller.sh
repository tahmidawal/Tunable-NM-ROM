#!/bin/bash
source "$(dirname "$0")/common.sh"
id="$2"
[[ "$id" =~ ^[0-9]+$ && "$A" =~ ^(rL0|rT0|rN0|rN1|uN2)$ ]]
remote "set -e; q=\$(squeue -u tawal01 -h -o '%i %j %T %Z' | awk '\$1==$id'); echo \"\$q\"; test \"\$q\" = '$id v1_$A PENDING $NS/$A'; scontrol update JobId=$id TresPerNode=gres/gpu:a100:1 Features=a100-80G; scontrol show job $id | grep -E 'JobId=|TresPerNode=|Features='; squeue -u tawal01 -h -o '%i %j %T %Z' | awk '\$1==$id'"
