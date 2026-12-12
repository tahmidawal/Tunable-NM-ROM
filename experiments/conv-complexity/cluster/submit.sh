#!/bin/bash
# conv-complexity: submit ONE staged attempt (lane cap 8 concurrent cx_ jobs). Staged copy goes to a private staging path,
# then under an flock the remote side refuses if 8 cx_ jobs are live or the attempt directory exists, moves staging into
# place and runs sbatch. squeue before and after (CLAUDE.md duplicate-submit rule).
set -euo pipefail
# one multiplexed connection (intermittent login-node connection drops, 2026-10-13)
CM="${JCP_SSH_CM:-/tmp/convcx-cm-%r@%h}"
SSH="ssh -o ControlMaster=auto -o ControlPath=$CM -o ControlPersist=900 -o ConnectTimeout=30"
A="$1"; [[ "$A" =~ ^[a-zA-Z0-9]+$ ]]
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
NS=/cluster/tufts/paralab/tawal01/conv-cx
LOCAL="$ROOT/experiments/conv-complexity/runs/$A"
[ -f "$LOCAL/run.sbatch" ]
echo "--- squeue before"; $SSH tufts-login 'squeue -u $USER -h -o "%i %j %T"'
TAG="$A.$(hostname).$$.$(date +%s%N)"
$SSH tufts-login "mkdir -p $NS/.staging && mkdir $NS/.staging/$TAG"
rsync -e "$SSH" -a --exclude refs "$LOCAL/" "tufts-login:$NS/.staging/$TAG/"
rsync -e "$SSH" -a "$LOCAL/refs/" "tufts-login:$NS/.staging/$TAG/refs/"
$SSH tufts-login "cd $NS && flock -x -w 60 .submit.lock bash -c '
  set -euo pipefail
  q=\$(squeue -u \$USER -h -o \"%j\") || { echo \"squeue failed: refusing\"; exit 5; }
  n=\$(printf \"%s\\n\" \"\$q\" | grep -c \"^cx_\" || true)
  if [ \"\$n\" -ge 8 ]; then echo \"8 cx_ jobs live: refusing (lane cap 8)\"; exit 4; fi
  test ! -e $NS/$A || { echo \"$NS/$A exists: refusing\"; exit 3; }
  mv $NS/.staging/$TAG $NS/$A
  cd $NS/$A && sha256sum -c MANIFEST.sha256 --quiet && sbatch run.sbatch'"
echo "--- squeue after"; $SSH tufts-login 'squeue -u $USER -o "%.10i %.24j %.8T %.10M %R"'
