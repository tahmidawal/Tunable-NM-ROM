#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
NS=/cluster/tufts/paralab/tawal01/conv-ns2d
A=${1:?attempt}
[[ "$A" =~ ^w(pilot|refine|train|span|scale|match|classical|floor)([0-9]*)$ ]]
TASK=${BASH_REMATCH[1]}
# Relative socket name stays inside the lane and below the UNIX path limit.
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.n2-cm-v3-%r@%h -o ControlPersist=600 -o ConnectTimeout=30"
