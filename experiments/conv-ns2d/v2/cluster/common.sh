#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
NS=/cluster/tufts/paralab/tawal01/conv-ns2d
A=${1:?attempt}
[[ "$A" =~ ^v(classical|span|train|scale|match|flor[a-d])([0-9]*)$ ]]
TASK=${BASH_REMATCH[1]}
# Relative socket name stays inside the lane and below the UNIX path limit.
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.n2-cm-v2-%r@%h -o ControlPersist=600 -o ConnectTimeout=30"
