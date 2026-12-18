#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/.tmp"
mkdir -p "$TMPDIR" checks
NS=/cluster/tufts/paralab/tawal01/ns2d-width
A=${1:?attempt}
[[ "$A" =~ ^(original|refit|floor|match|GAL1280|GAL2560|GAL5120|GAL10240|LSPG5120|LSPG10240)(x[0-9]+)?$ ]]
TASK=${BASH_REMATCH[1]}
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.nw-cm-%C -o ControlPersist=600 -o ConnectTimeout=30"
