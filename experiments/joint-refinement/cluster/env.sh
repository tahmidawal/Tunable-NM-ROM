# Sourced by lane scripts. Always start SSH from this directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
set -euo pipefail
mkdir -p .tmp
export TMPDIR="$PWD/.tmp"
NS=/cluster/tufts/paralab/tawal01/joint-refinement
SSH="ssh -o ControlMaster=auto -o ControlPath=.tmp/jr-cm -o ControlPersist=900 -o ConnectTimeout=30 -o BatchMode=yes"
panel=${1%_*}
attempt=$1
[[ "$attempt" =~ ^(b2|b3|n2|sh|n3|vl|vt)_[0-9]+$ ]]
L="runs/$attempt"
remote=$NS/$attempt
