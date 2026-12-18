# Called from submit and collect. Keep the socket relative to the lane.
set -euo pipefail
cd "$(dirname "$0")/.."
A="$1"; [[ "$A" =~ ^[a-zA-Z0-9]+$ ]]
NS=/cluster/tufts/paralab/tawal01/vlasov4d-large
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.cm-vl2 -o ControlPersist=90 -o ConnectTimeout=30"
remote() { $SSH tufts-login "$@"; }
