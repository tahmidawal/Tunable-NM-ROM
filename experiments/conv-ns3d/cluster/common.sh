# Keep the socket in this lane.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tmp
A="$1"
[[ "$A" =~ ^(mesh|core)[0-9]+$ ]]
NS=/cluster/tufts/paralab/tawal01/conv-ns3d
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.tmp/n3.sock -o ControlPersist=900 -o ConnectTimeout=30"
L="runs/$A"
R="$NS/$A"
