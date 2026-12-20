# Adapted from conv-complexity and conv-ns3d/v2. Always run from this lane.
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/.tmp"
mkdir -p .tmp
A=${1:?attempt required}
[[ "$A" =~ ^(b2|b3|b3x|easy|shear|easyx|shearx|hard|landau|stream|b2s|b3s|easys|shears|hards|landaus|streams|cal|shearz|landauz|b2q|b3q|easyq|shearq|hardq|landauq|streamq|b2p|b3p|easyp|shearp|hardp|landaup|streamp)_[0-9]+$ ]]
TAG=${A%_*}
NS=/cluster/tufts/paralab/tawal01/max-resolution
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=.tmp/mr.sock -o ControlPersist=600 -o ConnectTimeout=30"
L=runs/$A
R=$NS/$A
