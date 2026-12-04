#!/bin/bash
# sub.sh NAME MINUTES DRIVER "ARGS" [extra run.py options]: submit a job of this folder and commit its script and the ledger at once.
set -e; cd "$(dirname "$0")/../.."; N=$1; M=$2; D=$3; A=$4; shift 4
/home/tahmid/Dev/.venv/bin/python nonlinear/deriv/submit.py submit --name "$N" --minutes "$M" --gpu "${GPU:-a100}" --driver "$D" --env ATREE_REFS=/cluster/tufts/paralab/tawal01/ptb-shared/refs \
  --env ATREE_TRAIN=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/archive --args "$A" "$@" 2>&1 | grep -v "^  File\|^    \|^Traceback\|\^\^" | grep -v "^[0-9]* bte_\|^ *[\"{}\[]\|^$" | tail -4
[ -f "cluster/$N.sbatch" ] || { echo "NOT SUBMITTED: $N"; exit 1; }
for i in 1 2 3 4 5; do git -c gc.auto=0 add cluster/ledger.json "cluster/$N.sbatch" && git -c gc.auto=0 commit -q -m "deriv: submit $N

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -- cluster/ledger.json "cluster/$N.sbatch" && break; sleep 4; done; git log --oneline | head -1
