#!/bin/bash
# Staging and locked queue check adapted from conv-complexity/cluster/{stage.py,submit.sh}.
source "$(dirname "$0")/common.sh"
GPU=${2:-a100}
[[ "$GPU" =~ ^(a100|h100|h200)$ ]]
[ "$(git branch --show-current)" = exp/2026-12-18-ns2d-width ]
grep -q "readout, full tests, restart and conditioning passed .*backend gpu" checks/smoke.log
if [[ "$TASK" != original && "$TASK" != refit ]]; then
 test -f checks/decision.json
 sha256sum -c checks/selected.sha256
 git diff --exit-code HEAD -- checks/decision.json checks/selected.sha256
fi
D="runs/$A"
test ! -e "$D"
test -z "$(git status --porcelain -- ':(glob)*.py' study.json cluster)"
mkdir -p "$D/logs"
commit=$(git rev-parse HEAD)
echo "$commit" > "$D/COMMIT.txt"
files="study.json plan.py run.py audit.py flow.py fd.py cluster/job.sh trials.py bank.py reduced.py lm.py frozen.npz refit.py bench.py"
case "$TASK" in
 original|refit) hours=2; limit=00:45:00;;
 match) hours=2; limit=02:00:00;;
 *) hours=3; limit=03:00:00;;
esac
secs=$((3600*hours))
for f in $files; do
  git show "$commit:experiments/ns2d-width/$f" > "$D/${f##*/}"
  cmp "$f" "$D/${f##*/}"
done
(cd "$D" && sha256sum $(ls *.py *.npz 2>/dev/null || true) study.json COMMIT.txt job.sh > MANIFEST.sha256)
echo "--- squeue before"
$SSH tufts-login 'squeue -u "$USER" -h -o "%i %j %T"'
TAG="$A.$(date +%s%N).$$"
$SSH tufts-login "mkdir -p $NS/.staging && test ! -e $NS/$A && mkdir $NS/.staging/$TAG"
rsync -e "$SSH" -a "$D/" "tufts-login:$NS/.staging/$TAG/"
$SSH tufts-login "cd $NS && flock -x -w 60 .submit.lock bash -s" <<EOF | tee "$D/submit.log"
set -euo pipefail
q=\$(squeue -u "\$USER" -h -o "%i %j %T %Z")
echo "\$q"
n=\$(grep -c '^[^ ]* nw_' <<< "\$q" || true)
test "\$n" -lt 8
! grep -q ' $NS/$A$' <<< "\$q" || exit 4
test ! -e $NS/$A
used=0
if test -f allocated-width; then
  while read -r name allowance; do used=\$((used+allowance)); done < allocated-width
fi
test "\$((used+$secs))" -le 144000
mv .staging/$TAG $A
cd $A
sha256sum -c MANIFEST.sha256 --quiet
id=\$(sbatch --parsable --partition=gpu --gres=gpu:$GPU:1 --time=$limit --mem=64G --cpus-per-task=4 --job-name=nw_$A --output=$NS/$A/logs/%j.out --error=$NS/$A/logs/%j.err job.sh $TASK)
echo "Submitted batch job \$id"
echo '$A $secs' >> ../allocated-width
q=\$(squeue -u "\$USER" -h -o "%i %j %T %Z")
echo "--- squeue after"
echo "\$q"
test "\$(grep -c ' $NS/$A$' <<< "\$q")" -eq 1
grep -q "^\$id nw_$A .* $NS/$A$" <<< "\$q"
EOF
