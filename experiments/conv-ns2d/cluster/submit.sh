#!/bin/bash
# Staging and locked queue check adapted from conv-complexity/cluster/{stage.py,submit.sh}.
source "$(dirname "$0")/common.sh"
GPU=${2:-a100}
[[ "$GPU" =~ ^(a100|h100|h200)$ ]]
[ "$(git branch --show-current)" = exp/2026-12-17-conv-ns2d ]
D="runs/$A"
test ! -e "$D"
test -z "$(git status --porcelain -- '*.py' study.json cluster)"
mkdir -p "$D/logs"
commit=$(git rev-parse HEAD)
echo "$commit" > "$D/COMMIT.txt"
for f in study.json plan.py run.py audit.py lm.py reduced.py bank.py flow.py fd.py cluster/job.sh; do
  git show "$commit:experiments/conv-ns2d/$f" > "$D/${f##*/}"
  cmp "$f" "$D/${f##*/}"
done
(cd "$D" && sha256sum *.py study.json COMMIT.txt job.sh > MANIFEST.sha256)
echo "--- squeue before"
$SSH tufts-login 'squeue -u "$USER" -h -o "%i %j %T"'
TAG="$A.$(date +%s%N).$$"
$SSH tufts-login "mkdir -p $NS/.staging && test ! -e $NS/$A && mkdir $NS/.staging/$TAG"
rsync -e "$SSH" -a "$D/" "tufts-login:$NS/.staging/$TAG/"
$SSH tufts-login "cd $NS && flock -x -w 60 .submit.lock bash -s" <<EOF | tee "$D/submit.log"
set -euo pipefail
q=\$(squeue -u "\$USER" -h -o "%i %j %T %Z")
echo "\$q"
n=\$(grep -c '^[^ ]* n2_' <<< "\$q" || true)
test "\$n" -lt 8
! grep -q ' $NS/$A$' <<< "\$q" || exit 4
test ! -e $NS/$A
used=0
if test -f allocated; then
  while read -r name allowance; do used=\$((used+allowance)); done < allocated
fi
test "\$((used+28800))" -le 144000
mv .staging/$TAG $A
cd $A
sha256sum -c MANIFEST.sha256 --quiet
id=\$(sbatch --parsable --partition=gpu --gres=gpu:$GPU:1 --exclude=pax007 --time=08:00:00 --mem=64G --cpus-per-task=4 --job-name=n2_$A --output=$NS/$A/logs/%j.out --error=$NS/$A/logs/%j.err job.sh $TASK)
echo "Submitted batch job \$id"
echo '$A 28800' >> ../allocated
q=\$(squeue -u "\$USER" -h -o "%i %j %T %Z")
echo "--- squeue after"
echo "\$q"
test "\$(grep -c ' $NS/$A$' <<< "\$q")" -eq 1
grep -q "^\$id n2_$A .* $NS/$A$" <<< "\$q"
EOF
