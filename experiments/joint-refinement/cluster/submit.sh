#!/bin/bash
# Adapted from conv-complexity. Local reservation lock and remote queue lock.
source "$(dirname "$0")/env.sh"
exec 9>.tmp/submission.lock
flock -x 9
gpu=${2:-a100}
[[ $gpu =~ ^(a100|h100|h200|a100big)$ ]]
mem=64G
[[ $panel != n3 && $panel != b3 ]] || mem=112G
constraint=''
if [[ $gpu = a100big ]]; then constraint='--constraint=a100-80G'; gpu=a100; fi
hours=$(jq -er --arg panel "$panel" '.panels[$panel].hours' plan.json)
[[ $hours =~ ^[1-9]$ ]]
test ! -e "$L"
charge=0
for prior in runs/*/limit; do
    [[ -e "$prior" ]] || continue
    dir=$(dirname "$prior")
    if [[ -s "$dir/accounting.txt" ]]; then
        seconds=$(cut -d'|' -f4 "$dir/accounting.txt")
        [[ $seconds =~ ^[0-9]+$ ]]
        charge=$((charge+seconds))
    else charge=$((charge+3600*$(cat "$prior"))); fi
done
(( charge + 3600*hours <= 144000 )) || { echo "GPU budget exceeded, refusing"; exit 4; }
[[ -z $(git status --porcelain -- . ':!runs') ]] || { echo "Commit and sync before production"; exit 2; }
stage=.tmp/$attempt
test ! -e "$stage"
bash cluster/snapshot.sh "$attempt" "$stage"
cp cluster/job.sh "$stage/run.sbatch"
mkdir -p "$stage/logs"
(cd "$stage" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
mkdir -p "$L"
echo "$hours" > "$L/limit"
cp "$stage"/{MANIFEST.sha256,COMMIT,run.sbatch} "$L/"
echo "Reserved $hours hours, prior charge and reservations $charge seconds."
TAG="$attempt.$(hostname).$$.$(date +%s%N)"
$SSH tufts-login "mkdir -p $NS/.staging && test ! -e $remote && mkdir $NS/.staging/$TAG"
rsync -a -e "$SSH" "$stage/" "tufts-login:$NS/.staging/$TAG/"
$SSH tufts-login "cd $NS && flock -x -w 60 .submit.lock bash -s" <<REMOTE | tee "$L/submit.txt"
set -euo pipefail
test ! -e "$remote" || { echo "Attempt exists, refusing"; exit 3; }
mv ".staging/$TAG" "$remote"
cd "$remote"
sha256sum -c MANIFEST.sha256 --quiet
echo BEFORE
q=\$(squeue -u "\$USER" -h -o "%i %j %T %Z")
echo "\$q"
count=\$(awk '\$2 ~ /^jr_/ {n++} END{print n+0}' <<<"\$q")
[[ \$count -lt 8 ]] || { echo "8 jr_ jobs live, refusing"; exit 4; }
! grep -Fq "$remote" <<<"\$q" || exit 5
sbatch --job-name=jr_$attempt --partition=gpu --gres=gpu:$gpu:1 $constraint --exclude=pax007 --cpus-per-task=6 --mem=$mem --time=$hours:00:00 --output=$remote/logs/%j.out --error=$remote/logs/%j.err run.sbatch "$panel"
echo AFTER
q=\$(squeue -u "\$USER" -h -o "%i %j %T %Z")
echo "\$q"
[[ \$(awk '\$2=="jr_$attempt" && \$4=="$remote" {n++} END{print n+0}' <<<"\$q") = 1 ]]
REMOTE
awk '/^Submitted batch job /{print $4}' "$L/submit.txt" > "$L/job.id"
test -s "$L/job.id"
