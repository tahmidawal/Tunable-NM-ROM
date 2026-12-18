#!/bin/bash
# Stage only committed bytes. Caller supplies a short, unique alphanumeric id.
source "$(dirname "$0")/common.sh"
panel=$2 gpu=$3 hours=$4
[[ $panel =~ ^(pilot|train|ref[0-5]|match|scale|validate|a3)$ && $hours =~ ^[1-9]$ ]]
if [[ $panel == a3 ]]; then
    git show HEAD:experiments/vlasov4d-large/v2/checks/validate.json | grep -F '"qualified": true' >/dev/null
    git diff --quiet 75cfb02e91 HEAD -- physics.py delta.py || exit 1
fi
constraint=''
case "$gpu" in
  big) constraint='#SBATCH --constraint=a100-80G|h100|h200';;
  a100big) gpu=a100; constraint='#SBATCH --constraint=a100-80G';;
  a100|h100|h200) ;;
  *) exit 1;;
esac
D="stage/$A"
test ! -e "runs/$A" && test ! -e "$D" || exit 1
test "$(git branch --show-current)" = exp/2026-12-18-vlasov4d-large
mkdir -p stage
mkdir "$D" "$D/logs"
commit=$(git rev-parse HEAD)
printf '%s\n' "$commit" > "$D/COMMIT.txt"
stage_file(){
    git show "$commit:experiments/vlasov4d-large/v2/$1" > "$D/${1##*/}"
    cmp "$1" "$D/${1##*/}"
}
git show "$commit:experiments/vlasov4d-large/DESIGN-v2.md" > "$D/DESIGN-v2.md"
cmp ../DESIGN-v2.md "$D/DESIGN-v2.md"
for f in physics.py linear.py driver.py cluster/job.in; do stage_file "$f"; done
if [[ $panel == validate || $panel == a3 ]]; then
    [[ $gpu == a100 && "$constraint" == *a100-80G* ]]
    stage_file delta.py
fi
if [[ $panel == a3 || $panel == train || $panel == match || $panel == scale ]]; then
    stage_file neural.py
fi
if [[ $panel == a3 || $panel == match || $panel == scale ]]; then
    stage_file measure.py
    stage_file runs/v2t/output/weights.npz
fi
(cd "$D"
 sed -e "s@JOBDIR@$NS/$A@g;s/ATTEMPT/$A/g;s/GPU_TYPE/$gpu/g;s/^CONSTRAINT$/$constraint/;s/HOURS/0$hours/;s/PANEL/$panel/" job.in > run.sbatch
 if [[ "$gpu" == big ]]; then sed -i "s/gres=gpu:big:1/gres=gpu:1/" run.sbatch; fi
 if [[ $panel == validate ]]; then sed -i 's/^#SBATCH --time=.*/#SBATCH --time=00:15:00/' run.sbatch; fi
 if [[ $panel == a3 ]]; then sed -i 's/^#SBATCH --time=.*/#SBATCH --time=02:40:00/' run.sbatch; fi
 bash -n run.sbatch
 find . -maxdepth 1 -type f ! -name MANIFEST.sha256 -printf '%f\n' | sort | xargs sha256sum > MANIFEST.sha256)
