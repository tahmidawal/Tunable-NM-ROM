#!/bin/bash
source "$(dirname "$0")/common.sh"
panel=$2 gpu=$3 minutes=$4 mem=$5
[[ $panel =~ ^(diag|model|match|order|dim|train|long|common|focus|fields|obfit|obtest|morefit|moretest|sym|pilot|learn|race|limit|probe|wide|bench|sweep|trio|timetrio|finalfit|finaltime|sites|seal|egrid|efit|etime|epod)[LTN][0-9]*$ ]]
[[ $gpu =~ ^(a100|h100|h200)$ && $minutes =~ ^[1-9][0-9]{0,2}$ && $mem =~ ^[1-9][0-9]{1,2}$ ]]
test "$(git branch --show-current)" = exp/2026-12-19-vlasov4d-onepct
D=stage/$A
test ! -e "runs/$A" && test ! -e "$D" || exit 1
mkdir -p stage
mkdir "$D" "$D/logs"
commit=$(git rev-parse HEAD)
printf '%s\n' "$commit" > "$D/COMMIT.txt"
for f in DESIGN.md *.py cluster/job.in; do
  git show "$commit:experiments/vlasov4d-onepct/$f" > "$D/${f##*/}"
  cmp "$f" "$D/${f##*/}"
done
case "$panel" in
  *L*) model=vlasov4d/runs/s2l;;
  *T*) model=vlasov4d/runs/m2t;;
  *N*) model=vlasov4d-large/v2/runs/v2t/output;;
esac
if [[ $panel != sitesL* && $panel != sealL* && $panel != e*L* ]]; then
git show "$commit:experiments/$model/weights.npz" > "$D/weights.npz"
cmp "../$model/weights.npz" "$D/weights.npz"
fi
if [[ $panel == etimeL* ]]; then
 git show "$commit:experiments/vlasov4d-onepct/checks/empirical_freeze.json" > "$D/efreeze.json"
 cmp checks/empirical_freeze.json "$D/efreeze.json"
fi
if [[ $panel == sealL* ]]; then
 f=sites_freeze
 if [[ $A == yR* ]]; then f=sites_repeat; fi
 git show "$commit:experiments/vlasov4d-onepct/checks/$f.json" > "$D/freeze.json"
 cmp "checks/$f.json" "$D/freeze.json"
fi
if [[ $panel == obtestL || $panel == morefitL || $panel == moretestL ]]; then
 fit=obfit
 if [[ $panel == moretestL ]]; then fit=morefit; fi
 for d in 1 2 3; do
  git show "$commit:experiments/vlasov4d-onepct/runs/$fit/output/bank$d.npz" > "$D/bank$d.npz"
  cmp "runs/$fit/output/bank$d.npz" "$D/bank$d.npz"
 done
fi
if [[ $panel == timetrioL || $panel == finalfitL || $panel == finaltimeL ]]; then
 fit=xChunk3
 if grep -q xLong3 checks/three_freeze.json; then fit=xLong3; fi
 for pair in "checks/wide_shortlist.json shortlist.json" "checks/three_freeze.json freeze.json" \
          "runs/xFit1/output/learned.npz learned1.npz" "runs/xPlus2/output/learned.npz learned2.npz" "runs/$fit/output/learned.npz learned3.npz"; do
   read -r from to <<< "$pair"
   git show "$commit:experiments/vlasov4d-onepct/$from" > "$D/$to"
   cmp "$from" "$D/$to"
 done
fi
if [[ $panel == finaltimeL ]]; then
 git show "$commit:experiments/vlasov4d-onepct/checks/final_freeze.json" > "$D/final.json"
 cmp checks/final_freeze.json "$D/final.json"
fi
if [[ $panel == benchL* ]]; then
 git show "$commit:experiments/vlasov4d-onepct/checks/wide_shortlist.json" > "$D/shortlist.json"
 cmp checks/wide_shortlist.json "$D/shortlist.json"
 for d in 1 2 3; do
  for pair in "bank.npz pod$d.npz" "result.json fit$d.json"; do
   read -r from to <<< "$pair"
   src="runs/wMore$d/output/$from"
   git show "$commit:experiments/vlasov4d-onepct/$src" > "$D/$to"
   cmp "$src" "$D/$to"
  done
 done
fi
if [[ $panel == raceL* ]]; then
 for d in 1 2 3; do
  fit=sFit$d
  if [[ $d == 3 ]]; then fit=sWide3; fi
  git show "$commit:experiments/vlasov4d-onepct/runs/$fit/output/bank.npz" > "$D/warm$d.npz"
  cmp "runs/$fit/output/bank.npz" "$D/warm$d.npz"
 done
fi
if [[ $panel == longN ]]; then
 git show "$commit:experiments/vlasov4d-onepct/runs/fitN/output/weights.npz" > "$D/extended.npz"
 cmp runs/fitN/output/weights.npz "$D/extended.npz"
fi
duration=$(printf '%02d:%02d:00' "$((minutes/60))" "$((minutes%60))")
(cd "$D"
 sed "s@JOBDIR@$NS/$A@g;s/ATTEMPT/$A/g;s/GPU_TYPE/$gpu/g;s/MEMORY/$mem/;s/DURATION/$duration/;s/PANEL/$panel/" job.in > run.sbatch
 if [[ $panel == trioL43 || $panel == symL || $panel == obtestL || $panel == moretestL || $panel == focus* || $panel == pilot* || $panel == learn* || $panel == race* ]] && [[ $gpu == a100 ]]; then
  sed -i "/^#SBATCH --gres=/a #SBATCH --constraint=a100-80G" run.sbatch
 fi
 bash -n run.sbatch
 find . -maxdepth 1 -type f ! -name MANIFEST.sha256 -printf '%f\n' | sort | xargs sha256sum > MANIFEST.sha256)
