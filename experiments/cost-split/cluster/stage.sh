#!/bin/bash
# Copy only the source blobs used for this job, retaining their import layout.
source "$(dirname "$0")/common.sh"
GPU=${2:-h200}
[[ $GPU =~ ^(h200|h100|a100)$ ]]
[[ $TAG != b3 || $GPU == h200 ]]
hours=${3:-$(jq -er ".panels.$TAG.hours" plan.json)}
[[ "$hours" =~ ^[1-6]$ ]]
base=$(git rev-parse --show-toplevel)
rev=$(git rev-parse HEAD)
[[ $(git branch --show-current) == exp/2026-12-18-cost-split ]]
test -z "$(git status --porcelain -- . ':!runs' ':!checks' ':!figures')"
test ! -e "$L"
mkdir -p runs
mkdir "$L"
stage=$PWD/$L/stage
mkdir -p "$stage/logs"
echo "$hours" > "$L/hours"
echo "$rev" > "$stage/COMMIT.txt"
(
  cd "$base"
  lane=experiments/cost-split
  files=("$lane"/{plan.json,DESIGN.md,measure.py,cluster/stage.sh,cluster/template})
  case "$TAG" in
  b2|b3)
    p=experiments/jcp-combined
    files+=("$lane"/{burgers,dirichlet}.py "$p"/{c2common,c3common,t2core,fs3}.py
            "$p"/vendor/quad2d/{qcore,qstudy}.py "$p"/vendor/quad2d/vendor/{arms,hops,hfast,bkfast,hari_quadrature}.py
            "$p"/vendor/quad2d/inputs/rotation_R512.npz "$p"/vendor/quad3d/{offmesh,qpanel}.py
            "$p"/vendor/quad3d/vendor/{burgers3d-span/common,burgers3d-retry/tables,paper-b3d/vendor/b3d_common}.py
            experiments/jcp-speed3d/fomcore.py experiments/mr-burgers2d/{engines,iterative_paths}.py
            experiments/separable-decoder/sep_common.py)
    if [[ "$TAG" == b2 ]]; then
      files+=(experiments/separable-decoder/runs/dn256b/out/sep_hfit_dense_mid_N256_dense.pkl)
    else
      files+=("$p"/inputs/model_W1024/bank.pkl "$p"/vendor/quad3d/rules/rules.npz)
    fi ;;
  easy|shear)
    p=experiments/conv-ns2d/v2
    [[ "$TAG" == shear ]] && p=experiments/conv-ns2d/v3
    files+=("$lane"/{fluids,periodic}.py "$p"/{study.json,frozen.npz,flow.py,bank.py,reduced.py,lm.py,fd.py}) ;;
  hard|fine)
    if [[ $TAG == fine ]]; then files+=("$lane"/sensitivity.json); fi
    p=experiments/unified-head-span
    files+=("$lane"/{fluids,periodic}.py experiments/conv-ns3d/v2/{plan.json,engine.py,MODELS.sha256,selfconv.py}
            "$p"/cost/ns_query.py "$p"/hard/ns3d-hard/frozen_rank/frozen_128.json)
    mapfile -t src < <(git ls-files "$p/hard/*.py")
    files+=("${src[@]}") ;;
  landau|stream)
    ck=s2l
    [[ "$TAG" == stream ]] && ck=m2t
    files+=("$lane"/plasma.py experiments/vlasov4d/{vp,bank,physics,neural}.py "experiments/vlasov4d/runs/$ck/weights.npz") ;;
  esac
  git archive "$rev" -- "${files[@]}" | tar -x -C "$stage"
  for f in "${files[@]}"; do
    cmp "$f" "$stage/$f"
  done
)
sed -e "s|@DIR@|$R|g" -e "s/@NAME@/$A/g" -e "s/@TAG@/$TAG/g" -e "s/@GPU@/$GPU/g" -e "s/@HOURS@/$hours/g" cluster/template > "$stage/run.sbatch"
(cd "$stage"; find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
echo "$A $rev $GPU $hours"
