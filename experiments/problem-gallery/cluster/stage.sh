#!/bin/bash
# Copy only the source blobs used for this job, retaining their import layout.
source "$(dirname "$0")/common.sh"
GPU=${2:-a100}
[[ $GPU =~ ^(h200|h100|a100)$ ]]
hours=${3:-$(jq -er ".$TAG.hours" plan.json)}
[[ "$hours" =~ ^[1-6]$ ]]
base=$(git rev-parse --show-toplevel)
rev=$(git rev-parse HEAD)
[[ $(git branch --show-current) == exp/2026-12-19-problem-gallery ]]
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
  lane=experiments/problem-gallery
  files=("$lane"/{plan.json,DESIGN.md,gallery.py,controls.py,cluster/stage.sh,cluster/template})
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
  hard)
    p=experiments/unified-head-span
    files+=("$lane"/{fluids,periodic}.py experiments/conv-ns3d/v2/{plan.json,engine.py,MODELS.sha256,selfconv.py}
            "$p"/cost/ns_query.py "$p"/hard/ns3d-hard/frozen_rank/frozen_128.json)
    mapfile -t src < <(git ls-files "$p/hard/*.py")
    files+=("${src[@]}") ;;
  beam) files+=("$lane"/{kinetic,signal_check}.py "$lane"/beam/{neural.py,physics.py,weights.npz}) ;;
  landau|stream)
    ck=s2l
    [[ "$TAG" == stream ]] && ck=m2t
    acc=n2lb; [[ "$TAG" == stream ]] && acc=n2t
    files+=("$lane"/{kinetic,signal_check}.py "experiments/vlasov4d/runs/$acc/output/weights.npz")
    files+=("$lane"/plasma.py experiments/vlasov4d/{vp,bank,physics,neural}.py "experiments/vlasov4d/runs/$ck/weights.npz") ;;
  esac
  git archive "$rev" -- "${files[@]}" | tar -x -C "$stage"
  for f in "${files[@]}"; do
    cmp "$f" "$stage/$f"
  done
)
mem=48; case "$TAG" in hard|beam) mem=140 ;; b3|landau|stream) mem=80 ;; esac
sed -e "s/@MEM@/$mem/g" -e "s|@DIR@|$R|g" -e "s/@NAME@/$A/g" -e "s/@TAG@/$TAG/g" -e "s/@GPU@/$GPU/g" -e "s/@HOURS@/$hours/g" cluster/template > "$stage/run.sbatch"
(cd "$stage"; find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
echo "$A $rev $GPU $hours"
