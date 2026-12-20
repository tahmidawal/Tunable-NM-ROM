#!/bin/bash
# Copy only the source blobs used for this job, retaining their import layout.
source "$(dirname "$0")/common.sh"
GPU=${2:-h200}
[[ $GPU =~ ^h200$ ]]
[[ $TAG != b3 || $GPU == h200 ]]
core=${TAG%s}
driver=measure
if [[ $TAG == *p ]]; then driver=trial10; core=$(printf %s "$TAG" | sed 's/p$//'); set -- "$A" "$GPU" "$(jq -er ".panels.$core.hours" selection10.json)"; fi
if [[ "$A" =~ ^(b2|b3|shear)p_2$ ]]; then set -- "$A" "$GPU" "$(jq -er ".$core.hours" edge12.json)"; fi
if [[ $TAG == *q ]]; then driver=trial7; core=${TAG%q}; set -- "$A" "$GPU" "$(jq -er ".panels.$core.hours" delivery7.json)"; fi
if [[ "$A" == b2q_2 ]]; then set -- "$A" "$GPU" 3; fi
if [[ "$A" == hardq_2 ]]; then set -- "$A" "$GPU" 4; fi
if [[ $TAG == *z ]]; then driver=sym; core=${TAG%z}; set -- "$A" "$GPU" 2; fi
if [[ $TAG == cal ]]; then driver=calibrate; core=easy; set -- "$A" "$GPU" 1; fi
if [[ $TAG == *s ]]; then driver=sym; set -- "$A" "$GPU" "$(jq -er ".panels.$core.hours" symmetric.json)"; fi
hours=${3:-$(jq -er ".panels.${core%x}.hours" plan.json)}
[[ "$hours" =~ ^[1-8]$ ]]
base=$(git rev-parse --show-toplevel)
rev=$(git rev-parse HEAD)
[[ $(git branch --show-current) == exp/2026-12-19-max-resolution ]]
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
  lane=experiments/max-resolution
  files=("$lane"/{plan.json,DESIGN.md,measure.py,a2.py,dense.py,initial.py,footprint.py,cluster/stage.sh,cluster/template})
  if [[ "$driver" != measure ]]; then files+=("$lane"/{symmetric.json,sym.py,calibrate.py,audit4.py,delivery.py,menu.py}); fi
  if [[ "$driver" == trial7 ]]; then files+=("$lane"/{trial7.py,menu7.py,delivery7.json}); fi
  if [[ "$driver" == trial10 ]]; then files+=("$lane"/{trial7.py,menu7.py,delivery7.json,trial10.py,menu10.py,selection10.json,edge12.json}); fi
  case "$core" in
  b2|b3|b3x)
    p=experiments/jcp-combined
    files+=("$lane"/{burgers,dirichlet}.py "$p"/{c2common,c3common,t2core,fs3}.py
            "$p"/vendor/quad2d/{qcore,qstudy}.py "$p"/vendor/quad2d/vendor/{arms,hops,hfast,bkfast,hari_quadrature}.py
            "$p"/vendor/quad2d/inputs/rotation_R512.npz "$p"/vendor/quad3d/{offmesh,qpanel}.py
            "$p"/vendor/quad3d/vendor/{burgers3d-span/common,burgers3d-retry/tables,paper-b3d/vendor/b3d_common}.py
            experiments/jcp-speed3d/fomcore.py experiments/mr-burgers2d/{engines,iterative_paths}.py
            experiments/separable-decoder/sep_common.py)
    if [[ "$core" == b2 ]]; then
      files+=(experiments/separable-decoder/runs/dn256b/out/sep_hfit_dense_mid_N256_dense.pkl)
    else
      files+=("$p"/inputs/model_W1024/bank.pkl "$p"/vendor/quad3d/rules/rules.npz)
    fi ;;
  easy|shear|easyx|shearx)
    p=experiments/conv-ns2d/v2
    [[ "$TAG" == shear* ]] && p=experiments/conv-ns2d/v3
    files+=("$lane"/{fluids,periodic}.py "$p"/{study.json,frozen.npz,flow.py,bank.py,reduced.py,lm.py,fd.py}) ;;
  hard)
    p=experiments/unified-head-span
    files+=("$lane"/{fluids,periodic,span}.py experiments/conv-ns3d/v2/{plan.json,engine.py,MODELS.sha256,selfconv.py}
            "$p"/cost/ns_query.py "$p"/hard/ns3d-hard/frozen_rank/frozen_128.json)
    mapfile -t src < <(git ls-files "$p/hard/*.py")
    files+=("${src[@]}") ;;
  landau|stream)
    ck=s2l
    [[ "$core" == stream ]] && ck=m2t
    files+=("$lane"/plasma.py experiments/vlasov4d/{vp,bank,physics,neural}.py "experiments/vlasov4d/runs/$ck/weights.npz") ;;
  esac
  git archive "$rev" -- "${files[@]}" | tar -x -C "$stage"
  for f in "${files[@]}"; do
    cmp "$f" "$stage/$f"
  done
)
arg=$core; if [[ $TAG == *z || $TAG == *q || $TAG == *p ]]; then arg=$TAG; fi
mem=$(jq -er ".panels.${core%x}.mem" plan.json)
sed -e "s|@DIR@|$R|g" -e "s/@NAME@/$A/g" -e "s/@TAG@/$arg/g; s/@DRIVER@/$driver/g" -e "s/@GPU@/$GPU/g" -e "s/@MEM@/$mem/g" -e "s/@HOURS@/$hours/g" cluster/template > "$stage/run.sbatch"
(cd "$stage"; find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
echo "$A $rev $GPU $hours"
