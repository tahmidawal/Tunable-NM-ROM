#!/bin/bash
# Copy the numerical dependencies, preserving the upstream relative imports.
# Production uses only committed bytes. Local smoke can use the lane working copy.
source "$(dirname "$0")/env.sh"
dest=$2
mkdir -p "$dest/experiments"
dest=$(realpath "$dest")
[[ "$dest" == "$PWD"/.tmp/* ]]
root=$(git rev-parse --show-toplevel)
rev=$(git rev-parse HEAD)
echo "$rev" > "$dest/COMMIT"
cd "$root/experiments"
case "$panel" in
 b[23])
    paths=(jcp-combined/{t2core,fs3,timing,c2common,c3common}.py
      jcp-combined/vendor/quad3d/{offmesh,qpanel}.py
      jcp-combined/vendor/quad3d/vendor/{burgers3d-retry/tables,burgers3d-span/common,paper-b3d/vendor/b3d_common}.py
      jcp-references/{refcore,cohorts}.py mr-burgers2d/{engines,iterative_paths}.py)
    if [[ $panel = b2 ]]; then
      paths+=(jcp-combined/vendor/quad2d/{qcore,qstudy}.py
         jcp-combined/vendor/quad2d/vendor/{arms,hops,hfast,bkfast,hari_quadrature}.py
         jcp-combined/vendor/quad2d/inputs/{rotation_R512,rule_q0_m1024_qrg304_reachable}.npz
         separable-decoder/sep_common.py separable-decoder/runs/dn256b/out/sep_hfit_dense_mid_N256_dense.pkl)
    else
      paths+=(jcp-combined/inputs/model_W1024/bank.pkl jcp-combined/rules3d/rules_{extra,gl96,gl112}.npz
          jcp-combined/vendor/quad3d/rules/rules.npz)
    fi ;;
 n2|sh)
    v=v2; a=vtrain
    if [[ $panel = sh ]]; then v=v3; a=wtrain; fi
    paths=(conv-ns2d/$v/{flow,bank,reduced,fd,lm}.py conv-ns2d/$v/study.json
      conv-ns2d/$v/runs/$a/archive/output/bank.npz) ;;
 n3)
    paths=(conv-ns3d/v2/{engine,development,selfconv,refine}.py conv-ns3d/v2/{MODELS.sha256,plan.json}
        unified-head-span/cost/ns_query.py unified-head-span/hard/ns3d-hard/frozen_rank/frozen_64.json)
    mapfile -t hard < <(git ls-files 'unified-head-span/hard/*.py')
    paths+=("${hard[@]}") ;;
 vl|vt)
    a=n2lb
    if [[ $panel = vt ]]; then a=n2t; fi
    paths=(vlasov4d/{vp,physics,neural,bank,measure}.py vlasov4d/runs/$a/output/weights.npz) ;;
esac
git archive --format=tar "$rev" -- "${paths[@]}" | tar -x -C "$dest/experiments"
# Detect missing or altered blobs, including export filters.
for p in "${paths[@]}"; do cmp "$dest/experiments/$p" "$p"; done
cd joint-refinement
files=(plan.json DESIGN.md study.py burgers.py ns2.py ns3.py kinetic.py)
if [[ ${3-} = smoke ]]; then
  cp -t "$dest" "${files[@]}"
else
  for f in "${files[@]}"; do
    git show "$rev:experiments/joint-refinement/$f" > "$dest/$f"
    cmp "$dest/$f" "$f"
  done
fi
echo "$attempt staged from $rev"
