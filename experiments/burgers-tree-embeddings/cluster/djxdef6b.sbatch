#!/bin/bash
#SBATCH --job-name=bte_djxdef6b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=240
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/djxdef6b
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/djxdef6b/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/djxdef6b/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=d1f28da411687b24b0a409def5322a30e508256a STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3 BASELINES_COMMIT=fb249cf208dce1b66854d34b2aec69347326d79c PTB_SHARED=/cluster/tufts/paralab/tawal01/ptb-shared
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/djxdef6b/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/djxdef6b/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/djxdef6b
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ptb-shared/envs/djx/bin/python
nvidia-smi -L | head -1
ln -sfn $PTB_SHARED/external baselines/external
for d in $PTB_SHARED/upstream/*; do [ -d baselines/$(basename $d) ] && ln -sfn $d baselines/$(basename $d)/upstream; done
export XLA_PYTHON_CLIENT_MEM_FRACTION=.9
cd baselines
$PY dendrojax/run_burgers3d.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/djxdef6b/output --ref-json /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/archive/r2refs/output/burgers3d/result.json --require-gpu --python /cluster/tufts/paralab/tawal01/ptb-shared/envs/djx/bin/python --passes 1 --sync-wavelet 0 --levels 6 --tols 1e-3 --set MAX_BLOCKS=65536 --budget 262144
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/djxdef6b
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
