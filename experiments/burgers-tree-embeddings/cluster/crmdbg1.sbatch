#!/bin/bash
#SBATCH --job-name=bte_crmdbg1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=25
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/crmdbg1
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/crmdbg1/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/crmdbg1/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=84575a020870d9ccfa4b57a9304710a571ee96b1 STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3 BASELINES_COMMIT=ea40edfaa33de6b952101dd32c9751b6b6e94ba6 PTB_SHARED=/cluster/tufts/paralab/tawal01/ptb-shared
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/crmdbg1/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/crmdbg1/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/crmdbg1
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ptb-shared/envs/crom/bin/python
nvidia-smi -L | head -1
ln -sfn $PTB_SHARED/external baselines/external
for d in $PTB_SHARED/upstream/*; do [ -d baselines/$(basename $d) ] && ln -sfn $d baselines/$(basename $d)/upstream; done
cd baselines
$PY crom/diag_hang.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/crmdbg1/output --train-root /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/archive --refs /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/archive/r2refs/output/burgers2d --cases 24 --seconds 300 --configs asis,workers1,noslurm
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/crmdbg1
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
