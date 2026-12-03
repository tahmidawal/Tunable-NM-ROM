#!/bin/bash
#SBATCH --job-name=bte_nmromn12
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=600
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/nmromn12
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/nmromn12/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/nmromn12/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=6160064a018569eb78c334a0745d3953faf0d464 STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3 BASELINES_COMMIT=e6f891970ee043e4ff0cafc308a67f6d96c59b21 PTB_SHARED=/cluster/tufts/paralab/tawal01/ptb-shared
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/nmromn12/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/nmromn12/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/nmromn12
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ptb-shared/envs/nmrom/bin/python
nvidia-smi -L | head -1
ln -sfn $PTB_SHARED/external baselines/external
for d in $PTB_SHARED/upstream/*; do [ -d baselines/$(basename $d) ] && ln -sfn $d baselines/$(basename $d)/upstream; done
cd baselines
$PY nmrom_ae/run_cluster.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/nmromn12/output --train-cases nmrom_ae/cases/training_cases_n12.json --refs /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/archive/r2refs/output
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/nmromn12
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
