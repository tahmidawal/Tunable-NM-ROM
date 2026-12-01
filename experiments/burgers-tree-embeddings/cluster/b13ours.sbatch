#!/bin/bash
#SBATCH --job-name=bte_b13ours
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=120
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/b13ours
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/b13ours/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/b13ours/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=41983bc39a18ca433633d4ed3b109aa7ff0cf4be STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/b13ours/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/b13ours/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/b13ours
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
$PY -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
cd experiments/burgers-tree-embeddings
$PY adaptive_tree_solve.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/b13ours/output --cases devB,devC,devD,devA --max-cells 1100 --reproject 1 --sensor l2 --buffer 2 --repeats 2 --max-seconds 6600 --plan 'poly21:3e-1:7:1.25e-3:1:2:3:8;poly21:1.5e-1:7:1.25e-3:1:2:3:8;poly21:8e-2:7:1.25e-3:1:2:3:8;poly21:4e-2:7:1.25e-3:1:2:3:8;poly21:2e-2:7:1.25e-3:1:2:3:8;poly21:1e-2:7:1.25e-3:1:2:3:8;poly21:3e-1:7:5e-3:1:2:3:2;poly21:8e-2:7:5e-3:1:2:3:2;poly21:2e-2:7:2.5e-3:1:2:3:4'
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/b13ours
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
