#!/bin/bash
#SBATCH --job-name=bte_r2b2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --dependency=afterok:7799136
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=45
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b2
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b2/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b2/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=ace8c72f104fd05c4320abfd05976330b3c9d9b9 STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b2/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b2/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b2
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
$PY -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
cd experiments/burgers-tree-embeddings
$PY release/adaptive-patch-tree/scripts/run_burgers.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b2/output --refs /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2refs/output/burgers2d --dim 2 --cases devA,devB,devC,devD --plan '3:3e-3:8;2:3e-2:8;2:1e-2:8;2:3e-3:8;2:1e-3:8;3:3e-2:8;3:1e-2:8;3:1e-3:8;3:3e-4:8;4:1e-2:7;4:3e-3:7;4:1e-3:7;4:3e-4:7;5:1e-2:7;5:3e-3:7;5:1e-3:7;5:3e-4:7' --fields 1 --max-seconds 2400
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b2
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
