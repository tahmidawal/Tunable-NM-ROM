#!/bin/bash
#SBATCH --job-name=bte_r2b3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=90
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b3
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b3/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b3/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=a502ec80ca565f4b33ae9e8c7ee30134e5172d36 STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b3/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b3/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b3
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
$PY -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
cd experiments/burgers-tree-embeddings
$PY release/adaptive-patch-tree/scripts/run_burgers.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b3/output --refs /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2refs/output/burgers3d --dim 3 --cases dev3A,dev3B,dev3C,dev3D --plan '3:1e-2:6;3:3e-2:6;3:5e-3:6;3:2e-3:6;2:3e-2:7;2:1e-2:7;2:5e-3:7;4:1e-2:5;4:3e-3:5;4:1e-3:6' --fields 1 --max-seconds 4800
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/r2b3
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
