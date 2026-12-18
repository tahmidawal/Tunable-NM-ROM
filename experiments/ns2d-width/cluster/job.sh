#!/bin/bash
set -euo pipefail
export ATTEMPT=$(basename "$PWD")
export SOURCE_COMMIT=$(cat COMMIT.txt)
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/cache/cuda"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
sha256sum -c MANIFEST.sha256 --quiet
echo "host=$(hostname) dir=$PWD job=$SLURM_JOB_ID source_commit=$SOURCE_COMMIT"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
df -h .
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
"$PY" -u run.py "$1"
"$PY" -u audit.py
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo ALL-DONE
