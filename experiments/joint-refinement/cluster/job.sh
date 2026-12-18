#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_X64=true
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 XLA_PYTHON_CLIENT_MEM_FRACTION=.86
export HOME="$PWD" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" CUDA_CACHE_PATH="$PWD/cache/cuda" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=''
mkdir -p tmp cache/cuda output
sha256sum -c MANIFEST.sha256 --quiet
echo "host=$(hostname) source_commit=$(cat COMMIT) job=$SLURM_JOB_ID"
df -h .
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}'); sys.exit(0 if b=='gpu' else 42)"
if [[ $SLURM_JOB_NAME == jr_b3_2 ]]; then export JR_DUAL=1; fi
"$PY" -u study.py "$1"
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo ALL-DONE
