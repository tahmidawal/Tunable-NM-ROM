#!/bin/bash
#SBATCH --job-name=pg_stream_1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=pax007
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/tufts/paralab/tawal01/problem-gallery/stream_1/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/problem-gallery/stream_1/logs/%j.err
set -euo pipefail
cd /cluster/tufts/paralab/tawal01/problem-gallery/stream_1
export HOME="$PWD" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" CUDA_CACHE_PATH="$PWD/cache/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=.93 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=''
sha256sum -c MANIFEST.sha256 --quiet
export SOURCE_COMMIT=$(cat COMMIT.txt)
echo "host=$(hostname) source_commit=$SOURCE_COMMIT job=$SLURM_JOB_ID"
df -h . | tail -1
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
"$PY" -u experiments/problem-gallery/gallery.py stream
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo ALL-DONE
