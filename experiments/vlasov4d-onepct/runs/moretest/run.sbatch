#!/bin/bash
#SBATCH --job-name=v1_moretest
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G

#SBATCH --exclude=pax007
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=/cluster/tufts/paralab/tawal01/vlasov4d-onepct/moretest/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/vlasov4d-onepct/moretest/logs/%j.err
set -euo pipefail
cd /cluster/tufts/paralab/tawal01/vlasov4d-onepct/moretest
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 TF_GPU_ALLOCATOR=cuda_malloc_async OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/cache/cuda"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='' HOME="$PWD"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
sha256sum -c MANIFEST.sha256 --quiet
export SOURCE_COMMIT=$(cat COMMIT.txt)
echo "host=$(hostname) source_commit=$SOURCE_COMMIT job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
df -h /cluster/tufts/paralab | tail -1
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
"$PY" -u driver.py moretest moretestL
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo ALL-DONE
