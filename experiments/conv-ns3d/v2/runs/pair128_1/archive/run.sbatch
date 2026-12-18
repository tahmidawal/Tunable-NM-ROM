#!/bin/bash
#SBATCH --job-name=n3_pair128_1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --output=/cluster/tufts/paralab/tawal01/conv-ns3d/pair128_1/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/conv-ns3d/pair128_1/logs/%j.err
set -euo pipefail
cd /cluster/tufts/paralab/tawal01/conv-ns3d/pair128_1
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_X64=true
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 XLA_PYTHON_CLIENT_MEM_FRACTION=.87
export HOME="$PWD" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp cache
sha256sum -c MANIFEST.sha256 --quiet
export SOURCE_COMMIT=fe820bdd015a98854407adf3a38aff28d3780242
echo "host=$(hostname) source_commit=$SOURCE_COMMIT job=$SLURM_JOB_ID"
df -h . | tail -1
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
"$PY" -u experiments/conv-ns3d/v2/study.py pair128_1
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo ALL-DONE
