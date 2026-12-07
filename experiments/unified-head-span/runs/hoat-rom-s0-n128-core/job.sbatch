#!/usr/bin/env bash
#SBATCH --job-name=uhs_hoat-rom-s0-n128-core
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80G|h100|h200
#SBATCH --dependency=afterok:7946273
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=job.log
#SBATCH --error=job.log
set -euo pipefail
TASK_ROOT="$SLURM_SUBMIT_DIR"
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$TASK_ROOT/tmp" XDG_CACHE_HOME="$TASK_ROOT/cache" CUDA_CACHE_PATH="$TASK_ROOT/cache/cuda"
export MPLCONFIGDIR="$TASK_ROOT/cache/matplotlib"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
export SOURCE_COMMIT="$(cat "$TASK_ROOT/COMMIT.txt")"
LANE="$TASK_ROOT/code/experiments/unified-head-span"
echo "source_commit=$SOURCE_COMMIT job=$SLURM_JOB_ID host=$(hostname)"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
df -h /cluster/tufts/paralab
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
cd "$LANE/hard"
"$PY" -u ns3d-hard/hoat.py --config "$LANE/configs/hoat-rom-s0-n128-core.json" --out "$TASK_ROOT/output"
echo 'RUN_EXIT=0'
