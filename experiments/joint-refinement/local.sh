#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp .cache
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=true
source /etc/profile.d/jax-mem.sh
exec 8>.tmp/local.lock
flock -x 8
export JAX_DEFAULT_MATMUL_PRECISION=highest
bash /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh /home/tahmid/Dev/.venv/bin/python "$@"
