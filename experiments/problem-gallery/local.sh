#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp .cache/cuda checks
exec 8>.tmp/lane.lock
flock -n 8 || exit 75
source /etc/profile.d/jax-mem.sh
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export MPLCONFIGDIR="$PWD/.cache/mpl" JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
JAX_DEFAULT_MATMUL_PRECISION=highest bash /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh /home/tahmid/Dev/.venv/bin/python "$@"
