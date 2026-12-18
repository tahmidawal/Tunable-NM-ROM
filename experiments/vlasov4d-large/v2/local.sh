#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
source /etc/profile.d/jax-mem.sh
exec 8>../.tmp/local.lock
flock 8
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_X64=true
bash /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh /home/tahmid/Dev/.venv/bin/python "$@"
