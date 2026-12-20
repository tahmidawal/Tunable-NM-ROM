#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>.local.lock
flock -x 8
source /etc/profile.d/jax-mem.sh
export JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
JAX_DEFAULT_MATMUL_PRECISION=highest bash /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh /home/tahmid/Dev/.venv/bin/python "$@"
