#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source /etc/profile.d/jax-mem.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_X64=true
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python "$@"
