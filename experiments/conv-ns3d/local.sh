#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source /etc/profile.d/jax-mem.sh
export PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=true XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.tmp" OPENBLAS_NUM_THREADS=2
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python "$@"
