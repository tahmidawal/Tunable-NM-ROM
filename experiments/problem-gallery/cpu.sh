#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp .cache/mpl
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/mpl"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /home/tahmid/Dev/.venv/bin/python "$@"
