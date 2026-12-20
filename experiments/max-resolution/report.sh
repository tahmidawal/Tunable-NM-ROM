#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp .cache/mpl
export JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$PWD/.tmp" MPLCONFIGDIR="$PWD/.cache/mpl" XDG_CACHE_HOME="$PWD/.cache"
exec /home/tahmid/Dev/.venv/bin/python "$@"
