#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp
exec 9>.tmp/local.lock
flock -n 9 || exit 75
count=$(pgrep -c -f 'jaxrun' || test "$?" = 1)
echo "pgrep count $count"
[ "$count" -lt 3 ] || { echo "Waiting for a slot, did not start" >&2; exit 75; }
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
source /etc/profile.d/jax-mem.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_X64=true
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python "$@"
