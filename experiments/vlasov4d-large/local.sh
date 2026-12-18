#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
source /etc/profile.d/jax-mem.sh
exec 9>.tmp/local.lock
flock -n 9 || exit 2
count=$(pgrep -c -f 'jaxrun' || test "$?" = 1)
echo "pgrep count $count"
[[ "$count" =~ ^[012]$ ]] || exit 3
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python "$@"
