#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp .cache
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=true
source /etc/profile.d/jax-mem.sh
exec 8>.tmp/local.lock
flock -x 8
while true; do
    count=$(pgrep -c -f 'jaxrun' || test "$?" = 1)
    if [[ "$count" =~ ^[012]$ ]]; then break; fi
    echo "Waiting for local capacity ($count matches)" >&2
    sleep 20
done
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python "$@"
