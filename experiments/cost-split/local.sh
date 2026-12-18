#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp .cache/cuda
exec 9>.tmp/local.lock
flock -n 9 || exit 75
count=$(pgrep -c -f 'jaxrun' || test "$?" -eq 1)
echo "pgrep count $count"
if (( count >= 3 )); then
  echo 'Shared limit reached. No local process launched.' >&2
  exit 75
fi
source /etc/profile.d/jax-mem.sh
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export MPLCONFIGDIR="$PWD/.cache/mpl" JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python "$@"
