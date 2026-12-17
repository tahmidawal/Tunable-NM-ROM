#!/bin/bash
# Like conv-complexity/process.sh, re-earn acceptance on each call.
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in val01|lad01|mod01|cost01|nat01) ;; *) exit 2;; esac
if ! test -f "runs/$1/LOGS.sha256"; then
    bash cluster/collect.sh "$1" "$2"
fi
source /etc/profile.d/jax-mem.sh
export OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python accept.py "$1"
