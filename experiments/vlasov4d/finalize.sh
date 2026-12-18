#!/bin/bash
# Recheck original archives, rebuild fits, then regenerate the outputs or compare bytes.
set -euo pipefail
cd "$(dirname "$0")"
for a in val01 lad01 mod01 cost01 nat01; do
  bash process.sh "$a"
done
source /etc/profile.d/jax-mem.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
run_analysis() {
  JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python -W error::RuntimeWarning "$@"
}
run_analysis test_stats.py
run_analysis fits.py
run_analysis audit2.py r2l r2t n2lb n2t m2l m2t s2l x2l x2t c2l c2t
run_analysis test_matching.py
run_analysis fits2.py
run_analysis reselect.py
if [[ "${1:-}" != --check ]]; then
    run_analysis make_setup.py
    run_analysis make_report.py
fi
run_analysis make_setup.py --check
run_analysis make_report.py --check
