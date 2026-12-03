#!/bin/bash
# stage 1b attempt 3: mixed polynomial/decoder leaves (strong form, single-precision network), warm timings; then references
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1b.py"; export JAX_ENABLE_X64=true
for c in devB devC devD devA; do
  $R $c 3 16 0.0025 solver=strong mixed=1 tag=mixed
  $R $c 3 16 0.005 solver=strong mixed=1 tag=mixed
  $R $c 3 16 0.0025 solver=strong mixed=1 tol_up=1e-3 tol_dn=3e-4 tag=mixed
  $R $c 4 16 0.00125 solver=strong mixed=1 tag=mixed
  $R $c 4 16 0.00125 solver=strong mixed=1 tol_up=1e-3 tol_dn=3e-4 tag=mixed
done
for c in devB devC devD; do $R $c 3 16 0.0025 solver=strong mixed=1 f32=0 tag=mixed_double; $R $c 3 16 0.0025 solver=strong mixed=0 tag=all_decoder; done
