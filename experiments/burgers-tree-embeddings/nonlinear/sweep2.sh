#!/bin/bash
# all development cases, levels 3 and 4: reference setting (nq = 16, dt = 2.5e-3, warm timing), then time-step and quadrature sweeps
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1.py"; export JAX_ENABLE_X64=true
for c in devB devC devD devA; do for l in 3 4; do $R $c $l 16 0.0025 tag=main repeats=2; done; done
for c in devC devD devA; do for dt in 0.005 0.01 0.025; do $R $c 3 16 $dt tag=dt_sweep repeats=1; done; done
for c in devB devC devD; do for dt in 0.005 0.01; do $R $c 4 16 $dt tag=dt_sweep repeats=1; done; done
for c in devC devD; do for nq in 8 12 24 32; do $R $c 3 $nq 0.0025 tag=nq_sweep repeats=1; done; done
for c in devB devC devD; do for nq in 4 8 12 24; do $R $c 4 $nq 0.0025 tag=nq_sweep repeats=1; done; done
