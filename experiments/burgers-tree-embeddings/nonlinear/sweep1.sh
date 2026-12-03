#!/bin/bash
# first sweeps on devB, level 3: time step at nq = 32, then quadrature points at dt = 1e-3 (one GPU job at a time)
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1.py"; export JAX_ENABLE_X64=true
for dt in 0.0025 0.005 0.01 0.025; do $R devB 3 32 $dt tag=dt_sweep repeats=1; done
for nq in 8 12 16 24 48; do $R devB 3 $nq 0.001 tag=nq_sweep repeats=1; done
$R devB 3 32 0.001 tag=nq_sweep repeats=2
