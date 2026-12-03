#!/bin/bash
# (replaces the first draft; the rest of sweep2's quadrature runs was stopped to shorten the queue and the essentials moved here)
# level 4 at smaller steps (warm), fastest settings that held the error at level 3, single precision, profile, re-fit, penalty, damping
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1.py"; export JAX_ENABLE_X64=true
for c in devB devC devD; do $R $c 4 16 0.00125 tag=dt_sweep repeats=2; done
for c in devB devD; do $R $c 3 8 0.005 tag=fast repeats=2; $R $c 3 8 0.005 f32=1 tag=fast repeats=2; done
$R devC 3 8 0.0025 tag=fast repeats=2; $R devC 3 8 0.0025 f32=1 tag=fast repeats=2
jaxrun /home/tahmid/Dev/.venv/bin/python profile1.py
$R devC 3 16 0.0025 refit=5 tag=refit repeats=2; $R devC 3 16 0.00125 tag=dt_sweep repeats=1
for nq in 12 24 32; do $R devC 3 $nq 0.0025 tag=nq_sweep repeats=1; done
for nq in 8 16; do $R devD 3 $nq 0.0025 tag=nq_sweep repeats=1; done
for pen in 1 100; do $R devC 3 16 0.0025 pen=$pen tag=penalty repeats=1; done
$R devC 3 16 0.0025 damp=1e-6 tag=damping repeats=1
$R devC 4 16 0.000625 tag=dt_sweep repeats=1; $R devC 4 16 0.0025 refit=5 tag=refit repeats=1
