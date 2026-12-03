#!/bin/bash
# stage 1b attempt 1: network values + tangent only, derivatives from the nodal polynomial interpolant (existing DG operators)
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1b.py"; export JAX_ENABLE_X64=true
for nq in 16 24 32 48; do $R devB 3 $nq 0.0025 mixed=0 tag=nodal repeats=2; done
$R devB 3 16 0.000625 mixed=0 tag=nodal repeats=1
$R devB 3 32 0.0025 mixed=0 f32=0 tag=nodal repeats=2
for c in devC devD; do $R $c 3 32 0.0025 mixed=0 tag=nodal repeats=2; done
