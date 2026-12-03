#!/bin/bash
# after sweep4 (argument: its PID): the reference settings with single-precision network evaluations (warm timing)
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1.py"; export JAX_ENABLE_X64=true
while ps -p $1 > /dev/null; do sleep 5; done
for c in devB devC devD devA; do $R $c 3 16 0.0025 f32=1 tag=single repeats=2; done
for c in devC devD; do $R $c 4 16 0.00125 f32=1 tag=single repeats=2; done
