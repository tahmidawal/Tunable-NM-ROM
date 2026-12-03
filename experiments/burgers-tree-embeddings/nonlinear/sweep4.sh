#!/bin/bash
# after sweep3 (argument: its PID): does re-fitting from the solver's own field fix the "front enters a flat leaf" failure (devB, level 4)?
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1.py"; export JAX_ENABLE_X64=true
while ps -p $1 > /dev/null; do sleep 5; done
$R devB 4 16 0.00125 refit=10 tag=refit repeats=2
$R devB 4 16 0.0025 refit=5 tag=refit repeats=1
$R devB 3 16 0.005 refit=5 tag=refit repeats=2
$R devD 3 16 0.005 refit=5 tag=refit repeats=1
