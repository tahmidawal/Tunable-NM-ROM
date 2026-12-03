#!/bin/bash
# stage 1c: unseen viscosity 0.00025, zero-shot. Argument: PID of the running polynomial-tree job to wait for.
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1b.py"; export JAX_ENABLE_X64=true
while ps -p $1 > /dev/null; do sleep 5; done
$R devB 5 16 0.000625 solver=strong mixed=1 nu=0.00025 tag=lownu
jaxrun /home/tahmid/Dev/.venv/bin/python lownu0.py
for c in devC devD; do $R $c 5 16 0.000625 solver=strong mixed=1 nu=0.00025 tag=lownu; done
for c in devB devC devD; do
  $R $c 5 16 0.00125 solver=strong mixed=1 nu=0.00025 tag=lownu
  $R $c 6 16 0.0003125 solver=strong mixed=1 nu=0.00025 tag=lownu
  $R $c 5 16 0.000625 solver=strong mixed=1 nu=0.00025 tol_up=1e-3 tol_dn=3e-4 tag=lownu
done
JAX_ENABLE_X64=false jaxrun /home/tahmid/Dev/.venv/bin/python poly_single.py "3:1e-2:9;3:3e-3:9;2:3e-3:9;2:1e-2:9;3:1e-3:9" 1 0.00025
