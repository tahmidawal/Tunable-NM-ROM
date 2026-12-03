#!/bin/bash
# after sweep9 (argument: its PID): does switching later avoid the latent overshoot on the ridge at level 4?
cd "$(dirname "$0")"; R="jaxrun /home/tahmid/Dev/.venv/bin/python run_stage1b.py"; export JAX_ENABLE_X64=true
while ps -p $1 > /dev/null; do sleep 5; done
$R devC 4 16 0.00125 solver=strong mixed=1 tol_up=1e-2 tol_dn=3e-3 tag=late_switch
$R devC 4 16 0.00125 solver=strong mixed=1 tol_up=3e-2 tol_dn=1e-2 tag=late_switch
