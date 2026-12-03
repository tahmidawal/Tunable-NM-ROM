#!/bin/bash
# after sweep7 (argument: its PID): the polynomial tree in single precision, adaptive and fixed uniform
cd "$(dirname "$0")"
while ps -p $1 > /dev/null; do sleep 5; done
JAX_ENABLE_X64=false jaxrun /home/tahmid/Dev/.venv/bin/python poly_single.py "3:1e-2:8;3:3e-3:8;2:1e-2:8" 1
JAX_ENABLE_X64=false jaxrun /home/tahmid/Dev/.venv/bin/python poly_single.py "3:1e-2:5;3:1e-2:6;2:1e-2:6;5:1e-2:5" 0
