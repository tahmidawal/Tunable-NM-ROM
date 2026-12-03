#!/bin/bash
# after sweep10 (argument: its PID): tighter polynomial-tree runs at viscosity 0.00025 (double), to bracket the level-6 decoder errors
while ps -p $1 > /dev/null; do sleep 5; done
cd /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-18-burgers-tree-embeddings/experiments/burgers-tree-embeddings/release/adaptive-patch-tree
JAX_ENABLE_X64=true jaxrun /home/tahmid/Dev/.venv/bin/python scripts/run_burgers.py --out /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-18-burgers-tree-embeddings/experiments/burgers-tree-embeddings/nonlinear/out/polytree_lownu_tight --refs /home/tahmid/Dev/patch-tree-refs/burgers2d_hard --dim 2 --nu 0.00025 --cases devB,devC,devD --plan "3:1e-3:9;2:1e-3:9" --repeats 2 > /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-18-burgers-tree-embeddings/experiments/burgers-tree-embeddings/nonlinear/out/polytree_lownu_tight.log 2>&1
