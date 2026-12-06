# Adaptive patch tree

A solver for time-dependent PDEs on an adaptive quadtree (2D) or octree (3D). Every leaf of the tree
carries one small polynomial patch (or, in the research code under `nonlinear/`, the output of a trained decoder). The tree refines and coarsens during the solve, following the
solution. There is no training and no linear system: one time step costs a fixed amount of work per leaf.

This repository contains the method, a frozen benchmark with spectral references, the classical
adaptive-mesh baseline (Basilisk), and every result file and figure reported.

- **How the method works:** [docs/METHOD.md](docs/METHOD.md)
- **All methods side by side, in one table:** [docs/COMPARISON.md](docs/COMPARISON.md)
- **Trained nonlinear patches (the tree as a nonlinear reduced-order model):** [nonlinear/README.md](nonlinear/README.md) and [nonlinear/SUMMARY.md](nonlinear/SUMMARY.md)
- **All results, tables and figures:** [results/RESULTS.md](results/RESULTS.md)

![2D Burgers: error against solve time](results/figures/burgers2d_error_time.png)
![3D Burgers: error against solve time](results/figures/burgers3d_error_time.png)

## What is here

| Path | What it is |
|---|---|
| `atree/tree.py` | Quadtree / octree bookkeeping: leaves, faces between leaves, 2:1 balance, refine and coarsen |
| `atree/dg.py` | The patches: polynomial tables, right-hand side (volume and face terms), transfer between trees |
| `atree/solver.py` | The adaptive loop, the time step, and the two equation sets (Burgers, Navier-Stokes with optional immersed solids) |
| `nonlinear/` | Trained decoder leaves: one network shared by every leaf, mixed with polynomial leaves. `nonlinear/adaptive/` puts them on a quadtree that splits and merges during the solve. Research code for 2D Burgers, with the trained weights and all results |
| `bench/` | Benchmark cases, spectral reference solvers, scoring |
| `scripts/` | One script per step: make references, run ours, run Basilisk, make the report |
| `baselines/basilisk/` | Sources and build steps for the classical adaptive-mesh baseline |
| `baselines/study_code/` | Earlier methods of the study (overlapping patch tree, POD / autoencoder / CROM-style), for the record |
| `results/` | Result JSON files, figures and the generated report |
| `tests/` | Checks of the tree, exact transfer, conservation, convergence order and the time-step limits |

## Problems solved

| Problem | Equation | Domain | Cases |
|---|---|---|---|
| 2D Burgers | `u_t + u (u_x + u_y) = nu Lap u` | unit square, `u = 0` on walls, to t = 0.25 | smooth, pulse, thin ridge, two pulses; viscosity 0.001 and 0.00025 |
| 3D Burgers | `u_t + u (u_x + u_y + u_z) = nu Lap u` | unit cube, `u = 0` on walls, to t = 0.25 | smooth, pulse, thin sheet, two pulses; viscosity 0.002 |
| 2D Navier-Stokes | incompressible; ours in weakly compressible form | periodic unit square, to t = 1.2 | double shear layers at Reynolds 2,000 and 10,000 |
| Flow past a cylinder | same, with an immersed cylinder | channel 2.2 x 0.41 (DFG 2D-2 benchmark) | vortex shedding at Reynolds 100 |

The error of a run is the relative L2 difference from the spectral reference on a uniform grid,
worst over the output times.

## Reproduce

Requirements: Python 3.10+, JAX with a GPU (CPU works for the small cases), numpy, scipy, matplotlib.
All results here were run in double precision on one NVIDIA A100 (80 GB).

```bash
pip install -U "jax[cuda12]" numpy scipy matplotlib pytest

# 0. checks (about a minute)
python -m pytest tests -q

# 1. references: spectral solves of every case (15-30 minutes on one GPU; the 3D ones need about 40 GB of GPU memory)
python scripts/make_all_references.py --out refs
mkdir -p results/refs && for n in burgers2d burgers2d_hard burgers3d ns; do cp refs/$n/result.json results/refs/$n.json; done

# 2. ours (each line: a sweep of degrees and tolerances; minutes each)
python scripts/run_burgers.py --out results/burgers2d      --refs refs/burgers2d      --dim 2 --cases devA,devB,devC,devD --fields 1 --plan "$(cat results/plans/burgers2d.txt)"
python scripts/run_burgers.py --out results/burgers2d_hard --refs refs/burgers2d_hard --dim 2 --nu 0.00025 --cases devA,devB,devC,devD --fields 1 --plan "$(cat results/plans/burgers2d_hard.txt)"
python scripts/run_burgers.py --out results/burgers3d      --refs refs/burgers3d      --dim 3 --cases dev3A,dev3B,dev3C,dev3D --fields 1 --plan "$(cat results/plans/burgers3d.txt)"
python scripts/run_ns.py      --out results/ns             --refs refs/ns             --fields 1 --plan "$(cat results/plans/ns.txt)"

# 3. classical adaptive-mesh baseline (CPU, one core per run; build it first, see baselines/basilisk/README.md)
B=baselines/basilisk/bin
python scripts/run_basilisk.py    --out results/basilisk_burgers2d      --bin $B --ref-json refs/burgers2d/result.json      --dim 2 --nus 0.001   --levels 7,8,9,10,11 --tols 3e-3,1e-3,3e-4 --uniform-levels 7,8,9,10
python scripts/run_basilisk.py    --out results/basilisk_burgers2d_hard --bin $B --ref-json refs/burgers2d_hard/result.json --dim 2 --nus 0.00025 --levels 9,10,11,12 --tols 1e-3,3e-4 --uniform-levels 8,9,10
python scripts/run_basilisk.py    --out results/basilisk_burgers3d      --bin $B --ref-json refs/burgers3d/result.json      --dim 3 --nus 0.002   --levels 6,7,8 --tols 3e-3,1e-3 --uniform-levels 6,7
python scripts/run_basilisk_ns.py --out results/basilisk_ns             --bin $B/shear --ref-json refs/ns/result.json --levels 7,8,9,10 --tols 1e-2,3e-3,1e-3 --uniform-levels 6,7,8,9

# 3b. ours on one CPU core (the like-for-like comparison with Basilisk)
export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1
taskset -c 0 python scripts/run_burgers.py --out results/cpu/burgers2d --refs refs/burgers2d --dim 2 --cases devB,devC,devD --plan "2:1e-2:8;3:1e-2:8;3:3e-3:8;3:1e-3:8;4:1e-3:7;4:3e-4:7"
taskset -c 0 python scripts/run_burgers.py --out results/cpu/burgers3d --refs refs/burgers3d --dim 3 --cases dev3B,dev3C,dev3D --plan "3:3e-2:6;3:1e-2:6;2:3e-2:7;3:5e-3:6"
unset JAX_PLATFORMS XLA_FLAGS OMP_NUM_THREADS

# 3c. the same patches on a uniform tree (shows what the adaptivity buys)
python scripts/run_burgers.py --out results/uniform/burgers2d --refs refs/burgers2d --dim 2 --cases devB,devC,devD --adapt 0 --plan "3:0:5;3:0:6;3:0:7;2:0:6;2:0:7;2:0:8"
python scripts/run_burgers.py --out results/uniform/burgers3d --refs refs/burgers3d --dim 3 --cases dev3B,dev3C,dev3D --adapt 0 --plan "3:0:4;3:0:5;2:0:5;2:0:6"

# 3d. flow past a cylinder (ours: about 6-40 minutes per run on one GPU; Basilisk: build bin/cylinder first)
for m in "--inset 2 --smooth 0.15" "--inset 3 --smooth 0.25"; do
  python scripts/run_cylinder.py --out results/cylinder/run_${m// /_} --plan "3:1e-2:4:0.1;3:1e-2:5:0.1;3:1e-2:6:0.1" --end 5 --window 1.7 --regrid-every 64 --cfl 1.0 $m --fields 1
done
python scripts/run_basilisk_cylinder.py --out results/basilisk_cylinder --bin baselines/basilisk/bin/cylinder

# 4. tables and figures
python scripts/make_report.py
```

A quick single run, for a first look (about 20 seconds including compilation):

```bash
python scripts/make_references.py --out refs/burgers2d --dim 2 --cases devB
python scripts/run_burgers.py --out /tmp/try --refs refs/burgers2d --dim 2 --cases devB --plan "3:1e-2:8"
```

`--plan` lists runs as `degree:tolerance:deepest level` (Navier-Stokes adds `:Mach number`), separated by `;`.

## Using the solver on your own problem

```python
import numpy as np
from atree import solver, dg

sv = solver.burgers(d=2, p=3, nu=1e-3, tol=3e-3, lmax=8)             # degree 3 patches, quadtree up to level 8
u0 = lambda pts: (np.sin(np.pi*pts[:, 0])**2*np.sin(np.pi*pts[:, 1])**2)[None]   # (1, n) values at (n, 2) points
saved, info = sv.run(u0, outputs=[0.1, 0.25])
lev, idx, coeffs = saved[0.25]                                      # leaves (level, index) and patch coefficients
u = dg.to_grid(sv.ref, 2, lev, idx, coeffs, 512)                    # values on a uniform 512 x 512 grid
```

A new equation needs a flux function, its fastest wave speed and a viscosity: see `burgers` and
`weakly_compressible` at the end of `atree/solver.py`.

## Limits to keep in mind

- The trained-decoder leaves (`nonlinear/`) give fewer unknowns and larger leaves, and `nonlinear/adaptive/` makes that tree adaptive (leaves split and merge, tested). At equal error on one A100 the adaptive decoder tree needs 1.4-4.2 times fewer unknowns on front cases and is about equal to 1.35 times faster than the adaptive polynomial tree at viscosity 0.001 (up to 2.1 times with a distilled decoder), about equal at 0.00025, and slower on smooth fields; the outcome depends on the refinement thresholds and the GPU (see `nonlinear/adaptive/SUMMARY.md`).
- Two independent reviews judged the learned version to be a discontinuous-Galerkin tree whose leaves can be trained local reduced models, rather than a reduced-order model of the whole problem: the number of unknowns still grows with the number of leaves.
- The spatial discretization of the polynomial tree is a standard adaptive discontinuous Galerkin method; see the last section of
  [docs/METHOD.md](docs/METHOD.md) for what is and is not new.
- Double precision: importing `atree` switches JAX to 64-bit floats (the solver is written for it); set `ATREE_ALLOW_FLOAT32=1` to opt out.
- Timings of ours are "warm": just-in-time compilation is excluded and costs seconds to tens of seconds the first time.
- Ours ran on a GPU and Basilisk on one CPU core; single-core runs of ours are included for the like-for-like comparison.
- Results are on development cases. A sealed test set from the study has not been scored.
- Navier-Stokes is solved in a weakly compressible form (error of order Mach squared against the incompressible reference).
- Explicit time stepping: the step shrinks with the smallest leaf, and with viscosity like the leaf width squared.
