# Does the trained-leaf tree's cost stay flat as resolution grows?

`REPORT.md` is written by `report.py` from `REPORT.template.md` (prose, hand-written after the runs) and the saved JSON in `data/`
(the slope table below is generated). Full per-run tables and every fit: `TABLES.md`. Development cases only (devB pulse, devC ridge;
dev3B in 3D); the sealed test cohort was never opened. No retraining: the k = 8 decoder `nonlinear/out/model_k8.pkl` (2D) and the
k = 16 decoder `nonlinear/d3/out/model_k16.pkl` (3D) are used as they are.

## Short answer

**Partly. Where cost is flat, the reason is not the one that makes NM-ROM flat.**

- **Raising the allowed resolution (lmax) at a fixed tolerance costs nothing: slope 0.00.** But the tree never uses the extra
  levels. The trained-leaf tree stops at level 4 (leaf width 1/16) for every lmax from 4 to 9, in both 2D and 3D. The error
  does not change either (0.77% devB, 0.95% devC). lmax is only an upper limit. The tolerance decides how fine the tree gets.
- **Asking for more accuracy is not flat. Total cost grows as (1/smallest leaf)^1.6-1.9, or as (1/error)^1.4-1.8.**
  Per unit of accuracy that is steeper than the polynomial tree, whose cost grows as (1/error)^0.6.
- **The growth follows the features, not the grid.** The number of leaves grows as (1/h)^0.7-0.9. A front alone would give
  slope 1; refining the whole grid would give slope 2. Explicit time steps grow as (1/h)^1.3-1.6. Cost = front leaves x steps.
- **Decoding the output is a dense cost, just as in NM-ROM.** With the tree frozen, decoding grows as M^2 with the output grid.
  At a 4096^2 output it takes 76-84% of the whole trained-leaf query.

## Setup

- 2D Burgers, nu = 0.001, end time 0.25. Error = relative L2 against the spectral reference, the worst of the five evolved outputs.
- **Trained-leaf tree**: `nonlinear/adaptive/atsolve.py` with the step-C base setting (`tol_up=3e-3, tol_split=0.05,
  tol_merge=3e-3, tol_fit=3e-3` + the FAST options) and `dsplit_max = min(lmax, 6)`.
- **Polynomial tree**: the released `atree.solver.burgers`, degree 3, tolerance 1e-2 in sweep (a).
- **Sweep (a)**: lmax = 4..9 at a fixed tolerance. **Sweep (b)**: tolerance tightened at a fixed lmax (6 for the trained tree, 8
  for the polynomial tree). Trained tree `(tol_up, tol_split)` = (1e-2, 0.1), (3e-3, 0.05), (1e-3, 0.02), (3e-4, 0.01);
  polynomial tree 3e-2 .. 1e-3.
- **Decoder range.** The decoder's leaf-size input was trained on levels 3-6 at nu = 0.001, so levels 7-9 are outside its range.
  The lmax 7-9 rows were **not** stopped. In the mixed tree only *polynomial* leaves can sit at those levels, so the rows test the
  method unchanged rather than a decoder pushed outside its range. In practice no leaf went below level 4 in sweep (a) or level 6
  in sweep (b), so the range limit never came into play.
- **Timers.** Warm = median of solves 2 and 3 in a fresh solver; cold = solve 1, including compilation.
  - stepping = the RK4 time loop (synchronised)
  - setup = the initial tree plus the latent fits or the L2 projection, plus evaluating u0 on the 1024^2 pixels the latent fit reads
  - adapt = sensing, fits and regridding
  - decode = rendering the six outputs on an M^2 grid
- Each dimension ran as one cluster job with both methods in the same job, on an **NVIDIA A100 80GB PCIe** (sc2d1, sc3d1).
- Tunable NM-ROM is **cited, not rerun**. Its 2D Burgers mesh ladder already exists (reports/2026-09-19-paper-results.md,
  Table 14, run on an A100-PCIE-40GB). The GPUs differ, so only slopes are compared, never seconds.

## Figures

![cost against resolution](figures/cost_vs_resolution.png)

Top row: sweep (a) against the allowed resolution 2^lmax; at the right, Tunable NM-ROM's reported mesh ladder. Bottom row:
sweep (b) against the resolution the tree actually used (point labels: error). Colours = cost part; solid lines = trained
leaves, dashed lines = polynomial leaves.

![counts and counterfactual](figures/counts_and_counterfactual.png)

Left: leaves against 2^lmax (grey guides: slope 1 = a front, slope 2 = the whole grid). Middle: time steps against the smallest
leaf, all runs. Right: the counterfactual, decoding cost against the output grid with the tree frozen (thin lines: the solve,
which does not change).

## Fitted slopes

alpha = d log(cost) / d log(resolution). Per-run numbers are in `TABLES.md`. The polynomial tree's sweep-(a) slope comes
entirely from lmax 4 -> 6, where it is still under-resolved; from 6 to 9 it is 0.00.

| method | case | sweep | x (resolution) | stepping | setup | adapt | decode (1024^2) | total warm | leaves | steps | error at the ends | points (x: total s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trained-leaf tree | devB_pulse | (a) tol fixed, lmax 4-9 | 2^lmax | -0.00 | -0.04 | -0.01 | +0.00 | -0.00 | -0.00 | -0.00 | 0.77% -> 0.77% | 4: 0.52, 5: 0.51, 6: 0.51, 7: 0.51, 8: 0.51, 9: 0.50 |
| trained-leaf tree | devB_pulse | (b) lmax fixed (6), tol tightened | 1/smallest leaf | +1.65 | +0.20 | +2.47 | +0.09 | +1.57 | +0.66 | +1.30 | 1.05% -> 0.33% | 16: 0.44, 16: 0.51, 32: 1.40, 64: 4.14 |
| trained-leaf tree | devB_pulse | (b) same rows | 1/error | | | | | +1.84 | | | | |
| trained-leaf tree | devB_pulse | frozen tree (lmax 4), output grid refined | M (output grid), 2048-4096 | 0 (not rerun) | 0 | 0 | +2.01 | | | | 0.771% -> 0.773% | 256: 0.40, 512: 0.42, 1024: 0.52, 2048: 0.87, 4096: 2.36 |
| polynomial tree (degree 3) | devB_pulse | (a) tol fixed, lmax 4-9 | 2^lmax | +0.39 | +0.00 | +0.33 | +0.03 | +0.32 | +0.07 | +0.40 | 4.44% -> 1.08% | 4: 0.12, 5: 0.21, 6: 0.39, 7: 0.40, 8: 0.40, 9: 0.39 |
| polynomial tree (degree 3) | devB_pulse | (b) lmax fixed (8), tol tightened | 1/smallest leaf | +1.78 | +0.55 | +1.77 | -0.07 | +1.64 | +0.92 | +1.75 | 3.43% -> 0.08% | 32: 0.17, 64: 0.39, 64: 0.58, 128: 1.62 |
| polynomial tree (degree 3) | devB_pulse | (b) same rows | 1/error | | | | | +0.59 | | | | |
| polynomial tree (degree 3) | devB_pulse | frozen tree (lmax 6), output grid refined | M (output grid), 2048-4096 | 0 (not rerun) | 0 | 0 | +2.21 | | | | 1.045% -> 1.084% | 256: 0.37, 512: 0.38, 1024: 0.39, 2048: 0.44, 4096: 0.71 |
| trained-leaf tree | devC_ridge | (a) tol fixed, lmax 4-9 | 2^lmax | -0.00 | -0.01 | -0.01 | -0.01 | -0.00 | -0.00 | -0.00 | 0.95% -> 0.95% | 4: 0.73, 5: 0.74, 6: 0.75, 7: 0.73, 8: 0.73, 9: 0.73 |
| trained-leaf tree | devC_ridge | (b) lmax fixed (6), tol tightened | 1/smallest leaf | +2.02 | +0.29 | +2.32 | +0.08 | +1.90 | +0.84 | +1.61 | 2.36% -> 0.43% | 16: 0.64, 16: 0.71, 32: 2.11, 64: 9.81 |
| trained-leaf tree | devC_ridge | (b) same rows | 1/error | | | | | +1.37 | | | | |
| trained-leaf tree | devC_ridge | frozen tree (lmax 4), output grid refined | M (output grid), 2048-4096 | 0 (not rerun) | 0 | 0 | +1.98 | | | | 0.926% -> 0.951% | 256: 0.62, 512: 0.64, 1024: 0.73, 2048: 1.08, 4096: 2.49 |
| polynomial tree (degree 3) | devC_ridge | (a) tol fixed, lmax 4-9 | 2^lmax | +0.49 | -0.02 | +0.44 | -0.00 | +0.42 | +0.19 | +0.50 | 7.95% -> 2.04% | 4: 0.15, 5: 0.30, 6: 0.69, 7: 0.70, 8: 0.68, 9: 0.71 |
| polynomial tree (degree 3) | devC_ridge | (b) lmax fixed (8), tol tightened | 1/smallest leaf | +1.55 | +0.56 | +1.69 | -0.01 | +1.52 | +0.91 | +1.47 | 5.17% -> 0.11% | 32: 0.27, 64: 0.69, 128: 1.70, 128: 2.89 |
| polynomial tree (degree 3) | devC_ridge | (b) same rows | 1/error | | | | | +0.60 | | | | |
| polynomial tree (degree 3) | devC_ridge | frozen tree (lmax 6), output grid refined | M (output grid), 2048-4096 | 0 (not rerun) | 0 | 0 | +2.12 | | | | 2.027% -> 2.047% | 256: 0.68, 512: 0.68, 1024: 0.69, 2048: 0.75, 4096: 1.01 |
| Tunable NM-ROM (reported, A100-40GB) | 2D Burgers, Table 14 | mesh ladder, frozen weights | mesh intervals 64-1024 | -0.00 (cached solve) | | | +1.25 (input+output, 256-1024) | +0.14 (+0.52 over 512-1024) | | | 10.86% -> 3.88% | 64: 0.050, 128: 0.048, 256: 0.051, 512: 0.054, 1024: 0.077 |

## Counterfactual: freeze the representation, refine only the grid the answer is drawn on

The tree is frozen at its coarsest adequate lmax (4 for the trained tree, 6 for the polynomial tree). Only the output and
scoring grid is refined, from 256^2 to 4096^2, with the reference evaluated on the same grid.

- **The solve stays flat by construction**, since it never sees the output grid.
- **The error does not move** (devB 0.771% -> 0.773%; devC 0.926% -> 0.951%). The accuracy of the answer is set by the
  representation, not by the grid it is drawn on.
- **Decoding grows as M^2** (slope +2.0 between 2048 and 4096). Per pixel, the trained leaves decode about 6x slower than the
  polynomial leaves (1.9-2.0 s against 0.33-0.34 s for six 4096^2 fields), because each pixel is a network evaluation.
- NM-ROM reports the same split. Its reduced solve is flat (slope -0.00), while dense input and output grow (+1.25 over
  256-1024 intervals) and raise its complete query from 50 ms (64 intervals) to 77 ms (1024 intervals).

## 3D (dev3B pulse, nu = 0.002, trained octree with k = 16)

The 3D results show the same picture.

- **Trained octree:** from lmax 4 to 6, warm time goes 1.42 -> 1.43 s, with 253 leaves, 117 steps and 0.69% error at every lmax.
- **Deeper decoder leaves** (`dhi = lmax - 1`) change nothing either: 1.49 s at lmax 6.
- **Polynomial octree:** grows from lmax 4 to 5 (0.37 -> 0.83 s, error 0.48% -> 0.43%), then stays flat from 5 to 7.
- **Not run:** no tolerance sweep was run in 3D.
- **Cold times:** after the first decoder row they are low because `run3.py` shares compiled kernels between settings, so they
  cannot be compared with the 2D cold times.

## Verdict

**The trained-leaf tree's cost does not depend on the allowed resolution. When more accuracy is asked for, it grows with the
features, not with the grid.**

- **Fixed tolerance, deeper lmax: flat.** Going from lmax 4 to 9 changes no cost part (every slope within +-0.04, in 2D and 3D).
  The tree is limited by the tolerance: it holds the front with about 50-70 leaves at level 4 and never uses deeper levels.
- **This matches NM-ROM's claim in form, not in mechanism.** NM-ROM's stepping slope is -0.00. Its mesh is the grid it projects
  onto, and its fixed latent size keeps its work fixed. The tree's lmax is only an upper limit; its real resolution is chosen
  by the tolerance.
- **Tighter tolerance: cost rises.** The tree refines where the front is, and cost grows as (1/h)^1.6 (devB) and (1/h)^1.9
  (devC). That is far below a uniform explicit grid (about (1/h)^3 in 2D: (1/h)^2 cells times (1/h) steps), but far from flat.
- **Per unit of accuracy the trained-leaf tree scales worse than the polynomial tree:** (1/error)^1.84 and ^1.37, against
  ^0.59 and ^0.60.
- **On the whole query, the tree and NM-ROM agree: neither is resolution-independent end to end.** Dense output decoding grows
  as M^2 for both. For the trained-leaf tree it takes most of the query at fine output grids.

## Why, in plain words

- **Number of front leaves.** Leaves sit where the solution is steep. A steep front in 2D is a curve, so halving the leaf width
  roughly doubles the number of leaves along it. The measured slopes are +0.66 to +0.92, against +2 for refining the whole
  square.
- **Explicit time step.** One global RK4 step is set by the smallest leaf.
  - Polynomial leaves: a mix of the advection limit (step proportional to h) and the diffusion limit (proportional to h^2),
    so steps grow as (1/h)^1.4-1.75.
  - Trained leaves: the step is `cdec * h / umax` with a small `cdec = 0.02`. They therefore take more steps at the same
    smallest leaf (devB at 1/64: 1043 steps against 477-664).
  - Steps x leaves gives the stepping slope.
- **Adaptation.** Every switch, split or merge of a trained leaf needs a latent fit, and the number of these grows with
  refinement. The trained tree's adaptation cost therefore grows fastest of all the cost parts, as (1/h)^2.3-2.5.
- **Decoder evaluation.** During the solve the network is evaluated only at a fixed number of quadrature points per leaf, so
  that cost follows the leaf count. Drawing the answer evaluates it at every output pixel, so decoding follows the output grid
  (M^2), not the tree.

## Files

- `sweep.py`: the 2D driver.
- `d3job.py`: the 3D driver, a wrapper around the unchanged `nonlinear/d3/run3.py`.
- `submit.py`: the lane's submission wrapper with prefix `sc`.
- `report.py`: tables, fits, figures and this file.
- `data/sc2d1_scaling.json` and `data/sc3d1/*.json`: copies of `results/sc2d1/output` and `results/sc3d1/output`.
- Cluster: sc2d1 (27 min) and sc3d1 (6 min), each on one A100 80GB: 0.55 GPU-hours in total.
