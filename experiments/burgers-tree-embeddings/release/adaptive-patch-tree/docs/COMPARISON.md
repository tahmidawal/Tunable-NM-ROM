# All methods side by side

Compiled by hand on 2026-12-04 from the result files: `results/RESULTS.md` and `results/**/result.json` (polynomial tree, spectral, the
first Basilisk runs), `nonlinear/SUMMARY.md` and `nonlinear/adaptive/SUMMARY.md` (trained-decoder trees), `results/study/` (earlier
reduced-model rows), and the private baselines repository (original codes pinned by commit: Basilisk re-runs, AMReX, DendroJAX, pyMOR,
the authors' NM-ROM and Neural Galerkin codes). Those files are the source of every number; if they disagree with this page, they are right.

Error is the relative L2 distance from the reference, worst over the output times; time is warm solve time. Where three values are
given they are for the three sharp cases in order.

## 2D Burgers, viscosity 0.001 (pulse / ridge / two pulses)

| Method | Kind | Error | Time | Unknowns | Training |
|---|---|---|---|---|---|
| **Polynomial tree** (`atree/`) | adaptive tree | 1% | 0.19 / 0.82 / 0.69 s | 1,300-5,000 | none |
| **Polynomial tree, one CPU core** | same | 1% | 0.09 / 1.22 / 0.46 s | same | none |
| **Adaptive tree with trained decoder** (`nonlinear/adaptive/`) | adaptive tree, trained leaves | 0.77 / 0.95 / 0.77% | 0.36 / 0.57 / 0.41 s | 750-1,000 | once, 31 minutes |
| **Same, distilled decoder** | same | 0.77 / 0.93 / 1.10% | 0.28 / 0.35 / 0.33 s | similar | once |
| Basilisk, one CPU core | classical quadtree | 1% | 0.6 / 1.5 / 1.2 s | 3,500-8,200 cells | none |
| Uniform spectral | classical, boxes only | 1% | 0.07 / 0.23 / 0.07 s | 4,000-16,000 | none |
| POD + LSPG (own implementation, no hyper-reduction) | linear reduced model | 0.4-1.5% | 36 / 128 / 36 s | 2,048-4,096 | 504 cases |
| POD-Galerkin + DEIM (pyMOR library) | linear reduced model | 2.9-29%; 21 of 48 runs diverged | 12-18 s | 256-2,048 | 504 cases |
| NM-ROM (authors' code) | nonlinear reduced model | fails on unseen initial fields (Galerkin 33-76%) | about 65 s | 10 | 4 or 12 fields |
| Autoencoder NM-ROM (own implementation) | nonlinear reduced model | 18-25% | 3-8 s | 64-256 | minutes |
| CROM-style network (own implementation) | nonlinear reduced model | 2.6-2.8% | 49 s | 64 | over an hour |
| CROM (authors' code) | nonlinear reduced model | 18-64% (already 12-33% at the initial time) | 5-7 s | 6 | 24 cases, 1.95 hours |
| DD-NM-ROM (authors' code, 2 x 2 subdomains, shared decoder) | nonlinear reduced model, domain decomposition | 15-45% (its own 98 x 98 full-order solve: 1.2-12%) | 5.5-10.5 s | 156 | 120 cases, 17 min |
| Neural Galerkin (authors' code) | network evolved by the equation | smooth 6.2%; pulse 26-29%; two pulses 114%; ridge diverged (did not reach the final time in 2 hours) | 2,390 s; 314-741 s; 1,166 s; over 7,200 s | 200 | none |
| First (overlapping) tree of the study | adaptive tree | 1% | 17 / 45 / 24 s | 4,000-10,000 | none |

## 2D Burgers, viscosity 0.00025

| Method | Error | Time |
|---|---|---|
| **Polynomial tree** | 1% | 0.81 / 2.39 / 1.02 s |
| **Adaptive tree with trained decoder** | 1.1-1.3% | 0.64 / 1.33 / 0.88 s |
| Basilisk, one CPU core | 1% | 10 / 36 / 26 s |
| Uniform spectral | 1% | 1.3 s |

## 3D Burgers, viscosity 0.002 (pulse / thin sheet / two pulses)

| Method | Error | Time |
|---|---|---|
| **Polynomial tree** | 1% | 0.36 / 3.1 / 0.83 s |
| **Polynomial tree, tighter** | 0.07-0.11% | 2.3-32 s |
| **Polynomial tree, one CPU core** | 1% | 0.96 / 40 / 7.5 s |
| Basilisk octree, one CPU core | 1% | 2.2 / 187 / 62 s |
| DendroJAX (private paralab octree code; our Burgers application) | 0.014 / 0.055 / 0.013% | 28 / 32 / 28 s |
| Uniform spectral | 1% | 0.05 / 5.3 / 0.26 s |

## 2D Navier-Stokes, double shear layers

| Method | Reynolds 2,000 | Reynolds 10,000 |
|---|---|---|
| **Polynomial tree, one GPU** (weakly compressible) | 0.41% in 14 s | 0.90% in 65 s |
| **Polynomial tree, one CPU core** | 1.3% in 18 s; 0.41% in 119 s | 4.7% in 76 s; 2.5% in 500 s |
| AMReX incflo, one CPU core | 0.26% in 4 s; 0.06% in 32 s | 1.9% in 36-39 s; 0.3% in 210-342 s |
| Basilisk, one CPU core | 0.96% in 1.0 s | 2.4% in 101 s; 0.85% in 623 s |
| Uniform spectral | below 0.001% in 0.5 s | below 0.001% in 0.8 s |

## Flow past a cylinder (DFG 2D-2, Reynolds 100)

| Method | Drag error | Lift error | Seconds per simulated time unit |
|---|---|---|---|
| **Polynomial tree with an immersed cylinder** (leaf 1/12 to 1/23 of the diameter) | 0.2-1.9% | 0.6-5.6% | 74-156 |
| Basilisk, its best three runs | 0.7-1.1% | 2.7-5.1% | 137-399 |
| Body-fitted finite elements (earlier study) | 0.01% | 0.04% | 381 |
| Trained POD-Galerkin, rank 16 (earlier study) | 0.02% against the finite-element solution | | 0.28 s per rollout after training |

## In one line each

- **Reduced-order models on 2D Burgers:** none reaches 1% in under 36 s; the authors' NM-ROM fails on initial fields it was not trained on; hyper-reduced POD is unstable or slower than the solver it reduces.
- **Basilisk:** slower than the polynomial tree on Burgers in 2D and 3D (also one CPU core each), and narrowly on the cylinder.
- **AMReX:** faster and more accurate than the polynomial tree on Navier-Stokes, like for like on one CPU core.
- **DendroJAX:** the polynomial tree is faster down to about 0.1% error; DendroJAX is more accurate beyond that, at 25 s or more.
- **Uniform spectral solvers:** faster on these simple boxes except the 3D sheet at 1%; they cannot handle the cylinder.
- **Trained-decoder tree against polynomial tree:** 1.4-4.2 times fewer unknowns on front cases; time between equal and 1.35 times faster on an A100 at viscosity 0.001, about equal at 0.00025, slower on smooth fields and on the local GPU, and sensitive to the refinement thresholds.

## Read with care

- **Hardware differs.** The trees, the spectral solvers, DendroJAX and the reduced models ran on one A100 GPU; Basilisk and AMReX on one CPU core. The one-CPU-core rows of the polynomial tree are the like-for-like comparison.
- **Warm timing.** The trees are compiled just in time; compilation (seconds to tens of seconds) is excluded, except on the cylinder.
- **"Own implementation" rows** are the study's reimplementations; they are kept beside, not instead of, the authors' codes.
- **Categories of the original codes** (unmodified, minimal patch, third-party library) and every patch are recorded in the baselines repository.
- **Development cases only.** Settings were explored on them. The sealed test cohort has not been scored.
- **CROM (authors' code)** used the authors' example training command (latent size 6, 16,000 epochs) on 24 training cases; larger training sets, larger latent sizes and the authors' other presets were not run. An earlier version of this page wrongly said its training was too slow; the first cluster runs had stalled at start-up because of our job setup.
- **DD-NM-ROM (authors' code)** ran with the authors' inputs on their 2 x 2 layout (98 x 98 grid). A run on a 198 x 198 grid trained but its online stage did not finish in the 10-hour job limit.
