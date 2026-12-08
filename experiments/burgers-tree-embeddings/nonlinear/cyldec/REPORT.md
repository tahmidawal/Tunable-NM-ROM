# Incompressible cylinder leaves: experiment in progress

Provisional developed polynomial force results and retained startup failures. Numerical sensitivity checks and trained-leaf comparisons are still pending.

The polynomial solver uses weak DG momentum equations and a compatible tree pressure projection. The implicit variant treats viscosity and immersed-body damping through the same verified sparse weak operator. A polynomial setting passes the four-force, half-step and pressure-tolerance checks, with order/mask uncertainty still disclosed. The independent shared decoder and equal-size POD are trained and retained; full developed comparisons are running.

## Required comparison

| Method | Force qualification | Evolved unknowns | Cold / warm seconds per simulated time unit |
|---|---|---:|---|
| Trained incompressible leaves | Trained independently; developed-force comparisons pending | — | — |
| Polynomial incompressible leaves | Scaffold force, time and pressure checks passed; new controls pending | See complete invocation table | Provisional cold timing only |
| Same-size POD leaves | Same donor data and coordinate count; developed comparisons pending | — | — |
| Released weakly compressible tree | Cited below; retained A100 results | Cited below | Includes compilation; different allocation |
| Basilisk and finite elements | Cited below; CPU hardware | Cited below | Different hardware and protocols |
| Earlier global reduced models | Cited below; different training/scoring protocol | Cited below | Rollout after training |

## Independent training and the actual leaf states

The selected shared decoder has 6 coefficients per axis in its output (degree 5), 3 per axis in its low space (degree 2) and 4 learned coordinates. Each active trained leaf evolves 18 independent bulk velocity coefficients plus 4 trained coordinates, totaling 22. Same-size POD has the same total. The full untrained polynomial-complement control instead evolves 8 enrichment coordinates, totaling 26. Pressure, reconstructed quadrature fields, fixed constraint matrices and learned weights are auxiliary storage, not hidden evolved coordinates.

The fixed complement preserves the declared divergence and normal-trace constraints. The nonlinear encoder/decoder and POD modes are fitted from independent flows; the complement itself is not learned. The full polynomial-complement control uses an identity map through that entire space and the same acceptance test, preventing enrichment or switching rules from being credited to training. [Model provenance](models/provenance.json), [small retained weights](models/selected.pkl).

| Reynolds | Role | Samples by tree level | Snapshot time range | Reservoir seed | Dataset SHA256 |
|---:|---|---|---|---:|---|
| 90 | training | 0: 1331, 1: 8192, 2: 8192, 3: 7586 | 2–8 | 2026120791 | `454fbb03b554ff5a` |
| 110 | training | 0: 1331, 1: 8192, 2: 8192, 3: 8192 | 2–8 | 2026120811 | `125f5fdd0a71f8b6` |
| 80 | validation only | 0: 1331, 1: 8192, 2: 8192, 3: 5675 | 2–8 | 2026120781 | `320a20df0b8476e9` |

Choose smallest output order/latent size within 95% of the best mean level-two validation representation-gate fraction; require p99 tangent condition below 1e6.

All validation entries below are snapshot representation errors, not force errors. The full-field error includes an architecture floor: components outside the entire constrained polynomial complement cannot be recovered by adding network capacity. Complement MSE normalizes the projected high-order vector before fitting; it is not a relative error of the entire velocity field.

| Candidate / level | Selected | Nonlinear / POD complement MSE | Full-field median error: nonlinear / POD | Full-field p95: nonlinear / POD | Architecture floor, median | Tangent p99 condition | Additivity defect, median |
|---|---|---|---|---|---:|---:|---:|
| q6_b3_k4 / 0 | True | 0.105165 / 0.189482 | 1.9725% / 1.9949% | 14.998% / 15.069% | 1.9524% | 4.48335 | 0.301102 |
| q6_b3_k4 / 1 | True | 0.0525767 / 0.0780735 | 0.4413% / 0.44234% | 3.2708% / 3.2722% | 0.44017% | 3.77538 | 0.144208 |
| q6_b3_k4 / 2 | True | 0.0396791 / 0.0403029 | 0.10857% / 0.10864% | 0.69343% / 0.69393% | 0.1085% | 3.41226 | 0.0702803 |
| q8_b3_k8 / 0 | False | 0.0529136 / 0.0781295 | 1.9211% / 1.9268% | 14.519% / 14.592% | 1.9041% | 3.45814 | 0.176696 |
| q8_b3_k8 / 1 | False | 0.0435598 / 0.0653984 | 0.43516% / 0.43606% | 3.1893% / 3.194% | 0.43357% | 3.6094 | 0.111337 |
| q8_b3_k8 / 2 | False | 0.025575 / 0.027918 | 0.10327% / 0.10328% | 0.68514% / 0.68591% | 0.1032% | 3.79153 | 0.0659579 |

| Candidate | Initial validation MSE | Relative parameter change | Parameters | Training / validation samples |
|---|---:|---:|---:|---|
| q6_b3_k4 | 0.103753 | 1.55656 | 3052 | 35430 / 17715 |
| q8_b3_k8 | 0.0749384 | 1.64642 | 4804 | 35430 / 17715 |

## Pressure backend selection on independent startup flow

Exploratory coupling selection on Re80 startup; no developed-force qualification or learned-leaf speedup is inferred.

Use direct pressure only if all donor startup repetitions complete, the field gap is below 1e-7, direct residuals are below 1e-10, and the warm median is at least 1.5 times faster than CG.

| Backend | All warm seconds per simulated unit | Median | Range | Outliers |
|---|---|---:|---|---:|
| cg | 437.352, 437.283, 436.342 | 437.283 | 436.342–437.352 | 0 |
| direct | 169.804, 169.8, 169.778 | 169.8 | 169.778–169.804 | 0 |

Selected `direct`. The CG/direct median ratio is 2.57529, the final relative velocity gap is 3.38505e-11, and the maximum direct pressure residual is 5.74224e-14. These comparisons are within the training allocation. They establish neither a developed-flow timing nor a trained-over-POD/polynomial advantage. Host factorization, solves and transfers remain online costs. A direct solve has no iterative tolerance; full force qualification uses an independent tight-CG cross-check.

## Every retained solver invocation

All times below remain provisional for the final comparison. Startup rows cannot qualify forces; force-admitted rows still require numerical sensitivity checks and warm repetitions. Do not form wall-time ratios across allocations.

| Job / GPU | Scheme / setting / repetition | Status | Simulated time | Mean unknowns | Whole-run seconds | Seconds per time unit | Cycles |
|---|---|---|---:|---:|---:|---:|---:|
| 7971999 / NVIDIA A100 80GB PCIe | explicit / cg / 3:.01:2 / 0 | ok | 0.2 | 6228 | 62.1897 | 310.948 | 0 |
| 7971999 / NVIDIA A100 80GB PCIe | explicit / cg / 3:.01:3 / 0 | ok | 0.2 | 10104 | 124.967 | 624.835 | 0 |
| 7972431 / NVIDIA A100 80GB PCIe | implicit / cg / 3:.01:4 / 0 | ok | 8 | 34158.6 | 4692.65 | 586.581 | 5 |
| 7972451 / NVIDIA A100 80GB PCIe | explicit / cg / 3:.01:3 / 0 | ok | 0.2 | 10104 | 128.814 | 644.071 | 0 |
| 7972451 / NVIDIA A100 80GB PCIe | explicit / cg / 3:.01:3 / 1 | ok | 0.2 | 10104 | 76.6285 | 383.142 | 0 |
| 7972451 / NVIDIA A100 80GB PCIe | implicit / cg / 3:.01:3 / 0 | ok | 0.2 | 10104 | 78.6582 | 393.291 | 0 |
| 7972451 / NVIDIA A100 80GB PCIe | implicit / cg / 3:.01:3 / 1 | ok | 0.2 | 10104 | 34.5837 | 172.918 | 0 |
| 7972812 / NVIDIA A100 80GB PCIe | implicit / cg / 2:.01:5 / 0 | ok | 8 | 56848.8 | 4425.54 | 553.192 | 5 |
| 7973632 / NVIDIA A100 80GB PCIe | implicit / cg / 3:.01:4 / 0 | ok | 0.3 | 15520 | 231.692 | 772.306 | 0 |
| 7973632 / NVIDIA A100 80GB PCIe | implicit / cg / 3:.01:4 / 0 | ok | 0.3 | 15520 | 135.728 | 452.427 | 0 |
| 7973632 / NVIDIA A100 80GB PCIe | implicit / cg / 3:.01:4 / 0 | ok | 0.3 | 15520 | 87.8535 | 292.845 | 0 |
| 7973632 / NVIDIA A100 80GB PCIe | implicit / cg / 3:.01:4 / 0 | failed | 0.3 | — | — | — | — |
| 7974423 / NVIDIA A100 80GB PCIe | implicit / cg / 3:.01:5 / 0 | ok | 8 | 44442 | 6204.66 | 775.583 | 5 |
| 7974793 / NVIDIA A100 80GB PCIe | implicit / cg / 2:.01:5 / 0 | ok | 8 | 56848.5 | 7578.21 | 947.276 | 5 |
| 7974793 / NVIDIA A100 80GB PCIe | implicit / cg / 2:.01:5 / 0 | ok | 8 | 56848.8 | 5012.59 | 626.573 | 5 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / cg / 2:0.01:5 / 0 | ok | 0.3 | 24519.3 | 176.094 | 586.98 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / cg / 2:0.01:5 / 1 | ok | 0.3 | 24519.3 | 131.206 | 437.352 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / cg / 2:0.01:5 / 2 | ok | 0.3 | 24519.3 | 131.185 | 437.283 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / cg / 2:0.01:5 / 3 | ok | 0.3 | 24519.3 | 130.903 | 436.342 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / direct / 2:0.01:5 / 0 | ok | 0.3 | 24519.3 | 65.7234 | 219.078 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / direct / 2:0.01:5 / 1 | ok | 0.3 | 24519.3 | 50.9412 | 169.804 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / direct / 2:0.01:5 / 2 | ok | 0.3 | 24519.3 | 50.9399 | 169.8 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / direct / 2:0.01:5 / 3 | ok | 0.3 | 24519.3 | 50.9333 | 169.778 | 0 |

## Force and stationarity evidence

Each row comes from the same invocation as its cost above. Force admission is preliminary until the independent step, pressure, space and mask checks are complete. Errors are absolute relative percentages. Native-sample quadratic extrema are used when an assessed history is present, with the released estimator retained beside them. [Analytic estimator fixture](evidence/cycle-sampling-v2.json).

| Job / invocation | Drag error | Lift error | Strouhal error | Pressure error | Period spread | Amplitude spread | Force tier admitted |
|---|---:|---:|---:|---:|---:|---:|---|
| cypilot01 /  p3_tol.01_L2_rep0 | — | — | — | — | — | — | False |
| cypilot01 /  p3_tol.01_L3_rep0 | — | — | — | — | — | — | False |
| cypoly02 /  implicit_p3_tol.01_L4_rep0 | 1.595% | 6.072% | 0.2483% | 0.03265% | 0.01352% | 0.02597% | False |
| cyscheme02 /  explicit_p3_tol.01_L3_rep0 | — | — | — | — | — | — | False |
| cyscheme02 /  explicit_p3_tol.01_L3_rep1 | — | — | — | — | — | — | False |
| cyscheme02 /  implicit_p3_tol.01_L3_rep0 | — | — | — | — | — | — | False |
| cyscheme02 /  implicit_p3_tol.01_L3_rep1 | — | — | — | — | — | — | False |
| cypoly03 /  implicit_p2_tol.01_L5_rep0 | 0.2163% | 0.5942% | 0.1863% | 0.5455% | 0.04053% | 0.03298% | True |
| cysteps04 /  implicit_p3_tol.01_L4_rep0 | — | — | — | — | — | — | False |
| cysteps04 /  implicit_p3_tol.01_L4_rep0 | — | — | — | — | — | — | False |
| cysteps04 /  implicit_p3_tol.01_L4_rep0 | — | — | — | — | — | — | False |
| cysteps04 /  implicit_p3_tol.01_L4_rep0 | — | — | — | — | — | — | False |
| cyfine05 /  implicit_p3_tol.01_L5_rep0 | 0.6513% | 0.02005% | 0.4339% | 0.846% | 0.01218% | 0.01684% | True |
| cyverify07 / quadratic_half implicit_p2_tol.01_L5_rep0 | 0.2164% | 0.5953% | 0.1862% | 0.5442% | 0.04046% | 0.03294% | True |
| cyverify07 / quadratic_tight_pressure implicit_p2_tol.01_L5_rep0 | 0.2163% | 0.5942% | 0.1863% | 0.5455% | 0.04053% | 0.03298% | True |
| cytrain09 / cg trained_tol0.01_rep0 | — | — | — | — | — | — | False |
| cytrain09 / cg trained_tol0.01_rep1 | — | — | — | — | — | — | False |
| cytrain09 / cg trained_tol0.01_rep2 | — | — | — | — | — | — | False |
| cytrain09 / cg trained_tol0.01_rep3 | — | — | — | — | — | — | False |
| cytrain09 / direct trained_tol0.01_rep0 | — | — | — | — | — | — | False |
| cytrain09 / direct trained_tol0.01_rep1 | — | — | — | — | — | — | False |
| cytrain09 / direct trained_tol0.01_rep2 | — | — | — | — | — | — | False |
| cytrain09 / direct trained_tol0.01_rep3 | — | — | — | — | — | — | False |

## Retained numerical sensitivity checks

These tables compare force statistics, not wall times across jobs. Each base and check points to an audited complete invocation. The scaffold checks do not substitute for selected trained/POD checks.

| Check / base | Drag change | Lift change | Strouhal change | Pressure change | Both force tiers pass | Change gate passes |
|---|---:|---:|---:|---:|---|---|
| half_step / implicit_p2_tol.01_L5_rep0 | 0.00011598% | 0.0010593% | 7.4001e-05% | 0.0012717% | True | True |
| poisson / implicit_p2_tol.01_L5_rep0 | 2.558e-11% | 7.674e-10% | 1.3416e-09% | 6.3666e-12% | True | True |


![Phase-aligned polynomial force cycles, provisional](figures/polynomial-forces.png)

The curves align each last complete cycle at its positive lift maximum. Dashed levels show benchmark maxima; the pressure marker applies only at half a period. This is a force-history inspection, not a timing comparison.

## Verification evidence

Local fixtures check the divergence/gradient adjoint identity, uniform and mixed-tree projection, a linear pressure gradient, channel Poiseuille equilibrium, and equality of explicit and assembled implicit weak diffusion. The candidate polynomial complement checks pointwise divergence, normal traces and mixed-tree weak divergence; those constraints are not a trained model. All local timing is excluded from solver comparisons.

| Fixture | Evidence |
|---|---|
| check_projection | [Raw JSON](evidence/check_projection.json) |
| poiseuille | [Raw JSON](evidence/poiseuille.json) |
| viscous | [Raw JSON](evidence/viscous.json) |
| complement | [Raw JSON](evidence/complement.json) |
| implicit_smoke | [Raw JSON](evidence/implicit_smoke.json) |

## Cited context, separate hardware and protocol

The following tables are parsed verbatim from the [released cylinder results](../../release/adaptive-patch-tree/results/RESULTS.md). They are not reruns in this experiment. The tree uses a retained A100 allocation; Basilisk uses one CPU core; finite elements use the earlier CPU reference setup. Force entries are signed percentage differences from the benchmark. The global ROMs were trained on Reynolds 90, 100 and 110 and scored at Reynolds 95, unlike this experiment, which excludes both scored Reynolds numbers from training. Their rollout window and error reference differ. See also the [earlier ROM report](../../../../../../reports/2026-11-06-cylinder-unsteady/2026-11-06-cylinder-unsteady.md).

**Timing correction:** the released FE entry of 381 seconds per unit uses a 1.7-unit denominator, but the archived timing JSON records a 0.1-unit workload. Its warm normalized value is 6472 seconds per unit on 16 CPU threads at re105. The force errors in the released row are from a different Reynolds number. Neither normalization establishes an equal-accuracy, same-invocation comparison with the new solver. The verbatim source table below retains the incorrect entry for audit; do not use it for a speedup. [Derived audit](evidence/baseline-audit.json), [archived raw timings](evidence/cited-r5-timing.json).

The earlier report labels Reynolds 95 as development and Reynolds 105 as held out. Its retained timing workload is re105; the condensed development-accuracy and held-out-timing columns are separate contextual facts. Formally unresolved under the predeclared quadrature check: relative change of a near-zero tested divergence vector failed the operator rule, despite small metric changes. [Protocol audit](evidence/cited-protocol.json).

| Solver | Setting | Finest cell / diameter | Max. drag | Max. lift | Strouhal | Pressure diff. | Unknowns or cells | Solve time | Seconds per simulated time unit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive patch tree, one GPU | degree 3, Mach 0.05, mask inset 2 widths of 0.15 leaf | 1/12 | +1.64% | +4.75% | -0.40% | -0.09% | 44,059 | 544 s | 109 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 2 widths of 0.15 leaf | 1/12 | +1.91% | +4.96% | -0.54% | +0.03% | 45,705 | 372 s | 74 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 2 widths of 0.15 leaf | 1/23 | -0.23% | -0.57% | +0.03% | -0.39% | 61,278 | 778 s | 156 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 2 widths of 0.15 leaf | 1/47 | -0.47% | -1.56% | +0.13% | -0.37% | 93,817 | 2489 s | 498 |
| Adaptive patch tree, one GPU | degree 2, Mach 0.1, mask inset 3 widths of 0.25 leaf | 1/23 | -1.68% | -2.62% | +0.84% | -0.93% | 70,209 | 663 s | 133 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 3 widths of 0.25 leaf | 1/12 | +1.23% | +5.59% | +0.17% | -0.44% | 45,528 | 373 s | 75 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 3 widths of 0.25 leaf | 1/23 | -1.94% | -2.64% | +0.94% | -1.45% | 60,825 | 777 s | 155 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 3 widths of 0.25 leaf | 1/47 | -1.85% | -3.66% | +0.79% | -1.23% | 93,394 | 2324 s | 465 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/12 | -2.16% | -15.39% | +2.16% | -8.00% | 11,624 | 28.3 s | 4 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/12 | -2.20% | -15.32% | +1.98% | -8.00% | 12,680 | 27.9 s | 3 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/23 | +5.35% | +23.83% | -0.77% | -14.03% | 21,674 | 215 s | 27 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/23 | +7.07% | +21.08% | -0.69% | -12.89% | 40,851 | 274 s | 34 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/47 | +1.08% | +5.10% | -0.23% | -0.72% | 31,419 | 1097 s | 137 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/47 | +0.74% | +4.00% | +0.07% | -0.21% | 78,213 | 2336 s | 292 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/93 | +0.92% | +2.65% | -0.41% | -0.67% | 40,372 | 3191 s | 399 |
| Finite elements, body-fitted (earlier study), CPU | curved P4/P3 Taylor-Hood | | +0.01% | +0.04% | +0.00% | +0.01% | | 647 s | 381 |

| Reduced model (earlier study) | Unknowns | Strouhal error | Max. drag error | Max. lift error (absolute) | Largest velocity error | Rollout time |
|---|---:|---:|---:|---:|---:|---:|
| POD-Galerkin, rank 8 | 24 | 0.66% | 1.11% | 0.084 | 4.46% | 0.15 s |
| POD-Galerkin, rank 16 | 48 | 0.06% | 0.02% | 0.007 | 1.19% | 0.28 s |
| POD-Galerkin, rank 24 | 72 | 0.15% | 0.00% | 0.012 | 0.96% | 0.54 s |
| Neural bank from the steady campaign (4 modes) | 12 | 55.60% | 27.81% | 0.893 | 29.2% | 0.08 s |
| Neural bank retrained on shedding data (16 modes) | 48 | 0.20% | 1.02% | 0.001 | 2.12% | 0.28 s |

## Allocation and source record

Charged compute so far: 19.4803 GPU-hours, including a conservative local-fixture charge, against the 50 GPU-hour ceiling. This is an accounting snapshot at 2026-12-08T02:26:35.487916+00:00; pending/running jobs are listed below and their future allocation time is not yet spent.

| Job | State | Allocated seconds so far | Source |
|---|---|---:|---|
| cypilot01 / 7971999 | COMPLETED | 214 | `708098737e433fc1b0635c4c14978e69d1d9284d` |
| cypoly02 / 7972431 | COMPLETED | 4710 | `1edd0baa73726c151e9dc81f5e99c392f20cf876` |
| cyscheme02 / 7972451 | COMPLETED | 340 | `98f9bdbba1f269993d655f5a6ea9a5a797e6ccd7` |
| cypoly03 / 7972812 | COMPLETED | 4469 | `02b187fac71454fc01cae4483c272efee88e7705` |
| cysteps04 / 7973632 | COMPLETED | 484 | `332733f4bb2d788bd8a6ab34ea6ec4699e8ff79b` |
| cyfine05 / 7974423 | COMPLETED | 6222 | `ac27289e654011dcb5466dc126f828043b81e4c5` |
| cydata06 / 7974727 | COMPLETED | 18339 | `76b16ce3bd2f049e01daf35fb55d687b939ca6c1` |
| cyverify07 / 7974793 | COMPLETED | 12611 | `2c372bfe35d3516401d3e549390cffda9a4265b6` |
| cyref9508 / 7978165 | RUNNING | 16618 | `fda25ad225edc9c381a1b34cbd4ccfe3a90d3c64` |
| cytrain09 / 7992841 | COMPLETED | 861 | `5dda65c4375ca0fa1c4d5880b4525e8e42e4e218` |
| cycmp0110 / 7995537 | RUNNING | 2121 | `544fed71708f15b567a46585668fecb9f53b35e5` |
| cycmp0311 / 7995828 | RUNNING | 1940 | `e69307406e12f72ab95c9b130a740d9049f7563b` |

## Open work and verdict

The polynomial half-step/pressure checks and independent training are complete. Full trained/POD/polynomial threshold ladders, selected sensitivities, Reynolds generalization and repeated same-allocation final timings remain open. The learned-leaf and tree-versus-classical questions are unanswered. Startup stability and architectural constraints cannot establish either win.

## Glossary

DG: discontinuous Galerkin coupling through weak volume and face integrals. Projection: pressure correction enforcing discrete divergence constraints. Leaf: one active rectangle in the quadtree. POD: linear modes learned from snapshot covariance. Decoder: nonlinear map trained from independent flow data. Evolved unknowns: independent time-integrated coordinates; pressure and solver work arrays are auxiliary. Cold: first invocation including compilation. Warm: a fresh complete solve after compilation. Whole-run: initialization and startup included. Cycle: one developed vortex-shedding period. Drag/lift: force along/across the channel. Strouhal: dimensionless shedding frequency. Pressure difference: front-minus-back cylinder probe pressure half a period after a lift maximum. Tolerance: refinement or iterative-solver threshold, as labeled. Inset: displacement of the smoothed immersed mask into the solid. Mach: velocity relative to artificial sound speed in the released solver. Relative error: difference divided by the reference magnitude. Absolute lift error: difference without that division. Rollout: time evolution after a global reduced model has been trained. A100: the cluster GPU used for new timings. Admission: the numerical checks required before a result supports a comparison.

Additional terms: bulk coordinates are low polynomial velocity weights. Enrichment adds local structure. Full polynomial complement evolves every admissible high-order polynomial coefficient without training. Representation floor is error outside that entire space. Complement MSE is squared error after normalizing the high-order vector. Additivity defect tests whether the decoder is nonlinear. LU is a direct sparse linear-system factorization; its host storage, setup, solves and transfers are charged. Tangent condition measures sensitivity of the coordinate-rate solve.
