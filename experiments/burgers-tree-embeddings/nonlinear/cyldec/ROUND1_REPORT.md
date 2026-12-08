Historical generated snapshot, superseded by the replacement-leaf experiment in REPORT.md. Its old open-work statements are preserved as history.

# Cylinder trained leaves: round two in progress

The owner superseded the enrichment-only completion plan. Round two replaces polynomial coefficients, targets one-percent force agreement, and follows [R2_PROTOCOL.md](R2_PROTOCOL.md). Its runtime is under verification and independent training; no round-two target flow has been scored. The round-one tables below are retained historical evidence, not the requested replacement-leaf deliverable.

# Incompressible cylinder leaves: experiment in progress

Provisional developed trained/POD/polynomial force comparisons, independent training evidence and retained startup failures. Finer sweeps, selected numerical checks and repeated final timings remain pending.

The polynomial solver uses weak DG momentum equations and a compatible tree pressure projection. The implicit variant treats viscosity and immersed-body damping through the same verified sparse weak operator. A polynomial setting passes the four-force, half-step and pressure-tolerance checks, with order/mask uncertainty still disclosed. The independent shared decoder and equal-size POD are trained and retained; full developed comparisons are running.

The channel is 2.2 by 0.41, with cylinder diameter 0.1 centered at (0.2, 0.2), a 16 by 3 root grid and maximum level 5. Parabolic inflow has maximum 1.5 and mean 1; walls prescribe zero velocity and the outlet uses the compatible zero-pressure convention. Brinkman damping uses $\eta=5e-05$, smoothing width 0.15 of the finest cell and inset 2 widths. Geometry parameters are generated from the runtime-verified case source and saved configuration. [Configuration audit](evidence/case-geometry.json), [equations and boundary treatment](METHOD.md), [prospective protocol](PROTOCOL.md).

## Primary comparison

Provisional Re100 force-screened candidates. These cold rows come from the explicitly named allocations; do not form runtime ratios across their jobs. Independent numerical checks and same-allocation repeated final timings are pending.

| Method | Job | Threshold | Drag / lift / Strouhal / pressure error | Mean evolved unknowns | Cold seconds/unit | Warm seconds/unit |
|---|---|---:|---|---:|---:|---|
| Trained nonlinear | cycmp0110 | 0.01 | 0.31535% / 0.19302% / 0.17629% / 0.87197% | 36561.9 | 118.741 | pending |
| Same-size POD | cycmp0110 | 0.01 | 0.31541% / 0.18955% / 0.17803% / 0.875% | 36545.1 | 116.521 | pending |
| Natural polynomial | cycmp0311 | 0.03 | 0.39323% / 1.3164% / 0.21276% / 0.77935% | 32941.3 | 110.56 | pending |

The full untrained polynomial-complement control and every completed threshold point are below. The released tree, Basilisk, finite-element and earlier global-ROM context retain their own hardware, timing and accuracy protocols in the cited section.

## Force references and held-out numerical uncertainty

Re100 uses the fixed DFG benchmark imported by each recorded invocation. Re95 uses an independently generated polynomial numerical reference, qualified by complete half-step and order trajectories with tight CG. The order comparison also changes step factor and keeps the same finest immersed geometry; its observed difference is a sensitivity envelope. It does not establish a rigorous physical error bound. Every held-out error is conditional on this numerical reference. [Reference JSON](evidence/reference95.json), [audited complete trajectories](evidence/cyref9508-forces.json).

| Quantity | Re100 benchmark | Re95 last-period reference | Re95 half-step change | Re95 order change |
|---|---:|---:|---:|---:|
| CD_max | 3.2274 | 3.2316 | 9.4165e-05% | 0.41568% |
| CL_max | 0.9866 | 0.919443 | 0.001108% | 0.45889% |
| St | 0.30184 | 0.300849 | 6.9896e-05% | 0.21031% |
| dp | 2.4832 | 2.45745 | 0.0011155% | 0.27531% |

Re95 configurations and online source/weight hashes were frozen before any reduced held-out score. The original grid and its Re100-only frontier expansion are both retained. Re95 outcomes cannot choose weights, thresholds, steps or pressure backend. The reference only scores completed outputs; the online mesh uses the evolving solution. [Original freeze](plans/re95-freeze.json), [frontier expansion](plans/re95-frontier-freeze.json), [argument/source validation](evidence/frozen-plan-validation.json).

## Limits of the geometry verification

The force errors measure agreement with the published benchmark at the recorded immersed geometry. Full trajectories check time steps and pressure accuracy; the retained polynomial order comparison is an additional sensitivity observation. The finest surface level and the inset/smoothing prescription have not both been independently refined in this solver. The released solver's mask comparisons belong to a different formulation and cannot fill that gap. Thus the current force/time/pressure admission supports comparisons of these representations within the same implemented equations and geometry, while complete spatial and immersed-boundary convergence remains open. No fully geometry-converged physical-accuracy claim is made.

## Independent training and the actual leaf states

The selected shared decoder has 6 coefficients per axis in its output (degree 5), 3 per axis in its low space (degree 2) and 4 learned coordinates. Each active trained leaf evolves 18 bulk velocity coefficients plus 4 trained coordinates, totaling 22. Same-size POD has the same total. The full untrained polynomial-complement control instead evolves 8 enrichment coordinates, totaling 26. Pressure, reconstructed quadrature fields, fixed constraint matrices and learned weights are auxiliary storage, not hidden evolved coordinates.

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

The saved model also passes an independent CPU replay without fitting. Its encoder/decoder reproduces the cluster validation metrics and verifies the complement coefficient convention. The following is the median per-snapshot share of remaining squared field error outside the entire admissible complement, not a ratio of separately summarized errors. [Replay evidence](evidence/validation-replay.json).

| Tree level | Architecture share, median | Architecture share, fifth percentile | Maximum validation-metric replay difference |
|---:|---:|---:|---:|
| 0 | 98.543% | 93.513% | 1.21153e-14 |
| 1 | 99.693% | 98.204% | 9.79772e-15 |
| 2 | 99.916% | 98.895% | 7.01383e-14 |

## Pressure backend selection on independent startup flow

Exploratory coupling selection on Re80 startup; no developed-force qualification or learned-leaf speedup is inferred.

Use direct pressure only if all donor startup repetitions complete, the field gap is below 1e-7, direct residuals are below 1e-10, and the warm median is at least 1.5 times faster than CG.

| Backend | All warm seconds per simulated unit | Median | Range | Outliers |
|---|---|---:|---|---:|
| cg | 437.352, 437.283, 436.342 | 437.283 | 436.342–437.352 | 0 |
| direct | 169.804, 169.8, 169.778 | 169.8 | 169.778–169.804 | 0 |

Selected `direct`. The CG/direct median ratio is 2.57529, the final relative velocity gap is 3.38505e-11, and the maximum direct pressure residual is 5.74224e-14. These comparisons are within the training allocation. They establish neither a developed-flow timing nor a trained-over-POD/polynomial advantage. Host factorization, solves and transfers remain online costs. A direct solve has no iterative tolerance; full force qualification uses an independent tight-CG cross-check.

## Threshold sweeps and coverage

Every completed primary threshold point is included, including failed force or stationarity gates; optional low-format controls are identified in the committed index. Force errors below use the literal last complete period in the assessment window. Rows that fail stationarity have provisional window estimates. Admission also requires the unchanged stationary-cycle gate shown later. Costs, counts and force errors in each row come from that same full invocation. Timing comparisons are valid only among rows of the same job; selected settings will be remeasured together. Unknowns are physical-time means of active time-updated velocity and enrichment coefficients. Pressure coefficients are auxiliary and listed separately. The enriched polynomial control is the full untrained complement; natural polynomial uses the original polynomial implementation with the same equations, pressure backend and step schedule.

| Reynolds | Primary method | Threshold | Coverage |
|---:|---|---:|---|
| 100 | trained | 0.03 | complete |
| 100 | trained | 0.01 | complete |
| 100 | trained | 0.003 | complete |
| 100 | trained | 0.001 | unrun |
| 100 | pod | 0.03 | complete |
| 100 | pod | 0.01 | complete |
| 100 | pod | 0.003 | complete |
| 100 | pod | 0.001 | unrun |
| 100 | native | 0.03 | complete |
| 100 | native | 0.01 | complete |
| 100 | native | 0.003 | complete |
| 100 | native | 0.001 | unrun |
| 95 | trained | 0.03 | unrun |
| 95 | trained | 0.01 | unrun |
| 95 | trained | 0.003 | unrun |
| 95 | trained | 0.001 | unrun |
| 95 | pod | 0.03 | unrun |
| 95 | pod | 0.01 | unrun |
| 95 | pod | 0.003 | unrun |
| 95 | pod | 0.001 | unrun |
| 95 | native | 0.03 | unrun |
| 95 | native | 0.01 | unrun |
| 95 | native | 0.003 | unrun |
| 95 | native | 0.001 | unrun |

Coverage records whether a full trajectory completed; force admission is shown separately. Unrun points, numerical failures and deliberately interrupted optional controls remain identified. Full details and every additional frontier point follow. [Generated coverage audit](evidence/threshold-coverage.json).

| Job / Reynolds | Method | Status | Threshold | Drag / lift / Strouhal / pressure error | Force gate | Mean evolved unknowns | Mean auxiliary pressure | Mean enriched leaves | Cold seconds/unit, whole / developed | Whole-run seconds |
|---|---|---|---:|---|---|---:|---:|---:|---|---:|
| cycmp0110 / 100 | trained | ok | 0.01 | 0.31535% / 0.19302% / 0.17629% / 0.87197% | True | 36561.9 | 7891.42 | 262.612 | 118.741 / 102.102 | 949.925 |
| cycmp0110 / 100 | pod | ok | 0.01 | 0.31541% / 0.18955% / 0.17803% / 0.875% | True | 36545.1 | 7888.42 | 261.794 | 116.521 / 101.392 | 932.166 |
| cycmp0110 / 100 | bubble | ok | 0.01 | 0.31581% / 0.19916% / 0.17903% / 0.87588% | True | 37564 | 7882.8 | 261.431 | 115.269 / 101.186 | 922.154 |
| cycmp0110 / 100 | poly | ok | 0.01 | 0.33956% / 0.37843% / 0.235% / 0.91537% | True | 48442.7 | 10765 | 0 | 218.873 / 228.633 | 1750.99 |
| cycmp0110 / 100 | natural polynomial | ok | .01 | 0.21653% / 0.64298% / 0.16279% / 0.54838% | True | 56844.1 | 12632 | 0 | 156.505 / 146.73 | 1252.04 |
| cycmp0311 / 100 | trained | ok | 0.03 | 0.68047% / 3.5051% / 0.30023% / 1.5305% | False | 22860 | 4955.62 | 139.919 | 74.0331 / 63.4462 | 592.265 |
| cycmp0311 / 100 | pod | ok | 0.03 | 0.74405% / 3.834% / 0.2477% / 1.4693% | False | 22786.1 | 4938 | 141.287 | 69.2409 / 54.8945 | 553.927 |
| cycmp0311 / 100 | bubble | ok | 0.03 | 0.69839% / 3.4664% / 0.28777% / 1.4681% | False | 23355.4 | 4939.95 | 140.7 | 84.4645 / 55.2104 | 675.716 |
| cycmp0311 / 100 | poly | ok | 0.03 | 0.50215% / 1.6808% / 0.31426% / 1.6185% | False | 29008.1 | 6446.25 | 0 | 102.514 / 91.2069 | 820.111 |
| cycmp0311 / 100 | natural polynomial | ok | .03 | 0.39323% / 1.3164% / 0.21276% / 0.77935% | True | 32941.3 | 7320.3 | 0 | 110.56 / 103.764 | 884.478 |
| cycmp00312 / 100 | trained | ok | 0.003 | 0.13213% / 1.5238% / 0.25949% / 0.53617% | True | 85143.8 | 18730.6 | 214.044 | 396.771 / 406.263 | 3174.17 |
| cycmp00312 / 100 | pod | ok | 0.003 | 0.13074% / 1.5311% / 0.26107% / 0.53505% | True | 85177.1 | 18738.2 | 213.762 | 396.065 / 408.98 | 3168.52 |
| cycmp00312 / 100 | bubble | interrupted | 0.003 | — / — / — / — | False | — | — | 0 | — / — | — |
| cycmpfront17 / 100 | trained | ok | 0.025 | 0.60967% / 1.9034% / 0.36203% / 1.3546% | False | 23986.3 | 5191.35 | 156.319 | 123.454 / 119.544 | 987.633 |
| cycmpfront17 / 100 | trained | ok | 0.02 | 0.50845% / 2.7121% / 0.13828% / 1.0466% | False | 26099.2 | 5643.6 | 175.75 | 114.69 / 102.445 | 917.521 |
| cycmpfront17 / 100 | trained | ok | 0.015 | 0.51528% / 2.5066% / 0.19866% / 1.2416% | False | 29910.4 | 6460.2 | 209.875 | 153.777 / 152.896 | 1230.21 |
| cycmpfront17 / 100 | pod | ok | 0.025 | 0.59461% / 1.8272% / 0.35651% / 1.345% | False | 23930.8 | 5178.37 | 157.031 | 123.066 / 120.76 | 984.529 |
| cycmpfront17 / 100 | pod | ok | 0.02 | 0.52741% / 2.9713% / 0.15913% / 1.055% | False | 26118.8 | 5648.17 | 175.512 | 114.382 / 101.988 | 915.052 |
| cycmpfront17 / 100 | pod | ok | 0.015 | 0.52088% / 2.5559% / 0.188% / 1.073% | False | 29899.9 | 6458.77 | 208.862 | 151.011 / 148.136 | 1208.09 |
| cycmpfront17 / 100 | bubble | ok | 0.025 | 0.54445% / 1.4162% / 0.37283% / 1.2254% | True | 24574.6 | 5184.07 | 155.787 | 118.046 / 107.063 | 944.372 |
| cycmpfront17 / 100 | bubble | ok | 0.02 | 0.51077% / 2.7532% / 0.14397% / 1.0454% | False | 26752.8 | 5634.37 | 174.769 | 100.461 / 88.6198 | 803.688 |
| cycmpfront17 / 100 | bubble | ok | 0.015 | 0.51438% / 2.5132% / 0.19195% / 1.2403% | False | 30689.3 | 6448.8 | 208.719 | 134.002 / 136.71 | 1072.02 |
| cycmpfront17 / 100 | natural polynomial | ok | .05 | 0.47233% / 1.4029% / 0.28003% / 1.4277% | True | 26291.6 | 5842.57 | 0 | 91.2429 / 82.262 | 729.943 |
| cycmpfront17 / 100 | natural polynomial | ok | .04 | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 28331.1 | 6295.8 | 0 | 107.643 / 102.23 | 861.142 |
| cycmpfront17 / 100 | natural polynomial | ok | .03 | 0.39323% / 1.3164% / 0.21276% / 0.77935% | True | 32941.3 | 7320.3 | 0 | 126.5 / 119.058 | 1012 |
| cycmpn00319 / 100 | natural polynomial | ok | .003 | 0.12434% / 1.6112% / 0.27666% / 0.51422% | True | 110691 | 24597.9 | 0 | 477.528 / 487.952 | 3820.23 |

The full planned ladder is recorded in [the committed index](plans/compare100.json). A coarse row that misses lift cannot support a speed claim, even if its drag is accurate. Thresholds can differ for the final matched-accuracy comparison, according to the prospective coarsest-qualified rule.

## Recorded online work and count audit

This diagnostic uses every cold invocation of the original target-force panel, rather than retiming individual kernels. Advance includes velocity/pressure solves, complete weak coupling and coordinate rates. Adaptation includes prediction, fitting, selection, transfer and new geometry/factors. Other work includes diagnostics, decoding for step selection and output retention. These categories do not isolate neural inference. [Clock decomposition](evidence/target-profiles.json).

| Invocation | Advance fraction | Adaptation fraction | Other fraction | Initialization/configuration fraction | Active enriched-leaf fraction | Trained/POD coordinate fraction of evolved state |
|---|---:|---:|---:|---:|---:|---:|
| trained_tol0.01_rep0 | 67.545% | 26.416% | 5.3607% | 0.67837% | 13.311% | 2.8731% |
| pod_tol0.01_rep0 | 67.257% | 27.209% | 5.0244% | 0.50922% | 13.275% | 2.8654% |
| bubble_tol0.01_rep0 | 67.196% | 27.114% | 5.1663% | 0.5241% | 13.266% | 0% |
| poly_tol0.01_rep0 | 78.512% | 17.899% | 3.3173% | 0.27234% | 0% | 0% |
| implicit_p2_tol.01_L5_rep0 | 72.284% | 23.873% | 3.6508% | 0.19154% | 0% | 0% |

Independent integration of retained leaf/type-change events agrees with the solver's whole-run evolved-count accumulator to a maximum relative difference of 1.05472e-13. This counts every active time-updated bulk and enrichment coefficient. The incompressibility constraints are not subtracted from the bulk count. Inactive latent buffers, reconstructed fields and pressure are auxiliary. [Count audit](evidence/target-counts.json).

| Invocation | Whole-run mean evolved count | Developed-window mean evolved count | Whole / developed auxiliary pressure count |
|---|---:|---:|---|
| trained_tol0.01_rep0 | 36561.9 | 38208.6 | 7891.42 / 8228.1 |
| pod_tol0.01_rep0 | 36545.1 | 38168.3 | 7888.42 / 8219.4 |
| bubble_tol0.01_rep0 | 37564 | 39326.3 | 7882.8 / 8215.5 |
| poly_tol0.01_rep0 | 48442.7 | 51008.4 | 10765 / 11335.2 |
| implicit_p2_tol.01_L5_rep0 | 56844.1 | 60779.7 | 12632 / 13506.6 |

![Actual trained wake leaves and reconstructed velocity/vorticity](figures/trained-target-leaves.png)

This retained, force-screened trained trajectory has 295 active learned leaves in its final snapshot, all inside the declared wake/shear-layer region. Green outlines mark active trained leaves; walls and the immersed surface remain polynomial. Snapshot counts illustrate placement; the tables use physical-time means. The full state, nonzero coordinate norm, model hash and image provenance are in [the figure audit](evidence/trained-target-leaves.json).

## Every retained solver invocation

All times below remain provisional for the final comparison. Startup rows cannot qualify forces; force-admitted rows still require numerical sensitivity checks and warm repetitions. Do not form wall-time ratios across allocations.

| Job / GPU | Scheme / setting / repetition | Status | Simulated time | Mean unknowns | Whole-run seconds | Seconds per time unit | Cycles |
|---|---|---|---:|---:|---:|---:|---:|
| 7971999 / NVIDIA A100 80GB PCIe | explicit / cg / Re 100 / 3:.01:2 / dt 0.8 / repetition 0 | ok | 0.2 | 6228 | 62.1897 | 310.948 | 0 |
| 7971999 / NVIDIA A100 80GB PCIe | explicit / cg / Re 100 / 3:.01:3 / dt 0.8 / repetition 0 | ok | 0.2 | 10104 | 124.967 | 624.835 | 0 |
| 7972431 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 3:.01:4 / dt 0.8 / repetition 0 | ok | 8 | 34158.6 | 4692.65 | 586.581 | 5 |
| 7972451 / NVIDIA A100 80GB PCIe | explicit / cg / Re 100 / 3:.01:3 / dt 0.8 / repetition 0 | ok | 0.2 | 10104 | 128.814 | 644.071 | 0 |
| 7972451 / NVIDIA A100 80GB PCIe | explicit / cg / Re 100 / 3:.01:3 / dt 0.8 / repetition 1 | ok | 0.2 | 10104 | 76.6285 | 383.142 | 0 |
| 7972451 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 3:.01:3 / dt 0.8 / repetition 0 | ok | 0.2 | 10104 | 78.6582 | 393.291 | 0 |
| 7972451 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 3:.01:3 / dt 0.8 / repetition 1 | ok | 0.2 | 10104 | 34.5837 | 172.918 | 0 |
| 7972812 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 2:.01:5 / dt 0.8 / repetition 0 | ok | 8 | 56848.8 | 4425.54 | 553.192 | 5 |
| 7973632 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 3:.01:4 / dt 0.4 / repetition 0 | ok | 0.3 | 15520 | 231.692 | 772.306 | 0 |
| 7973632 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 3:.01:4 / dt 0.8 / repetition 0 | ok | 0.3 | 15520 | 135.728 | 452.427 | 0 |
| 7973632 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 3:.01:4 / dt 1.6 / repetition 0 | ok | 0.3 | 15520 | 87.8535 | 292.845 | 0 |
| 7973632 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 3:.01:4 / dt 3.2 / repetition 0 | failed | — | — | — | — | — |
| 7974423 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 3:.01:5 / dt 1.6 / repetition 0 | ok | 8 | 44442 | 6204.66 | 775.583 | 5 |
| 7974793 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 2:.01:5 / dt 0.4 / repetition 0 | ok | 8 | 56848.5 | 7578.21 | 947.276 | 5 |
| 7974793 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 2:.01:5 / dt 0.8 / repetition 0 | ok | 8 | 56848.8 | 5012.59 | 626.573 | 5 |
| 7978165 / NVIDIA A100 80GB PCIe | implicit / cg / Re 95 / 2:.01:5 / dt 0.8 / repetition 0 | ok | 8 | 55934.9 | 5273.57 | 659.197 | 5 |
| 7978165 / NVIDIA A100 80GB PCIe | implicit / cg / Re 95 / 2:.01:5 / dt 0.4 / repetition 0 | ok | 8 | 55945 | 9185.2 | 1148.15 | 5 |
| 7978165 / NVIDIA A100 80GB PCIe | implicit / cg / Re 95 / 3:.01:5 / dt 1.6 / repetition 0 | ok | 8 | 43216.8 | 7361.4 | 920.175 | 5 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / cg / Re 80 / 2:0.01:5 / dt 0.8 / repetition 0 | ok | 0.3 | 24519.3 | 176.094 | 586.98 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / cg / Re 80 / 2:0.01:5 / dt 0.8 / repetition 1 | ok | 0.3 | 24519.3 | 131.206 | 437.352 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / cg / Re 80 / 2:0.01:5 / dt 0.8 / repetition 2 | ok | 0.3 | 24519.3 | 131.185 | 437.283 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / cg / Re 80 / 2:0.01:5 / dt 0.8 / repetition 3 | ok | 0.3 | 24519.3 | 130.903 | 436.342 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / direct / Re 80 / 2:0.01:5 / dt 0.8 / repetition 0 | ok | 0.3 | 24519.3 | 65.7234 | 219.078 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / direct / Re 80 / 2:0.01:5 / dt 0.8 / repetition 1 | ok | 0.3 | 24519.3 | 50.9412 | 169.804 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / direct / Re 80 / 2:0.01:5 / dt 0.8 / repetition 2 | ok | 0.3 | 24519.3 | 50.9399 | 169.8 | 0 |
| 7992841 / NVIDIA A100 80GB PCIe | trained / direct / Re 80 / 2:0.01:5 / dt 0.8 / repetition 3 | ok | 0.3 | 24519.3 | 50.9333 | 169.778 | 0 |
| 7995537 / NVIDIA A100 80GB PCIe | trained / direct / Re 100 / 2:0.01:5 / dt 1.6 / repetition 0 | ok | 8 | 36561.9 | 949.925 | 118.741 | 5 |
| 7995537 / NVIDIA A100 80GB PCIe | pod / direct / Re 100 / 2:0.01:5 / dt 1.6 / repetition 0 | ok | 8 | 36545.1 | 932.166 | 116.521 | 5 |
| 7995537 / NVIDIA A100 80GB PCIe | bubble / direct / Re 100 / 2:0.01:5 / dt 1.6 / repetition 0 | ok | 8 | 37564 | 922.154 | 115.269 | 5 |
| 7995537 / NVIDIA A100 80GB PCIe | poly / direct / Re 100 / 2:0.01:5 / dt 1.6 / repetition 0 | ok | 8 | 48442.7 | 1750.99 | 218.873 | 5 |
| 7995537 / NVIDIA A100 80GB PCIe | implicit / direct / Re 100 / 2:.01:5 / dt 1.6 / repetition 0 | ok | 8 | 56844.1 | 1252.04 | 156.505 | 5 |
| 7995828 / NVIDIA A100 80GB PCIe | trained / direct / Re 100 / 2:0.03:5 / dt 1.6 / repetition 0 | ok | 8 | 22860 | 592.265 | 74.0331 | 5 |
| 7995828 / NVIDIA A100 80GB PCIe | pod / direct / Re 100 / 2:0.03:5 / dt 1.6 / repetition 0 | ok | 8 | 22786.1 | 553.927 | 69.2409 | 5 |
| 7995828 / NVIDIA A100 80GB PCIe | bubble / direct / Re 100 / 2:0.03:5 / dt 1.6 / repetition 0 | ok | 8 | 23355.4 | 675.716 | 84.4645 | 5 |
| 7995828 / NVIDIA A100 80GB PCIe | poly / direct / Re 100 / 2:0.03:5 / dt 1.6 / repetition 0 | ok | 8 | 29008.1 | 820.111 | 102.514 | 5 |
| 7995828 / NVIDIA A100 80GB PCIe | implicit / direct / Re 100 / 2:.03:5 / dt 1.6 / repetition 0 | ok | 8 | 32941.3 | 884.478 | 110.56 | 5 |
| 8004581 / NVIDIA A100 80GB PCIe | trained / direct / Re 100 / 2:0.003:5 / dt 1.6 / repetition 0 | ok | 8 | 85143.8 | 3174.17 | 396.771 | 5 |
| 8004581 / NVIDIA A100 80GB PCIe | pod / direct / Re 100 / 2:0.003:5 / dt 1.6 / repetition 0 | ok | 8 | 85177.1 | 3168.52 | 396.065 | 5 |
| 8004581 / NVIDIA A100 80GB PCIe | bubble / direct / Re 100 / 2:0.003:5 / dt 1.6 / repetition 0 | interrupted | — | — | — | — | — |
| 8009794 / NVIDIA A100 80GB PCIe | trained / direct / Re 100 / 2:0.01:5 / dt 0.8 / repetition 0 | ok | 8 | 36557.2 | 1487.11 | 185.889 | 5 |
| 8009794 / NVIDIA A100 80GB PCIe | pod / direct / Re 100 / 2:0.01:5 / dt 0.8 / repetition 0 | ok | 8 | 36546.8 | 1477.8 | 184.726 | 5 |
| 8009794 / NVIDIA A100 80GB PCIe | implicit / direct / Re 100 / 2:0.03:5 / dt 0.8 / repetition 0 | ok | 8 | 32937.6 | 1377.47 | 172.184 | 5 |
| 8009794 / NVIDIA A100 80GB PCIe | trained / cg / Re 100 / 2:0.01:5 / dt 1.6 / repetition 0 | ok | 8 | 36561.9 | 3383.67 | 422.959 | 5 |
| 8009794 / NVIDIA A100 80GB PCIe | pod / cg / Re 100 / 2:0.01:5 / dt 1.6 / repetition 0 | ok | 8 | 36545.1 | 3323.58 | 415.447 | 5 |
| 8009794 / NVIDIA A100 80GB PCIe | implicit / cg / Re 100 / 2:0.03:5 / dt 1.6 / repetition 0 | ok | 8 | 32941.3 | 2369.05 | 296.131 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | trained / direct / Re 100 / 2:0.025:5 / dt 1.6 / repetition 0 | ok | 8 | 23986.3 | 987.633 | 123.454 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | trained / direct / Re 100 / 2:0.02:5 / dt 1.6 / repetition 0 | ok | 8 | 26099.2 | 917.521 | 114.69 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | trained / direct / Re 100 / 2:0.015:5 / dt 1.6 / repetition 0 | ok | 8 | 29910.4 | 1230.21 | 153.777 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | pod / direct / Re 100 / 2:0.025:5 / dt 1.6 / repetition 0 | ok | 8 | 23930.8 | 984.529 | 123.066 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | pod / direct / Re 100 / 2:0.02:5 / dt 1.6 / repetition 0 | ok | 8 | 26118.8 | 915.052 | 114.382 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | pod / direct / Re 100 / 2:0.015:5 / dt 1.6 / repetition 0 | ok | 8 | 29899.9 | 1208.09 | 151.011 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | bubble / direct / Re 100 / 2:0.025:5 / dt 1.6 / repetition 0 | ok | 8 | 24574.6 | 944.372 | 118.046 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | bubble / direct / Re 100 / 2:0.02:5 / dt 1.6 / repetition 0 | ok | 8 | 26752.8 | 803.688 | 100.461 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | bubble / direct / Re 100 / 2:0.015:5 / dt 1.6 / repetition 0 | ok | 8 | 30689.3 | 1072.02 | 134.002 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | implicit / direct / Re 100 / 2:.05:5 / dt 1.6 / repetition 0 | ok | 8 | 26291.6 | 729.943 | 91.2429 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | implicit / direct / Re 100 / 2:.04:5 / dt 1.6 / repetition 0 | ok | 8 | 28331.1 | 861.142 | 107.643 | 5 |
| 8011692 / NVIDIA A100 80GB PCIe | implicit / direct / Re 100 / 2:.03:5 / dt 1.6 / repetition 0 | ok | 8 | 32941.3 | 1012 | 126.5 | 5 |
| 8012330 / NVIDIA A100 80GB PCIe | implicit / direct / Re 100 / 2:.003:5 / dt 1.6 / repetition 0 | ok | 8 | 110691 | 3820.23 | 477.528 | 5 |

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
| cysteps04 /  implicit_p3_tol.01_L4_rep0 | — | — | — | — | — | — | not scored |
| cyfine05 /  implicit_p3_tol.01_L5_rep0 | 0.6513% | 0.02005% | 0.4339% | 0.846% | 0.01218% | 0.01684% | True |
| cyverify07 / quadratic_half implicit_p2_tol.01_L5_rep0 | 0.2164% | 0.5953% | 0.1862% | 0.5442% | 0.04046% | 0.03294% | True |
| cyverify07 / quadratic_tight_pressure implicit_p2_tol.01_L5_rep0 | 0.2163% | 0.5942% | 0.1863% | 0.5455% | 0.04053% | 0.03298% | True |
| cyref9508 / reference95 implicit_p2_tol.01_L5_rep0 | — | — | — | — | 0.03417% | 0.06613% | not scored |
| cyref9508 / reference95_half implicit_p2_tol.01_L5_rep0 | — | — | — | — | 0.03424% | 0.06618% | not scored |
| cyref9508 / reference95_order implicit_p3_tol.01_L5_rep0 | — | — | — | — | 0.008529% | 0.01738% | not scored |
| cytrain09 / cg trained_tol0.01_rep0 | — | — | — | — | — | — | not scored |
| cytrain09 / cg trained_tol0.01_rep1 | — | — | — | — | — | — | not scored |
| cytrain09 / cg trained_tol0.01_rep2 | — | — | — | — | — | — | not scored |
| cytrain09 / cg trained_tol0.01_rep3 | — | — | — | — | — | — | not scored |
| cytrain09 / direct trained_tol0.01_rep0 | — | — | — | — | — | — | not scored |
| cytrain09 / direct trained_tol0.01_rep1 | — | — | — | — | — | — | not scored |
| cytrain09 / direct trained_tol0.01_rep2 | — | — | — | — | — | — | not scored |
| cytrain09 / direct trained_tol0.01_rep3 | — | — | — | — | — | — | not scored |
| cycmp0110 / threshold_01 trained_tol0.01_rep0 | 0.3153% | 0.1825% | 0.1569% | 0.8701% | 0.04322% | 0.2965% | True |
| cycmp0110 / threshold_01 pod_tol0.01_rep0 | 0.3154% | 0.168% | 0.158% | 0.8731% | 0.04391% | 0.2892% | True |
| cycmp0110 / threshold_01 bubble_tol0.01_rep0 | 0.3158% | 0.1825% | 0.1599% | 0.874% | 0.04388% | 0.2887% | True |
| cycmp0110 / threshold_01 poly_tol0.01_rep0 | 0.3396% | 0.4059% | 0.1734% | 0.9095% | 0.1146% | 0.2934% | True |
| cycmp0110 / native_polynomial implicit_p2_tol.01_L5_rep0 | 0.2165% | 0.5863% | 0.1864% | 0.5505% | 0.04379% | 0.03216% | True |
| cycmp0311 / threshold_03 trained_tol0.03_rep0 | 0.6805% | 3.594% | 0.2917% | 1.531% | 0.07675% | 0.2956% | False |
| cycmp0311 / threshold_03 pod_tol0.03_rep0 | 0.744% | 3.973% | 0.2526% | 1.469% | 0.09753% | 0.2091% | False |
| cycmp0311 / threshold_03 bubble_tol0.03_rep0 | 0.6984% | 3.546% | 0.2868% | 1.468% | 0.03556% | 0.1572% | False |
| cycmp0311 / threshold_03 poly_tol0.03_rep0 | 0.5021% | 2.477% | 0.3137% | 1.618% | 0.438% | 1.062% | False |
| cycmp0311 / native_polynomial implicit_p2_tol.03_L5_rep0 | 0.3932% | 1.518% | 0.1736% | 0.7761% | 0.1694% | 0.3129% | True |
| cycmp00312 / threshold_003 trained_tol0.003_rep0 | 0.1321% | 1.513% | 0.264% | 0.5366% | 0.0129% | 0.01728% | True |
| cycmp00312 / threshold_003 pod_tol0.003_rep0 | 0.1307% | 1.515% | 0.2651% | 0.5354% | 0.01201% | 0.01882% | True |
| cycmp00312 / threshold_003 bubble_tol0.003_rep0 | — | — | — | — | — | — | not scored |
| cycheck10014 / trained_half_step trained_tol0.01_rep0 | 0.3154% | 0.1753% | 0.1565% | 0.8643% | 0.04274% | 0.2987% | True |
| cycheck10014 / pod_half_step pod_tol0.01_rep0 | 0.3155% | 0.1628% | 0.1576% | 0.8673% | 0.04358% | 0.2921% | True |
| cycheck10014 / native_half_step implicit_p2_tol0.03_L5_rep0 | 0.3933% | 1.511% | 0.1732% | 0.7714% | 0.1693% | 0.3129% | True |
| cycheck10014 / trained_tight_cg trained_tol0.01_rep0 | 0.3153% | 0.1825% | 0.1569% | 0.8701% | 0.04322% | 0.2965% | True |
| cycheck10014 / pod_tight_cg pod_tol0.01_rep0 | 0.3154% | 0.168% | 0.158% | 0.8731% | 0.04391% | 0.2892% | True |
| cycheck10014 / native_tight_cg implicit_p2_tol0.03_L5_rep0 | 0.3932% | 1.518% | 0.1736% | 0.7761% | 0.1694% | 0.3129% | True |
| cycmpfront17 / frontier trained_tol0.025_rep0 | 0.6097% | 2.101% | 0.3305% | 1.358% | 0.09372% | 0.2807% | False |
| cycmpfront17 / frontier trained_tol0.02_rep0 | 0.5084% | 2.781% | 0.1589% | 1.048% | 0.04421% | 0.6011% | False |
| cycmpfront17 / frontier trained_tol0.015_rep0 | 0.5153% | 3.417% | 0.3902% | 1.257% | 0.2739% | 0.7401% | False |
| cycmpfront17 / frontier pod_tol0.025_rep0 | 0.5946% | 2.03% | 0.3287% | 1.348% | 0.08742% | 0.2849% | False |
| cycmpfront17 / frontier pod_tol0.02_rep0 | 0.5274% | 2.924% | 0.1681% | 1.056% | 0.08612% | 0.5977% | False |
| cycmpfront17 / frontier pod_tol0.015_rep0 | 0.5209% | 3.482% | 0.3957% | 1.09% | 0.2921% | 0.7406% | False |
| cycmpfront17 / frontier bubble_tol0.025_rep0 | 0.5445% | 1.621% | 0.3525% | 1.227% | 0.09085% | 0.3476% | True |
| cycmpfront17 / frontier bubble_tol0.02_rep0 | 0.5108% | 2.706% | 0.1514% | 1.046% | 0.04912% | 0.5897% | False |
| cycmpfront17 / frontier bubble_tol0.015_rep0 | 0.5144% | 3.398% | 0.3933% | 1.256% | 0.2865% | 0.7055% | False |
| cycmpfront17 / native_polynomial implicit_p2_tol.05_L5_rep0 | 0.4723% | 1.481% | 0.2595% | 1.426% | 0.3525% | 0.4855% | True |
| cycmpfront17 / native_polynomial implicit_p2_tol.04_L5_rep0 | 0.3447% | 0.5589% | 0.1727% | 0.9949% | 0.1588% | 0.2401% | True |
| cycmpfront17 / native_polynomial implicit_p2_tol.03_L5_rep0 | 0.3932% | 1.518% | 0.1736% | 0.7761% | 0.1694% | 0.3129% | True |
| cycmpn00319 / native_polynomial implicit_p2_tol.003_L5_rep0 | 0.1243% | 1.614% | 0.2766% | 0.5142% | 0.004877% | 0.03581% | True |

## Retained numerical sensitivity checks

These tables compare force statistics, not wall times across jobs. Each base and check points to an audited complete invocation. Selected settings require both stationary and literal-period statistic changes to pass. Original scaffold certificates retain their original stationary definition and do not substitute for selected trained/POD checks.

| Check / base / estimator | Drag change | Lift change | Strouhal change | Pressure change | Both force tiers pass | Joint change gate passes |
|---|---:|---:|---:|---:|---|---|
| half_step / threshold_01 / stationary | 6.6996e-05% | 0.0071868% | 0.00040457% | 0.0057238% | True | True |
| half_step / threshold_01 / literal period | 6.6996e-05% | 0.0070327% | 0.00076608% | 0.0057582% | True | True |
| backend / threshold_01 / stationary | 1.8218e-11% | 1.0886e-10% | 1.0609e-09% | 9.3639e-11% | True | True |
| backend / threshold_01 / literal period | 1.8218e-11% | 1.01e-10% | 3.7637e-10% | 2.8292e-11% | True | True |
| half_step / threshold_01 / stationary | 5.9093e-05% | 0.0051709% | 0.00046077% | 0.0057616% | True | True |
| half_step / threshold_01 / literal period | 5.9093e-05% | 0.0067942% | 0.00058427% | 0.0057723% | True | True |
| backend / threshold_01 / stationary | 6.3736e-11% | 3.9947e-10% | 1.4845e-10% | 8.9633e-11% | True | True |
| backend / threshold_01 / literal period | 6.3736e-11% | 1.715e-09% | 1.068e-10% | 8.5842e-11% | True | True |
| half_step / native_polynomial / stationary | 5.43e-05% | 0.0074669% | 0.00038944% | 0.0046505% | True | True |
| half_step / native_polynomial / literal period | 5.43e-05% | 0.0074219% | 0.00042773% | 0.0046522% | True | True |
| backend / native_polynomial / stationary | 2.5016e-11% | 4.6317e-11% | 1.9767e-10% | 3.7305e-11% | True | True |
| backend / native_polynomial / literal period | 2.5016e-11% | 7.1423e-11% | 4.4504e-10% | 1.7222e-11% | True | True |
| half_step / implicit_p2_tol.01_L5_rep0 / stationary | 0.00011598% | 0.0010593% | 7.4001e-05% | 0.0012717% | True | True |
| poisson / implicit_p2_tol.01_L5_rep0 / stationary | 2.558e-11% | 7.674e-10% | 1.3416e-09% | 6.3666e-12% | True | True |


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

The following context tables are parsed from the [released cylinder results](../../release/adaptive-patch-tree/results/RESULTS.md). They are not reruns in this experiment. The tree uses a retained A100 allocation; Basilisk uses one CPU core; finite elements use the earlier CPU reference setup. Force entries are signed percentage differences from the benchmark. The global ROMs were trained on Reynolds 90, 100 and 110 and scored at Reynolds 95, unlike this experiment, which excludes both scored Reynolds numbers from training. Their rollout window and error reference differ. See also the [earlier ROM report](../../../../../../reports/2026-11-06-cylinder-unsteady/2026-11-06-cylinder-unsteady.md).

**Timing correction:** the released FE entry of 381 seconds per unit uses a 1.7-unit denominator, but the archived timing JSON records a 0.1-unit workload. Its warm normalized value is 6472 seconds per unit on 16 CPU threads at re105. The force errors in the released row are from a different Reynolds number. Neither normalization establishes an equal-accuracy, same-invocation comparison with the new solver. The raw source-table JSON retains the incorrect entry for audit; the rendered FE accuracy row withholds that mixed-protocol time. Do not use the original normalization for a speedup. [Derived audit](evidence/baseline-audit.json), [archived raw timings](evidence/cited-r5-timing.json).

The earlier report labels Reynolds 95 as development and Reynolds 105 as held out. Its retained timing workload is re105; the condensed development-accuracy and held-out-timing columns are separate contextual facts. Formally unresolved under the predeclared quadrature check: relative change of a near-zero tested divergence vector failed the operator rule, despite small metric changes. [Protocol audit](evidence/cited-protocol.json).


### Retained A100 tree citations; different allocations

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

### Basilisk citations; one CPU core

| Solver | Setting | Finest cell / diameter | Max. drag | Max. lift | Strouhal | Pressure diff. | Unknowns or cells | Solve time | Seconds per simulated time unit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/12 | -2.16% | -15.39% | +2.16% | -8.00% | 11,624 | 28.3 s | 4 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/12 | -2.20% | -15.32% | +1.98% | -8.00% | 12,680 | 27.9 s | 3 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/23 | +5.35% | +23.83% | -0.77% | -14.03% | 21,674 | 215 s | 27 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/23 | +7.07% | +21.08% | -0.69% | -12.89% | 40,851 | 274 s | 34 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/47 | +1.08% | +5.10% | -0.23% | -0.72% | 31,419 | 1097 s | 137 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/47 | +0.74% | +4.00% | +0.07% | -0.21% | 78,213 | 2336 s | 292 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/93 | +0.92% | +2.65% | -0.41% | -0.67% | 40,372 | 3191 s | 399 |

### Finite-element accuracy citation; Re100 CPU run

| Solver | Setting | Finest cell / diameter | Max. drag | Max. lift | Strouhal | Pressure diff. | Unknowns or cells | Solve time | Seconds per simulated time unit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Finite elements, body-fitted (earlier study), CPU | curved P4/P3 Taylor-Hood |  | +0.01% | +0.04% | +0.00% | +0.01% |  | not paired | not paired |

### Earlier global reduced models; development Re95 accuracy and separate rollout protocol

| Reduced model (earlier study) | Unknowns | Strouhal error | Max. drag error | Max. lift error (absolute) | Largest velocity error | Rollout time |
|---|---:|---:|---:|---:|---:|---:|
| POD-Galerkin, rank 8 | 24 | 0.66% | 1.11% | 0.084 | 4.46% | 0.15 s |
| POD-Galerkin, rank 16 | 48 | 0.06% | 0.02% | 0.007 | 1.19% | 0.28 s |
| POD-Galerkin, rank 24 | 72 | 0.15% | 0.00% | 0.012 | 0.96% | 0.54 s |
| Neural bank from the steady campaign (4 modes) | 12 | 55.60% | 27.81% | 0.893 | 29.2% | 0.08 s |
| Neural bank retrained on shedding data (16 modes) | 48 | 0.20% | 1.02% | 0.001 | 2.12% | 0.28 s |

The older global-model lift column is an absolute coefficient error, and its pressure-probe error is not reported. Its unknown counts include algebraic pressure coordinates. These entries cannot qualify the complete force tier or be treated as the same evolved-state count as the local velocity solver.

### Archived CPU timing workload; Re105, separate from those accuracy rows

These normalized times come from the retained 0.1-unit timing workload on 16 CPU threads. Reconstruction is a separately timed field-query cost. They exclude global-model training and do not constitute whole-startup cylinder comparisons with the new solver.

| Archived method | Cold seconds/unit | Warm seconds/unit | Reconstruction seconds/unit |
|---|---:|---:|---:|
| FE production reference | 6492.81 | 6472 | — |
| pod_r8 | 85.1467 | 1.45905 | 34.5116 |
| pod_r16 | 201.261 | 2.77321 | 42.5536 |
| pod_r24 | 356.377 | 5.38854 | 51.8461 |
| frozen_bank_r4 | 40.5102 | 0.793626 | 32.1196 |
| bank_r16 | 184.768 | 2.81675 | 42.5283 |

## Allocation and source record

Charged compute so far: 32.4219 GPU-hours, including a conservative local-fixture charge, against the 70 GPU-hour ceiling. This is an accounting snapshot at 2026-12-08T08:03:09.619476+00:00; pending/running jobs are listed below and their future allocation time is not yet spent.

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
| cyref9508 / 7978165 | COMPLETED | 21848 | `fda25ad225edc9c381a1b34cbd4ccfe3a90d3c64` |
| cytrain09 / 7992841 | COMPLETED | 861 | `5dda65c4375ca0fa1c4d5880b4525e8e42e4e218` |
| cycmp0110 / 7995537 | COMPLETED | 5848 | `544fed71708f15b567a46585668fecb9f53b35e5` |
| cycmp0311 / 7995828 | COMPLETED | 3556 | `e69307406e12f72ab95c9b130a740d9049f7563b` |
| cycmp00312 / 8004581 | CANCELLED by 34493 | 6458 | `82438b40450b70a159f4e855efc60450aff51541` |
| cycheck10014 / 8009794 | COMPLETED | 13461 | `ecb50b84f8ec8b426b34cd568feb7ef11094b602` |
| cycmpfront17 / 8011692 | COMPLETED | 11741 | `b21fb31203b8c4a53a72d3a511d54042567b5a63` |
| cycmpn00319 / 8012330 | COMPLETED | 3839 | `9d794799b968e796d548874bf6ce03796e55855e` |
| cyr2train20 / 8015143 | CANCELLED by 34493 | 0 | `69b5654fd829b7b318cdf132ebd7b4ffc8adc92d` |
| cyr2train21 / 8015531 | COMPLETED | 17 | `d77b1a0b6a322cd952fda60cb4990d6041c034a1` |
| cyr2train22 / 8017137 | COMPLETED | 261 | `9be715d9083a37fa8a42a18c277b09e50556c27c` |

## Open work and verdict

The polynomial half-step/pressure checks and independent training are complete. Full trained/POD/polynomial threshold ladders, selected sensitivities, Reynolds generalization and repeated same-allocation final timings remain open. The learned-leaf and tree-versus-classical questions are unanswered. Startup stability and architectural constraints cannot establish either win.

The final repeated comparison and selected numerical checks are pending. No learned-leaf win is established.

## Glossary

DG: discontinuous Galerkin coupling through weak volume and face integrals. Projection: pressure correction enforcing discrete divergence constraints. Leaf: one active rectangle in the quadtree. POD: linear modes learned from snapshot covariance. Decoder: nonlinear map trained from independent flow data. Evolved unknowns: active time-updated bulk and enrichment coefficients. All bulk coefficients are counted without discounting incompressibility constraints; pressure, padding, reconstructed fields and solver/history work arrays are auxiliary. Cold: first invocation including compilation. Warm: a fresh complete solve after compilation. Whole-run: initialization and startup included. Cycle: one developed vortex-shedding period. Drag/lift: force along/across the channel. Strouhal: dimensionless shedding frequency. Pressure difference: front-minus-back cylinder probe pressure half a period after a lift maximum. Tolerance: refinement or iterative-solver threshold, as labeled. Inset: displacement of the smoothed immersed mask into the solid. Mach: velocity relative to artificial sound speed in the released solver. Relative error: difference divided by the reference magnitude. Absolute lift error: difference without that division. Rollout: time evolution after a global reduced model has been trained. A100: the cluster GPU used for new timings. Admission: the numerical checks required before a result supports a comparison.

Additional terms: bulk coordinates are low polynomial velocity weights. Enrichment adds local structure. Full polynomial complement evolves every admissible high-order polynomial coefficient without training. Representation floor is error outside that entire space. Complement MSE is squared error after normalizing the high-order vector. Additivity defect tests whether the decoder is nonlinear. LU is a direct sparse linear-system factorization; its host storage, setup, solves and transfers are charged. Tangent condition measures sensitivity of the coordinate-rate solve.

MSE: mean squared reconstruction error. p95 and p99: the value below which the indicated fraction of samples lies. Tangent: the local change in decoded velocity produced by a small coordinate change; its condition number describes unequal stretching of different coordinate directions. Encoder: fitted map from a leaf field to coordinates. Level: number of successive cell halvings from a root cell. Root grid: the initial rectangles before any refinement. Hysteresis: different rules for entering and leaving a leaf type to reduce repeated switching. Quadrature: weighted evaluations used to compute integrals. Weak form: equations tested by integration against smooth basis functions. LDG: a weak diffusion discretization with local auxiliary gradients. CG: conjugate gradients, an iterative linear-system solver. BDF2: a history-based implicit second-order time step. A pressure residual measures how closely a computed solution satisfies its linear system.

Reynolds number: the ratio of inertia to viscous effects. DFG: the published channel-cylinder benchmark used here. Brinkman damping: friction inside a smooth solid mask. Sponge: relaxation near the outlet that reduces reflected disturbances. f64: double-precision floating-point state and arithmetic. CPU/GPU: the host processor and graphics accelerator; this solver charges both in elapsed time. Seed: the fixed random-number key used for sampling and fitting. MAD: median absolute deviation, used only to describe timing outliers. Generalization: a frozen method evaluated at a Reynolds number excluded from fitting and configuration selection. Global reduced model: a small coordinate system for the entire flow field, unlike one coordinate system on each selected tree leaf. Reconstruction: evaluating a field from coordinates. Numerical reference: a separately resolved computation used for comparison, with its own disclosed uncertainty.
