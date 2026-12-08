# Trained replacement leaves on the cylinder

Provisional research record: trained replacement leaves are implemented and validated independently; developed target comparisons and final qualification are still pending.

The solver advances incompressible weak DG momentum with a compatible non-periodic tree pressure projection. Trained coordinates replace velocity coefficients inside wake leaves; analytically imposed pressure directions are evolved and counted separately. A shared trained map supports the recorded active coordinate sizes. Equal-size POD gets the identical size ladder and optimal fitting-donor modes in each constrained space. The full untrained field and both same-implementation and natural polynomial solvers are controls. [Formulation](R2_METHOD.md), [prospective protocol and amendments](R2_PROTOCOL.md), [running log](NOTES.md).

On a replacement leaf, $u_\ell=F_{s_\ell}a_\ell+E P_{s_\ell}d_\theta(z_\ell,c_\ell)$. Actual coarse/fine pressure coupling satisfies $D_\ell E P_{s_\ell}=0$. Additional fixed subface directions count as evolved state. Inactive fixed and latent padding must stay exactly zero. Viscosity/body damping in the fixed/native space is implicit; learned coordinates use their weak tangent rate. Pressure factors, solves and host/device transfers are charged. Full fields are reconstructed for each weak flux evaluation; the current implementation is not hyper-reduced.

## Scope and force references

Re100 is excluded from fitting and is used for numerical configuration/threshold development. Re95 is excluded from fitting and configuration selection. Donors Re90/110 fit weights and POD; Re80 is reused for model and numerical validation. The selection chronology includes measured amendments before any replacement-leaf target score, rather than presenting the first proxy as the final rule.

Re100 uses the published DFG constants. Re95 uses the retained numerical reference below. Its order comparison also changes time-step factor and retains the same finest immersed geometry; the differences are sensitivity observations, not rigorous error bounds. Every Re95 error is conditional on this reference.

| Quantity | Re100 benchmark | Re95 literal-period reference | Re95 half-step change | Re95 order change |
|---|---:|---:|---:|---:|
| CD_max | 3.2274 | 3.2316 | 9.4165e-05% | 0.41568% |
| CL_max | 0.9866 | 0.919443 | 0.001108% | 0.45889% |
| St | 0.30184 | 0.300849 | 6.9896e-05% | 0.21031% |
| dp | 2.4832 | 2.45745 | 0.0011155% | 0.27531% |

Channel 2.2 by 0.41; cylinder diameter 0.1, center (0.2, 0.2); roots [16, 3], maximum level 5. Inflow maximum/mean 1.5/1. Immersed mask: damping time 5e-05, smooth width 0.15 finest cells, inset 2 widths.

All four relative errors must pass the declared one-percent tier under both stationary-cycle and literal last-period estimators. Period and amplitude drift must each be below the protocol limits. Final selected rows need a full halved-step and independent tight-CG pressure trajectory, with both estimators meeting the numerical-change gate. Direct pressure has no iterative tolerance. Full finest-surface and inset/smoothing refinement has not been established; benchmark agreement does not certify continuum or immersed-geometry convergence.

## Selected same-allocation comparison

Complete repeated target comparisons are still pending. No provisional target observation is promoted into a final row.

## Independent training and selection

| Training panel | Candidate | Genuine relative parameter change | Validation objective | Model SHA256 |
|---|---|---:|---:|---|
| cyr2train22 | q6_f8_k10 | 1.46873 | level-wise retained | `2038577d2703be96093b635fbd60759a0fa2b585d50884cbddba49298ce03cd7` |
| cyr2train22 | q6_f8_k12 | 1.48154 | level-wise retained | `d7c6d8f9f7883ce55469462b32bd41ddc040bb0de4d3fbb40a79798504ff0ce9` |
| cyr2train22 | q6_f8_k16 | 1.58218 | level-wise retained | `03f3580c9d1eb9619bd8e5583f03ff95f390a337ee61de9c2a377fa45c5b0ef6` |
| cyr2train22 | q8_f8_k10 | 1.58319 | level-wise retained | `69cd5bba146362e27ec13bf5aa68ba3bd7816a620edc78f07304a176d6d94889` |
| cyr2train22 | q8_f8_k12 | 1.43876 | level-wise retained | `ae715206b4232130816df281cc92a7794cc5a2954252defb455f521dcba10876` |
| cyr2train22 | q8_f8_k16 | 1.56799 | level-wise retained | `8143d200299d85a250b9a34b3e70ae22f70d3ef0f67c27f4dbd02db5ef8cb975` |
| cyr2nest26 | width32 | 1.90791 | 0.000688005 | `08de55e7868c34b8d39acbc0d4584da68eed56e0e147e4f64f8271435a3189cd` |
| cyr2nest26 | width64 | 1.7303 | 0.000439092 | `105347705793a26f4c3e2916119cc492cd3cdc24e5f616d390507397853e0ecb` |

The nested candidates are explicitly trained with inactive coordinate masks and legal interface projections. The constant-rank candidates come from the earlier full-field fit. POD is fitted only on the fitting donors, inside the exact admissible basis, and is optimal for the same normalized high-field reconstruction objective used in training. This is not a claim of globally optimal physical-field error. Network weights, fixed matrices and POD modes are auxiliary storage. State counts include every active fixed and learned coefficient without subtracting incompressibility constraints. [Full-field training audit](evidence/cyr2train22-audit.json), [nested training audit](evidence/cyr2nest26-validation.json).

Frozen trained choice `constant`: 6 modal functions per axis (degree 5), width 64, active coordinate choices [16]. Each accepted trained leaf evolves its actual fixed count plus the selected learned count, totaling 24–30 coordinates over supported interface patterns. It does not retain the native 18-coefficient block. Unused entries in padded buffers remain zero. Weights and base matrices are byte-identical to the original donor-training artifact; only the optimal POD control and wrapper metadata were rebuilt. [Frozen weight provenance](models/r2_provenance.json).

Before targets: compare nested widths32/64 and retained constant-rank fallback on actual Re80 policy. Require projected tangent p99<=1e4, parameter change>=.001, median additivity>=1e-4; require majority wake coordinates/area and field error<=1.5 best per threshold; minimize geometric mean counts across .03/.01/.003, within2% prefer smaller width then fewer rank choices. Select each control own fastest stable Re80 step with field gap<=.001; learned wake majority required only for trained candidate.

| Candidate | Status/rejection | Geometric mean validation count | Rank choices |
|---|---|---:|---|
| width32 | complete / wake majority | 30717.9 | [10, 12, 14, 16] |
| width64 | complete / wake majority | 30481.7 | [10, 12, 14, 16] |
| constant | complete / none | 31989 | [16] |

Selected donor artifact: `constant`. Its independent step choices are retained below; these startup runs do not qualify developed forces.

| Method/option | Stable field gate | Difference from own baseline | Post-startup seconds/unit | Step factor |
|---|---|---:|---:|---:|
| trained / trained_1.6 | True | 0% | 187.938 | 1.6 |
| trained / trained_3.2 | True | 0.00073522% | 126.505 | 3.2 |
| pod / pod_1.6 | True | 0% | 179.813 | 1.6 |
| pod / pod_3.2 | True | 0.00086698% | 123.684 | 3.2 |
| bubble / bubble_1.6 | True | 0% | 156.325 | 1.6 |
| poly / poly_1.6 | True | 0% | 178.545 | 1.6 |
## Algebra and equilibrium verification

Synthetic mixed-interface tests verify the actual weak operator and pressure kernel. No-body Poiseuille tests exercise adaptation and zero padding. These local correctness fixtures do not qualify cylinder forces or supply table timings. The short genuine trained smoke uses the rejected nested-width candidate and is explicitly identified; final model qualification comes from its complete target invocations.

| Fixture | Status | Relative field/operator error | Pressure residual | Maximum learned pressure action | Inactive state |
|---|---|---:|---:|---:|---:|
| [Coarse/fine weak operator](evidence/r2-linear-fixture.json) | passed | 1.31561e-15 | 8.2506e-14 | 1.13933e-15 | 0 |
| [Full untrained interface](evidence/r2-interface-smoke.json) | passed | 1.70523e-14 | 2.95642e-13 | 1.05023e-15 | 0 |
| [Variable-rank POD / direct pressure](evidence/r2-nested-smoke.json) | passed | 1.40047e-14 | 3.93774e-13 | 1.05023e-15 | 0 |
| [Variable-rank POD / tight tree CG](evidence/r2-nested-cg-smoke.json) | passed | 1.40537e-14 | 9.99475e-11 | 1.05023e-15 | 0 |
| [Genuine nested-width candidate](evidence/r2-nested-trained-smoke.json) | passed | 0.000622461 | 7.95656e-14 | 1.88099e-16 | — |

Independent NumPy decoder/constraint replay of the frozen model’s retained Re80 validation field has relative error 5.39611e-17. All inactive fixed/native-latent/rank coordinates are zero; the minimum active learned-minus-fixed dimension is 2. This is a reconstruction audit, not a target force or timing observation.

## Complete target observations

Each force/count/time row is one complete solver invocation. Cold means its first solve including compilation and setup; warm means a fresh full startup solve after compilation. All repetitions are retained. Timing comparisons are valid only within one explicitly named uncontended A100 allocation. Missing or failed observations stay visible.

`cyr2main28`: pending collection/analysis.

### cyr2fine29: Full Re100 fine ladder: all four same-solver methods, plus natural polynomial

GPU: `NVIDIA A100 80GB PCIe, GPU-e1155fbe-2d60-1685-178c-9d7f9cbab295`; source `4f52dffbd03e3ebdedc4c3b80bbbd260cd3f95d9`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---:|---|
| trained / 2:0.003:5 / cold / 3.2 | ok | 0.13044% / 1.5683% / 0.2191% / 0.49969% | False | 59043.9 / 61548.2; 12079.9 | 18.561% / 48.159% | 2339.35 | 292.419 / 251.235 |
| pod / 2:0.003:5 / cold / 3.2 | failed | — / — / — / — | False | — / —; — | — / — | — | — / — |
| bubble / 2:0.003:5 / cold / 1.6 | ok | 0.1533% / 1.3855% / 0.14316% / 0.51603% | False | 62176.9 / 65059.4; 11981.8 | 0% / — | 2947.72 | 368.465 / 321.912 |
| poly / 2:0.003:5 / cold / 1.6 | ok | 0.14222% / 1.3826% / 0.26069% / 0.5093% | False | 93172.9 / 95750.1; 20705.1 | 0% / — | 4243.12 | 530.389 / 554.846 |
| natural polynomial / 2:0.04:5 / cold / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 28331.1 / 29511; 6295.8 | — / — | 732.633 | 91.5791 / 86.6958 |

Failure `pod_tol0.003_rep0`: `FloatingPointError('replacement instability at 0.5339999999999999')`; last observed time 0.532.
Trained `2:0.003:5` repetition 0: whole/developed learned coordinate fraction 18.561%/19.151%; wake learned coordinate fraction 48.159%/47.788%; wake area coverage 95.949%/96.045%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 51.477%. This excludes native wake leaves and is not a whole-wake energy fraction.

### cyr2nat30: Selected natural-polynomial half-step and independent tight-CG checks

GPU: `NVIDIA A100 80GB PCIe, GPU-d881b2b0-b08f-83e6-0f3d-e646626625cc`; source `cf238b9ca1e35454d4dd0c0784b69e232eae80ee`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---:|---|
| natural polynomial / 2:0.04:5 / cold / 0.8 | ok | 0.34478% / 0.40369% / 0.17548% / 0.99101% | True | 28324.3 / 29500.2; 6294.3 | — / — | 1063.72 | 132.964 / 128.37 |
| natural polynomial / 2:0.04:5 / cold / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 28331.1 / 29511; 6295.8 | — / — | 3336.24 | 417.03 / 416.325 |


`cyr2front31`: pending collection/analysis.

### Complete retained natural-polynomial ladder

Complete retained natural-polynomial invocations with unchanged equations. Force/count/time remain paired within each row. Different allocations: never use their times for cross-job ratios. Final selected controls must be remeasured alongside trained/POD/untrained leaves.

| Allocation / threshold | Drag / lift / frequency / pressure errors | Joint one-percent force gate | Mean evolved count | Own cold seconds/unit |
|---|---|---|---:|---:|
| cycmpfront17 / 2:.05:5 | 0.47233% / 1.4029% / 0.28003% / 1.4277% | False | 26291.6 | 91.2429 |
| cycmpfront17 / 2:.04:5 | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 28331.1 | 107.643 |
| cycmpfront17 / 2:.03:5 | 0.39323% / 1.3164% / 0.21276% / 0.77935% | False | 32941.3 | 126.5 |
| cycmp0110 / 2:.01:5 | 0.21653% / 0.64298% / 0.16279% / 0.54838% | True | 56844.1 | 156.505 |
| cycmpn00319 / 2:.003:5 | 0.12434% / 1.6112% / 0.27666% / 0.51422% | False | 110691 | 477.528 |

## Qualification and verdict

No learned-leaf win is established. Full target observations, selected checks and repeated same-allocation comparisons remain pending.

The cited Basilisk rows do not meet the complete force tier, and FE timing is a separate workload from its accuracy measurement. These sources do not establish a tree-over-classical speedup at equal force accuracy.

## Cited context: separate hardware and protocols

These are retained citations, not same-allocation reruns unless identified above. Force errors are signed source percentages. [Released results](../../release/adaptive-patch-tree/results/RESULTS.md).

### Released tree: retained A100 allocations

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

### Basilisk: one CPU core

| Solver | Setting | Finest cell / diameter | Max. drag | Max. lift | Strouhal | Pressure diff. | Unknowns or cells | Solve time | Seconds per simulated time unit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/12 | -2.16% | -15.39% | +2.16% | -8.00% | 11,624 | 28.3 s | 4 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/12 | -2.20% | -15.32% | +1.98% | -8.00% | 12,680 | 27.9 s | 3 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/23 | +5.35% | +23.83% | -0.77% | -14.03% | 21,674 | 215 s | 27 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/23 | +7.07% | +21.08% | -0.69% | -12.89% | 40,851 | 274 s | 34 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/47 | +1.08% | +5.10% | -0.23% | -0.72% | 31,419 | 1097 s | 137 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/47 | +0.74% | +4.00% | +0.07% | -0.21% | 78,213 | 2336 s | 292 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/93 | +0.92% | +2.65% | -0.41% | -0.67% | 40,372 | 3191 s | 399 |

### Body-fitted FE: Re100 accuracy only

| Solver | Setting | Finest cell / diameter | Max. drag | Max. lift | Strouhal | Pressure diff. | Unknowns or cells | Solve time | Seconds per simulated time unit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Finite elements, body-fitted (earlier study), CPU | curved P4/P3 Taylor-Hood |  | +0.01% | +0.04% | +0.00% | +0.01% |  | unpaired | unpaired |

The released FE normalization 381 seconds/unit is retracted: its archived workload spans 0.1 units, giving 6472 warm seconds/unit on 16 CPU threads at re105. This time is not paired with the cited Re100 accuracy.

[Earlier global reduced models](../../../../../../reports/2026-11-06-cylinder-unsteady/2026-11-06-cylinder-unsteady.md) used different training and rollout protocols, including Re100 fitting data. Their report labels Re95 as development and Re105 as held out. Pressure-probe error is not reported; lift error below is absolute, and their state count includes algebraic pressure. Formally unresolved under the predeclared quadrature check: relative change of a near-zero tested divergence vector failed the operator rule, despite small metric changes.

| Reduced model (earlier study) | Unknowns | Strouhal error | Max. drag error | Max. lift error (absolute) | Largest velocity error | Rollout time |
|---|---:|---:|---:|---:|---:|---:|
| POD-Galerkin, rank 8 | 24 | 0.66% | 1.11% | 0.084 | 4.46% | 0.15 s |
| POD-Galerkin, rank 16 | 48 | 0.06% | 0.02% | 0.007 | 1.19% | 0.28 s |
| POD-Galerkin, rank 24 | 72 | 0.15% | 0.00% | 0.012 | 0.96% | 0.54 s |
| Neural bank from the steady campaign (4 modes) | 12 | 55.60% | 27.81% | 0.893 | 29.2% | 0.08 s |
| Neural bank retrained on shedding data (16 modes) | 48 | 0.20% | 1.02% | 0.001 | 2.12% | 0.28 s |

Their short-rollout timing workload is separate from those accuracy rows and excludes the startup transient and training. Do not interpret these as like-for-like cylinder speedups.

| Archived Re105 CPU method | Cold seconds/unit | Warm seconds/unit | Field reconstruction seconds/unit |
|---|---:|---:|---:|
| FE production reference | 6492.81 | 6472 | — |
| pod_r8 | 85.1467 | 1.45905 | 34.5116 |
| pod_r16 | 201.261 | 2.77321 | 42.5536 |
| pod_r24 | 356.377 | 5.38854 | 51.8461 |
| frozen_bank_r4 | 40.5102 | 0.793626 | 32.1196 |
| bank_r16 | 184.768 | 2.81675 | 42.5283 |

## Retention, failures and compute

The incomplete fixed pressure space, function-name training failure, insufficient refinement-closure cap, synthetic covariance eigenvector mixing and rejected large time step are retained in NOTES and their raw manifests. The old enrichment-only result is historical evidence, not a learned win. [Historical generated report](ROUND1_REPORT.md). All owned terminal remote directories are removed only after checksum retention. No sealed cohort was accessed. The folder restriction excludes a canonical lab-log write.

Charged allocation plus conservative local tests: 42.0789 GPU-hours of 70, snapshot 2026-12-08T14:01:01.622771+00:00. Every allocation is listed; pending reservations are not reported as spent compute.

| Job / ID | State | Allocated seconds | Archived source |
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
| cyr2val23 / 8022009 | COMPLETED | 382 | `d02cab976bb93e614ec696cb94a9a48ec27ace60` |
| cyr2val24 / 8022841 | COMPLETED | 1104 | `dee4a5ef0408b3fa2c4c9f669b771e0bf2fc328a` |
| cyr2cost25 / 8024098 | COMPLETED | 1097 | `d63188951101ecf09fa57fcfa6e67a7fc422467e` |
| cyr2nest26 / 8028046 | COMPLETED | 297 | `e3caa7792ad9a216bb003894e0802f2169214767` |
| cyr2nval27 / 8030346 | COMPLETED | 2021 | `863c06975cb34298f80193b976a854ee53d60c8c` |
| cyr2main28 / 8032146 | RUNNING | 10797 | `f09d2f28526d4089c64a0147dceaba416bbbad2c` |
| cyr2fine29 / 8032264 | COMPLETED | 10588 | `4f52dffbd03e3ebdedc4c3b80bbbd260cd3f95d9` |
| cyr2nat30 / 8032429 | COMPLETED | 4421 | `cf238b9ca1e35454d4dd0c0784b69e232eae80ee` |
| cyr2front31 / 8033522 | RUNNING | 3638 | `c726a0f4f981c2d73969caed17bbb439fb06b914` |

## Glossary

Reynolds number (Re): inertia relative to viscosity. DFG: the published cylinder benchmark. Drag/lift (CD_max/CL_max): peak force along/across the channel. Strouhal (St): dimensionless shedding frequency. Pressure difference (dp): front-minus-back cylinder probe pressure at half a shedding period. Cycle/period: one complete vortex-shedding oscillation. Literal period: the last complete developed interval. Stationarity: small changes between successive cycles. Relative error: difference divided by reference magnitude. Absolute error: difference without division.

Leaf: one active rectangle of the quadtree. Rank: the number of active reduced coordinates. A setting p:t:L gives native polynomial degree, representation threshold and maximum tree level; the released setting adds Mach number. Modal count q is one greater than polynomial degree. Native/polynomial: directly evolved polynomial velocity coefficients. Decoder/encoder: learned maps from/to coordinates. Nested: the runtime supports several active coordinate counts; the selected model can use a single rank, and inactive entries are zero. POD: optimal linear modes from the same donors. Bubble: the full untrained admissible field control. Poly: polynomial leaves through the common replacement engine. Natural: the optimized native-polynomial implementation. Fixed coordinates: evolved pressure-compatible directions imposed analytically. Gate: measured representation acceptance threshold. Pattern/subface: which interfaces meet finer cells and the resulting partial faces. Tangent: derivative of the decoded field with respect to coordinates. Its condition measures unequal stretching. Nonlinearity/additivity defect: failure of decoded sums to equal sums of decoded fields.

DG/LDG: weak face-coupled transport/diffusion discretizations. Weak form: integrated equations tested against basis functions. Projection/Poisson: pressure correction enforcing discrete divergence. Solenoidal/kernel: divergence-free fields or fields annihilated by a specified operator. Brinkman damping: friction representing the immersed solid. Mask/inset: the smoothed solid indicator and its inward shift. BDF/Adams–Bashforth: implicit/explicit multistep time formulas. CG/LU: iterative/direct sparse linear solves. Hyper-reduction: evaluating equations with fewer field samples.

Residual: remaining imbalance in the discrete equations. Tolerance: the requested relative linear-solve residual; direct LU has no iterative tolerance. Galerkin: projecting equations onto chosen basis functions. Normalization: dividing out field amplitude during fitting. Shedding: repeated release of vortices from the cylinder. Body-fitted: a mesh following the cylinder boundary. FE: finite elements, fields represented by mesh basis functions. Mach: maximum inflow speed divided by the artificial sound speed in the released compressible solver. PCIe: the accelerator-to-host interconnect type. Double precision: the arithmetic used in every accepted GPU run.

Evolved unknowns: all active time-updated coefficients, with physical-time mean. Pressure, weights, modes, reconstructed fields, padding and history arrays are auxiliary storage. Learned full/wake fraction: trained coordinates divided by all evolved coordinates in the full domain/interior wake; area coverage is a different measure. Cold/warm: first compiled solve/fresh complete repetition after compilation. Whole/developed: costs with startup/within the final developed window. A100: the cluster GPU. CPU: the host processor. Outlier: a timing flagged by the retained robust MAD rule; none are removed. MAD: median absolute deviation. Donor/validation/held out: fitting flow/configuration-selection flow/frozen generalization flow. MSE: mean squared reconstruction error. p99: the ninety-ninth percentile. Qualification: the declared force, stationarity and numerical checks. SHA256/commit: content hash/archived source revision.
