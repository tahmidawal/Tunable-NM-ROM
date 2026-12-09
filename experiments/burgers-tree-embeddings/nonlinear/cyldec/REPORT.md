# Trained replacement leaves on the cylinder

Final retained comparison. The budget overrun, missing qualification and unexecuted prospective settings are explicit below.

The solver advances incompressible weak DG momentum with a compatible non-periodic tree pressure projection. Trained coordinates replace velocity coefficients inside wake leaves; analytically imposed pressure directions are evolved and counted separately. A shared trained map supports the recorded active coordinate sizes. Equal-size POD gets the identical size ladder and optimal fitting-donor modes in each constrained space. The full untrained field and both same-implementation and natural polynomial solvers are controls. [Formulation](R2_METHOD.md), [prospective protocol and amendments](R2_PROTOCOL.md), [running log](NOTES.md).

On a replacement leaf, $u_\ell=F_{s_\ell}a_\ell+E P_{s_\ell}d_\theta(z_\ell,c_\ell)$. Actual coarse/fine pressure coupling satisfies $D_\ell E P_{s_\ell}=0$. Additional fixed subface directions count as evolved state. Inactive fixed and latent padding must stay exactly zero. Viscosity/body damping in the fixed/native space is implicit; learned coordinates use their weak tangent rate. Pressure factors, solves and host/device transfers are charged. Full fields are reconstructed for each weak flux evaluation; the current implementation is not hyper-reduced. The common-engine polynomial row inherits decoder-order quadrature, while the optimized natural-polynomial row uses native-order quadrature. They qualify against forces separately; their contrast does not isolate kernel cost at fixed quadrature.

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

Mean evolved counts integrate active coordinates over physical time. Reported learned fractions divide integrated learned count by integrated total count in the stated region; area coverage is separate.

Reported wake fractions use this interior region: All levels of whole interior leaves with xlo>=.26, xhi<=1.8, ylo>0 and yhi<.41. This denominator includes native fine leaves and is not restricted to supported decoder levels. Body, wall and outlet strips remain in the full-state count.

Re100, `cyr2rep10034`; verified timing isolation: True. Each line couples forces, counts and cost from one actual complete invocation. Warm is the actual invocation at the median whole-run warm cost, not a force/cost splice.

| Method / phase / threshold / step factor | Drag / lift / frequency / pressure errors | Mean evolved whole / developed; pressure whole | Learned full / wake fraction | Whole seconds | Whole / developed seconds per unit | Fully qualified |
|---|---|---|---|---:|---|---|
| trained / cold / 2:0.01:5 / 3.2 | 0.30294% / 0.25758% / 0.25414% / 0.86378% | 31407.4 / 32754.8; 6385.27 | 20.435% / 61.525% | 1396.59 | 174.574 / 169.228 | True |
| trained / median warm / 2:0.01:5 / 3.2 | 0.30294% / 0.25758% / 0.25414% / 0.86378% | 31407.4 / 32754.8; 6385.27 | 20.435% / 61.525% | 1307.61 | 163.452 / 169.174 | True |
| pod / cold / 2:0.01:5 / 1.6 | 0.30266% / 0.28811% / 0.30669% / 0.86065% | 31542.5 / 32977.6; 6409.27 | 0% / — | 1912.05 | 239.007 / 245.306 | True |
| pod / median warm / 2:0.01:5 / 1.6 | 0.30266% / 0.28811% / 0.30669% / 0.86065% | 31542.5 / 32977.6; 6409.27 | 0% / — | 1849.75 | 231.219 / 245.348 | True |
| bubble / cold / 2:0.01:5 / 1.6 | 0.29793% / 0.089517% / 0.10434% / 0.82442% | 32276.5 / 33704.6; 6336.45 | 0% / — | 1704.82 | 213.102 / 211.396 | False |
| bubble / median warm / 2:0.01:5 / 1.6 | 0.29793% / 0.089517% / 0.10434% / 0.82442% | 32276.5 / 33704.6; 6336.45 | 0% / — | 1627.66 | 203.457 / 209.901 | False |
| poly / cold / 2:0.01:5 / 1.6 | 0.35038% / 0.6263% / 0.21396% / 0.90382% | 45580.4 / 47584.8; 10129 | 0% / — | 1802.47 | 225.309 / 222.949 | False |
| poly / median warm / 2:0.01:5 / 1.6 | 0.35038% / 0.6263% / 0.21396% / 0.90382% | 45580.4 / 47584.8; 10129 | 0% / — | 1718.6 | 214.825 / 222.482 | False |
| natural / cold / 2:0.04:5 / 1.6 | 0.34469% / 0.41106% / 0.17582% / 0.99514% | 28331.1 / 29511; 6295.8 | — / — | 761.991 | 95.2488 / 91.9123 | True |
| natural / median warm / 2:0.04:5 / 1.6 | 0.34469% / 0.41106% / 0.17582% / 0.99514% | 28331.1 / 29511; 6295.8 | — / — | 708.341 | 88.5426 / 91.0407 | True |

| Trained / control, phase | Evolved count ratio | Whole-startup time ratio | Developed time ratio | Matched qualification |
|---|---:|---:|---:|---|
| pod, cold | 0.995719 | 0.730416 | 0.689864 | True |
| bubble, cold | 0.973074 | 0.819206 | 0.800525 | False |
| poly, cold | 0.689056 | 0.774823 | 0.759043 | False |
| natural, cold | 1.10859 | 1.83282 | 1.84119 | True |
| pod, median_warm_invocation | 0.995719 | 0.706911 | 0.689524 | True |
| bubble, median_warm_invocation | 0.973074 | 0.803371 | 0.805969 | False |
| poly, median_warm_invocation | 0.689056 | 0.760861 | 0.760391 | False |
| natural, median_warm_invocation | 1.10859 | 1.84602 | 1.85822 | True |

Ratios below one favor trained leaves. Only ratios marked with matched qualification support an equal-accuracy, numerically qualified comparison; the others are descriptive and establish no win. Separate timing arrays, outlier counts and every failed threshold appear below.

The trained median-warm whole-state means are native 21513.3, fixed on trained leaves 3475.99, and learned 6418.2. The developed-window means are 22045.9, 3763.65, and 6945.2, respectively. All three categories count as evolved state.

| Actual median-warm invocation | Configuration / initialization seconds | Advance seconds | Adaptation, fits and rebuild seconds | Other measured seconds |
|---|---:|---:|---:|---:|
| trained | 0 / 1.85047 | 871.555 | 390.471 | 43.7363 |
| pod | 0 / 1.85611 | 1405.09 | 396.483 | 46.3243 |
| bubble | 0 / 1.84593 | 1200.48 | 379.481 | 45.8518 |
| poly | 0 / 1.81618 | 1084.39 | 573.813 | 58.5737 |
| natural | 0 / 0.478265 | 541.875 | 131.189 | 34.7989 |

Advance clocks include pressure/velocity solves; adaptation clocks include fitting and operator rebuilds. Other measured overhead includes reconstruction outside advances, diagnostics, callbacks and retained output. These disjoint components add to the same invocation’s whole-run clock. POD and the full untrained control share the frame/Gram source path with trained leaves. No explicit constant-frame cache is implemented; the compiler may move constant work outside the step loop, and this has not been profiled. No timing gap is attributed to this source pattern; the measured comparison describes the complete implementation. The optimized natural-polynomial control is retained alongside the common engine.

Re95, `cyr2rep9535`; verified timing isolation: True. Each line couples forces, counts and cost from one actual complete invocation. Warm is the actual invocation at the median whole-run warm cost, not a force/cost splice. Re95 errors are conditional on the numerical reference; its observed maximum order sensitivity is 0.45889%.

| Method / phase / threshold / step factor | Drag / lift / frequency / pressure errors | Mean evolved whole / developed; pressure whole | Learned full / wake fraction | Whole seconds | Whole / developed seconds per unit | Fully qualified |
|---|---|---|---|---:|---|---|
| trained / cold / 2:0.01:5 / 3.2 | 0.058202% / 0.72257% / 0.021591% / 0.10237% | 30624.2 / 31769.9; 6239.47 | 19.914% / 61.42% | 1738.39 | 217.298 / 208.92 | False |
| trained / median warm / 2:0.01:5 / 3.2 | 0.058202% / 0.72257% / 0.021591% / 0.10237% | 30624.2 / 31769.9; 6239.47 | 19.914% / 61.42% | 1642.56 | 205.32 / 206.923 | False |
| pod / cold / 2:0.01:5 / 1.6 | 0.063254% / 0.80533% / 0.0040917% / 0.10318% | 30850.2 / 32174.9; 6279.07 | 0% / — | 2012.31 | 251.538 / 246.927 | False |
| pod / median warm / 2:0.01:5 / 1.6 | 0.063254% / 0.80533% / 0.0040917% / 0.10318% | 30850.2 / 32174.9; 6279.07 | 0% / — | 1878.95 | 234.869 / 251.3 | False |
| bubble / cold / 2:0.01:5 / 1.6 | 0.040137% / 0.40425% / 0.05142% / 0.083834% | 31619.3 / 32892.2; 6215.85 | 0% / — | 1850.39 | 231.299 / 220.467 | False |
| bubble / median warm / 2:0.01:5 / 1.6 | 0.040137% / 0.40425% / 0.05142% / 0.083834% | 31619.3 / 32892.2; 6215.85 | 0% / — | 1685.89 | 210.736 / 217.558 | False |
| poly / cold / 2:0.01:5 / 1.6 | 0.097574% / 1.0365% / 0.013782% / 0.14265% | 44699.8 / 46581.7; 9933.3 | 0% / — | 1756.51 | 219.564 / 220.393 | False |
| poly / median warm / 2:0.01:5 / 1.6 | 0.097574% / 1.0365% / 0.013782% / 0.14265% | 44699.8 / 46581.7; 9933.3 | 0% / — | 1689.9 | 211.238 / 220.246 | False |
| natural / cold / 2:0.04:5 / 1.6 | 0.12765% / 1.0601% / 0.020631% / 0.43699% | 27961.9 / 29123.5; 6213.75 | — / — | 659.039 | 82.3799 / 70.8061 | False |
| natural / median warm / 2:0.04:5 / 1.6 | 0.12765% / 1.0601% / 0.020631% / 0.43699% | 27961.9 / 29123.5; 6213.75 | — / — | 597.167 | 74.6459 / 70.4458 | False |

| Trained / control, phase | Evolved count ratio | Whole-startup time ratio | Developed time ratio | Matched qualification |
|---|---:|---:|---:|---|
| pod, cold | 0.992674 | 0.863879 | 0.846079 | False |
| bubble, cold | 0.968527 | 0.93947 | 0.947627 | False |
| poly, cold | 0.685107 | 0.989683 | 0.947944 | False |
| natural, cold | 1.09521 | 2.63776 | 2.9506 | False |
| pod, median_warm_invocation | 0.992674 | 0.874191 | 0.82341 | False |
| bubble, median_warm_invocation | 0.968527 | 0.974299 | 0.951116 | False |
| poly, median_warm_invocation | 0.685107 | 0.971985 | 0.93951 | False |
| natural, median_warm_invocation | 1.09521 | 2.75059 | 2.93734 | False |

Ratios below one favor trained leaves. Only ratios marked with matched qualification support an equal-accuracy, numerically qualified comparison; the others are descriptive and establish no win. Separate timing arrays, outlier counts and every failed threshold appear below.

The trained median-warm whole-state means are native 21216.8, fixed on trained leaves 3308.84, and learned 6098.5. The developed-window means are 21655.3, 3557.75, and 6556.8, respectively. All three categories count as evolved state.

| Actual median-warm invocation | Configuration / initialization seconds | Advance seconds | Adaptation, fits and rebuild seconds | Other measured seconds |
|---|---:|---:|---:|---:|
| trained | 0 / 2.30413 | 1096.61 | 477.996 | 65.648 |
| pod | 0 / 1.82251 | 1449.03 | 385.315 | 42.7798 |
| bubble | 0 / 1.82557 | 1273.79 | 367.176 | 43.0956 |
| poly | 0 / 1.77431 | 1075.6 | 554.505 | 58.0226 |
| natural | 0 / 0.465748 | 439.341 | 126.524 | 30.8364 |

Advance clocks include pressure/velocity solves; adaptation clocks include fitting and operator rebuilds. Other measured overhead includes reconstruction outside advances, diagnostics, callbacks and retained output. These disjoint components add to the same invocation’s whole-run clock. POD and the full untrained control share the frame/Gram source path with trained leaves. No explicit constant-frame cache is implemented; the compiler may move constant work outside the step loop, and this has not been profiled. No timing gap is attributed to this source pattern; the measured comparison describes the complete implementation. The optimized natural-polynomial control is retained alongside the common engine.

![Complete force/count frontier](figures/r2-frontier.png)

Open markers fail a joint force gate. Failed trajectories remain in the tables and have no invented plotting position.

![Same-allocation repeated complete-startup timings](figures/r2-repeated-timings.png)

Timing dots retain every warm observation; hollow circles are cold. Hatched bars fail the joint force screen; other bars still need the numerical qualification shown in the tables. Timing comparisons apply within each named allocation.

![Terminal trained tree and reconstructed field at Re100](figures/r2-tree-re100.png)

![Terminal trained tree and reconstructed field at Re95](figures/r2-tree-re95.png)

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

The accepted selected primary Re100 terminal state independently replays in NumPy with relative field error 6.16051e-17; every inactive entry is zero and the minimum learned-minus-fixed dimension is 2. Its terminal learned coordinate fraction is 21.037% of the full state and 61.99% of the interior wake state. Learned energy is 0.90096% of total wake kinetic energy and 50.622% of within-leaf nonmean wake energy. These are post-regrid terminal observations, not time means or a warm timing row; the nonmean energy definition depends on the mesh. [Primary replay audit](evidence/r2-primary-state-replay100.json).
After the actual interface projection, the nonlinear residual branch has 7.9271% of the complete learned field norm; the stored linear skip has 99.968%. These components overlap, so their squared norm ratios are not additive energy shares. This diagnostic changes no selection or learned-win criterion.

| Terminal trained state / phase | NumPy field replay error | Learned full / wake coordinate fraction | Learned share of total / within-leaf nonmean wake energy | Nonlinear residual / learned field norm |
|---|---:|---|---|---|
| Re100 / cold | 6.42528e-17 | 21.037% / 61.99% | 0.90096% / 50.622% | 7.9271% |
| Re100 / median_warm_invocation | 7.08051e-17 | 21.037% / 61.99% | 0.90096% / 50.622% | 7.9271% |
| Re95 / cold | 6.18431e-17 | 20.401% / 61.792% | 0.88562% / 50.312% | 7.8937% |
| Re95 / median_warm_invocation | 6.60921e-17 | 20.401% / 61.792% | 0.88562% / 50.312% | 7.8937% |

These are terminal post-regrid values, separate from whole/developed time means. Total wake energy includes velocity means; within-leaf nonmean energy subtracts each leaf’s own mean and depends on the mesh. Neither energy ratio substitutes for the learned-win criterion.

## Complete target observations

Each force/count/time row is one complete solver invocation. Cold means its first solve including compilation and setup; warm means a fresh full startup solve after compilation. All repetitions are retained. Timing comparisons are valid only within one explicitly named uncontended A100 allocation. Missing or failed observations stay visible. Scalar errors below the force tier can still fail the fixed cycle-stability gate; the period and amplitude spread columns expose that distinction.

### cyr2main28: Full Re100 coarse ladder: all four same-solver methods, plus natural polynomial

GPU: `NVIDIA A100 80GB PCIe, GPU-4d93df32-aec8-40bc-f107-d8fc98bdf033`; source `f09d2f28526d4089c64a0147dceaba416bbbad2c`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| trained / 2:0.05:5 / cold / 3.2 | ok | 0.25608% / 3.4348% / 0.64098% / 2.0122% | False | 0.18685% / 0.91869% | 19466.7 / 20294.6; 4065.67 | 14.276% / 61.891% | 776.322 | 97.0403 / 80.3691 |
| trained / 2:0.03:5 / cold / 3.2 | ok | 0.28681% / 1.8571% / 0.40871% / 1.214% | False | 0.14593% / 0.239% | 22064.5 / 22271.1; 4590.07 | 15.254% / 62.013% | 685.995 | 85.7494 / 75.789 |
| trained / 2:0.01:5 / cold / 3.2 | ok | 0.30294% / 0.25758% / 0.25414% / 0.86378% | True | 0.13944% / 0.27796% | 31407.4 / 32754.8; 6385.27 | 20.435% / 61.525% | 1311.25 | 163.906 / 159.881 |
| pod / 2:0.05:5 / cold / 3.2 | ok | 0.53155% / 1.5352% / 1.0847% / 2.1345% | False | 0.15311% / 0.94753% | 19519.5 / 20309; 4074.07 | 0% / — | 757.641 | 94.7052 / 80.2193 |
| pod / 2:0.03:5 / cold / 3.2 | ok | 0.22445% / 2.4255% / 0.50575% / 1.2114% | False | 0.18779% / 0.44991% | 22028.9 / 22201.1; 4584.07 | 0% / — | 672.894 | 84.1118 / 75.5577 |
| pod / 2:0.01:5 / cold / 3.2 | failed | — / — / — / — | False | — / — | — / —; — | — / — | — | — / — |
| bubble / 2:0.05:5 / cold / 1.6 | ok | 0.39338% / 2.7847% / 1.0846% / 2.0199% | False | 0.1919% / 0.95756% | 19407.6 / 20172.4; 4057.5 | 0% / — | 623.706 | 77.9632 / 67.8705 |
| bubble / 2:0.03:5 / cold / 1.6 | ok | 0.1303% / 1.9393% / 0.2801% / 1.0878% | False | 0.48794% / 0.29204% | 22239.2 / 22426.6; 4553.85 | 0% / — | 902.819 | 112.852 / 107.211 |
| bubble / 2:0.01:5 / cold / 1.6 | ok | 0.29793% / 0.089517% / 0.10434% / 0.82442% | True | 0.059938% / 0.25442% | 32276.5 / 33704.6; 6336.45 | 0% / — | 1562.09 | 195.261 / 193.692 |
| poly / 2:0.05:5 / cold / 1.6 | ok | 0.9067% / 3.5024% / 0.12408% / 3.439% | False | 0.23433% / 1.002% | 23528.1 / 24667.2; 5228.47 | 0% / — | 819.831 | 102.479 / 98.3599 |
| poly / 2:0.03:5 / cold / 1.6 | ok | 0.50749% / 2.2201% / 0.35721% / 1.4186% | False | 0.25241% / 0.49047% | 28284.5 / 28583.5; 6285.45 | 0% / — | 1026.43 | 128.303 / 122.105 |
| poly / 2:0.01:5 / cold / 1.6 | ok | 0.35038% / 0.6263% / 0.21396% / 0.90382% | True | 0.079251% / 0.26573% | 45580.4 / 47584.8; 10129 | 0% / — | 1670.43 | 208.803 / 207.235 |
| natural polynomial / 2:0.04:5 / cold / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 0.15885% / 0.24015% | 28331.1 / 29511; 6295.8 | — / — | 709.921 | 88.7401 / 85.2696 |

Failure `pod_tol0.01_rep0`: `FloatingPointError('replacement instability at 2.7819999999999148')`; last observed time 2.78.
Trained `2:0.05:5` repetition 0: whole/developed learned coordinate fraction 14.276%/14.759%; wake learned coordinate fraction 61.891%/62.211%; wake area coverage 99.331%/99.856%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 57.337%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.03:5` repetition 0: whole/developed learned coordinate fraction 15.254%/15.735%; wake learned coordinate fraction 62.013%/62.735%; wake area coverage 99.229%/99.859%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 54.507%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.01:5` repetition 0: whole/developed learned coordinate fraction 20.435%/21.204%; wake learned coordinate fraction 61.525%/62.147%; wake area coverage 99.008%/99.619%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.795%. This excludes native wake leaves and is not a whole-wake energy fraction.

### cyr2fine29: Full Re100 fine ladder: all four same-solver methods, plus natural polynomial

GPU: `NVIDIA A100 80GB PCIe, GPU-e1155fbe-2d60-1685-178c-9d7f9cbab295`; source `4f52dffbd03e3ebdedc4c3b80bbbd260cd3f95d9`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| trained / 2:0.003:5 / cold / 3.2 | ok | 0.13044% / 1.5683% / 0.2191% / 0.49969% | False | 0.036983% / 0.080066% | 59043.9 / 61548.2; 12079.9 | 18.561% / 48.159% | 2339.35 | 292.419 / 251.235 |
| pod / 2:0.003:5 / cold / 3.2 | failed | — / — / — / — | False | — / — | — / —; — | — / — | — | — / — |
| bubble / 2:0.003:5 / cold / 1.6 | ok | 0.1533% / 1.3855% / 0.14316% / 0.51603% | False | 0.18087% / 0.098896% | 62176.9 / 65059.4; 11981.8 | 0% / — | 2947.72 | 368.465 / 321.912 |
| poly / 2:0.003:5 / cold / 1.6 | ok | 0.14222% / 1.3826% / 0.26069% / 0.5093% | False | 0.021228% / 0.096294% | 93172.9 / 95750.1; 20705.1 | 0% / — | 4243.12 | 530.389 / 554.846 |
| natural polynomial / 2:0.04:5 / cold / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 0.15885% / 0.24015% | 28331.1 / 29511; 6295.8 | — / — | 732.633 | 91.5791 / 86.6958 |

Failure `pod_tol0.003_rep0`: `FloatingPointError('replacement instability at 0.5339999999999999')`; last observed time 0.532.
Trained `2:0.003:5` repetition 0: whole/developed learned coordinate fraction 18.561%/19.151%; wake learned coordinate fraction 48.159%/47.788%; wake area coverage 95.949%/96.045%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 51.477%. This excludes native wake leaves and is not a whole-wake energy fraction.

### cyr2nat30: Selected natural-polynomial half-step and independent tight-CG checks

GPU: `NVIDIA A100 80GB PCIe, GPU-d881b2b0-b08f-83e6-0f3d-e646626625cc`; source `cf238b9ca1e35454d4dd0c0784b69e232eae80ee`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| natural polynomial / 2:0.04:5 / cold / 0.8 | ok | 0.34478% / 0.40369% / 0.17548% / 0.99101% | True | 0.15878% / 0.24006% | 28324.3 / 29500.2; 6294.3 | — / — | 1063.72 | 132.964 / 128.37 |
| natural polynomial / 2:0.04:5 / cold / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 0.15885% / 0.24015% | 28331.1 / 29511; 6295.8 | — / — | 3336.24 | 417.03 / 416.325 |


### cyr2front31: Complete symmetric intermediate force frontier and conservative POD stability repairs; retained and audited

GPU: `NVIDIA A100 80GB PCIe, GPU-6223c3e7-3f2e-9477-5bb9-23ed10f74dc2`; source `c726a0f4f981c2d73969caed17bbb439fb06b914`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| trained / 2:0.025:5 / cold / 3.2 | ok | 0.18365% / 1.6294% / 0.1607% / 0.92086% | False | 0.070803% / 0.81629% | 22917.3 / 23260.8; 4752 | 15.943% / 61.679% | 1181.92 | 147.74 / 144.252 |
| trained / 2:0.02:5 / cold / 3.2 | ok | 0.1487% / 1.3692% / 0.19153% / 0.82612% | False | 0.2209% / 0.82374% | 24718.7 / 25283.9; 5085.07 | 17.605% / 61.339% | 1238.68 | 154.835 / 139.42 |
| trained / 2:0.015:5 / cold / 3.2 | ok | 0.28282% / 0.18607% / 0.12233% / 0.80646% | False | 0.043646% / 0.58835% | 27004.2 / 27742.2; 5525.47 | 18.877% / 61.551% | 1218.2 | 152.275 / 133.364 |
| pod / 2:0.025:5 / cold / 3.2 | ok | 0.18893% / 1.5125% / 0.12858% / 0.88541% | False | 0.1026% / 0.82861% | 22968.7 / 23281.8; 4760.1 | 0% / — | 1156.19 | 144.523 / 140.282 |
| pod / 2:0.02:5 / cold / 3.2 | failed | — / — / — / — | False | — / — | — / —; — | — / — | — | — / — |
| pod / 2:0.015:5 / cold / 3.2 | failed | — / — / — / — | False | — / — | — / —; — | — / — | — | — / — |
| bubble / 2:0.025:5 / cold / 1.6 | ok | 0.16361% / 1.0987% / 0.15168% / 0.90412% | False | 0.2936% / 0.70626% | 23395 / 23740.5; 4754.7 | 0% / — | 1088.1 | 136.013 / 127.337 |
| bubble / 2:0.02:5 / cold / 1.6 | ok | 0.25712% / 0.95011% / 0.13979% / 0.95963% | False | 0.32786% / 0.79344% | 25097.2 / 25701.1; 5054.1 | 0% / — | 1514.71 | 189.339 / 176.401 |
| bubble / 2:0.015:5 / cold / 1.6 | ok | 0.24158% / 0.16041% / 0.18833% / 0.75876% | False | 0.050417% / 0.54234% | 27603.4 / 28329.2; 5489.25 | 0% / — | 1501.79 | 187.724 / 176.318 |
| poly / 2:0.04:5 / cold / 1.6 | ok | 0.62223% / 2.8703% / 0.066454% / 1.4942% | False | 0.37759% / 0.70478% | 25031 / 26191.4; 5562.45 | 0% / — | 1103.01 | 137.876 / 143.736 |
| pod / 2:0.02:5 / cold / 1.6 | ok | 0.1568% / 1.0363% / 0.11176% / 0.80775% | False | 0.20977% / 0.81087% | 24728.8 / 25361.6; 5086.72 | 0% / — | 1770.5 | 221.312 / 224.764 |
| pod / 2:0.015:5 / cold / 1.6 | ok | 0.26982% / 0.022984% / 0.10082% / 0.79086% | False | 0.072105% / 0.58375% | 27147.8 / 27939; 5548.87 | 0% / — | 1922.05 | 240.256 / 224.354 |
| pod / 2:0.01:5 / cold / 1.6 | ok | 0.30266% / 0.28811% / 0.30669% / 0.86065% | True | 0.24998% / 0.26983% | 31542.5 / 32977.6; 6409.27 | 0% / — | 2415.96 | 301.994 / 305.119 |

Prospective POD stability-repair rule: Only actual unstable settings at or coarser than the best complete force-qualified frontier setting; include known primary .01 if none qualifies. Use donor-validated reduced factor1.6, unchanged native cap/startup/model. No Re95 observation. Actual rerun thresholds: [0.02, 0.015, 0.01]. These target-informed step repairs use fixed donor-only weights; the original unstable rows stay retained.

Failure `pod_tol0.02_rep0`: `FloatingPointError('replacement instability at 3.261999999999862')`; last observed time 3.26.
Failure `pod_tol0.015_rep0`: `FloatingPointError('replacement instability at 2.9179999999999')`; last observed time 2.916.
Trained `2:0.025:5` repetition 0: whole/developed learned coordinate fraction 15.943%/16.472%; wake learned coordinate fraction 61.679%/62.248%; wake area coverage 99.198%/99.814%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 54.47%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.02:5` repetition 0: whole/developed learned coordinate fraction 17.605%/18.277%; wake learned coordinate fraction 61.339%/61.87%; wake area coverage 99.147%/99.752%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 52.737%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.015:5` repetition 0: whole/developed learned coordinate fraction 18.877%/19.704%; wake learned coordinate fraction 61.551%/62.214%; wake area coverage 99.115%/99.728%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 51.833%. This excludes native wake leaves and is not a whole-wake energy fraction.

### cyr2tcheck32: Selected trained full half-step and tight tree-CG checks: retained and qualified

GPU: `NVIDIA A100 80GB PCIe, GPU-662eb49d-1d4d-a693-a62c-7fbfef041e73`; source `4b096a0f9ea60d75b23b3be76f946af9565030ec`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| trained / 2:0.01:5 / cold / 1.6 | ok | 0.3037% / 0.2593% / 0.25422% / 0.85987% | True | 0.14087% / 0.27822% | 31403.3 / 32742.7; 6384.45 | 20.435% / 61.524% | 1948.52 | 243.564 / 237.339 |
| trained / 2:0.01:5 / cold / 3.2 | ok | 0.30294% / 0.25758% / 0.25414% / 0.86378% | True | 0.13944% / 0.27796% | 31407.4 / 32754.8; 6385.27 | 20.435% / 61.525% | 6147.45 | 768.431 / 693.854 |

Trained `2:0.01:5` repetition 0: whole/developed learned coordinate fraction 20.435%/21.203%; wake learned coordinate fraction 61.524%/62.146%; wake area coverage 99.008%/99.619%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.812%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.01:5` repetition 0: whole/developed learned coordinate fraction 20.435%/21.204%; wake learned coordinate fraction 61.525%/62.147%; wake area coverage 99.008%/99.619%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.795%. This excludes native wake leaves and is not a whole-wake energy fraction.

### cyr2pcheck33: Selected stable POD full half-step and tight tree-CG checks: terminal, retained and qualified

GPU: `NVIDIA A100 80GB PCIe, GPU-aafad47a-9358-af08-cda9-1eacee35afea`; source `fb210e71570a92db2a46dfb0941fefd665712a55`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| pod / 2:0.01:5 / cold / 0.8 | ok | 0.30284% / 0.28831% / 0.30546% / 0.85957% | True | 0.24753% / 0.27012% | 31537 / 32985.4; 6408.37 | 0% / — | 2791.29 | 348.911 / 361.311 |
| pod / 2:0.01:5 / cold / 1.6 | ok | 0.30266% / 0.28811% / 0.30669% / 0.86065% | True | 0.24998% / 0.26983% | 31542.5 / 32977.6; 6409.27 | 0% / — | 10651.8 | 1331.47 / 1374.09 |


### cyr2rep10034: Same-allocation Re100 five-method cold and three-warm full-startup comparison: completed, retained and audited

GPU: `NVIDIA A100 80GB PCIe, GPU-61e51c62-3b2d-491a-b5a7-38377f765df9`; source `e78fd67c1ba6a3e4954f4208d7e0e4d8b460389b`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| trained / 2:0.01:5 / cold / 3.2 | ok | 0.30294% / 0.25758% / 0.25414% / 0.86378% | True | 0.13944% / 0.27796% | 31407.4 / 32754.8; 6385.27 | 20.435% / 61.525% | 1396.59 | 174.574 / 169.228 |
| trained / 2:0.01:5 / warm 1 / 3.2 | ok | 0.30294% / 0.25758% / 0.25414% / 0.86378% | True | 0.13944% / 0.27796% | 31407.4 / 32754.8; 6385.27 | 20.435% / 61.525% | 1303.2 | 162.9 / 168.169 |
| trained / 2:0.01:5 / warm 2 / 3.2 | ok | 0.30294% / 0.25758% / 0.25414% / 0.86378% | True | 0.13944% / 0.27796% | 31407.4 / 32754.8; 6385.27 | 20.435% / 61.525% | 1307.61 | 163.452 / 169.174 |
| trained / 2:0.01:5 / warm 3 / 3.2 | ok | 0.30294% / 0.25758% / 0.25414% / 0.86378% | True | 0.13944% / 0.27796% | 31407.4 / 32754.8; 6385.27 | 20.435% / 61.525% | 1309.57 | 163.697 / 168.323 |
| pod / 2:0.01:5 / cold / 1.6 | ok | 0.30266% / 0.28811% / 0.30669% / 0.86065% | True | 0.24998% / 0.26983% | 31542.5 / 32977.6; 6409.27 | 0% / — | 1912.05 | 239.007 / 245.306 |
| pod / 2:0.01:5 / warm 1 / 1.6 | ok | 0.30266% / 0.28811% / 0.30669% / 0.86065% | True | 0.24998% / 0.26983% | 31542.5 / 32977.6; 6409.27 | 0% / — | 1838.59 | 229.824 / 244.751 |
| pod / 2:0.01:5 / warm 2 / 1.6 | ok | 0.30266% / 0.28811% / 0.30669% / 0.86065% | True | 0.24998% / 0.26983% | 31542.5 / 32977.6; 6409.27 | 0% / — | 1849.75 | 231.219 / 245.348 |
| pod / 2:0.01:5 / warm 3 / 1.6 | ok | 0.30266% / 0.28811% / 0.30669% / 0.86065% | True | 0.24998% / 0.26983% | 31542.5 / 32977.6; 6409.27 | 0% / — | 1850.43 | 231.304 / 246.593 |
| bubble / 2:0.01:5 / cold / 1.6 | ok | 0.29793% / 0.089517% / 0.10434% / 0.82442% | True | 0.059938% / 0.25442% | 32276.5 / 33704.6; 6336.45 | 0% / — | 1704.82 | 213.102 / 211.396 |
| bubble / 2:0.01:5 / warm 1 / 1.6 | ok | 0.29793% / 0.089517% / 0.10434% / 0.82442% | True | 0.059938% / 0.25442% | 32276.5 / 33704.6; 6336.45 | 0% / — | 1627.66 | 203.457 / 209.901 |
| bubble / 2:0.01:5 / warm 2 / 1.6 | ok | 0.29793% / 0.089517% / 0.10434% / 0.82442% | True | 0.059938% / 0.25442% | 32276.5 / 33704.6; 6336.45 | 0% / — | 1626.36 | 203.296 / 208.703 |
| bubble / 2:0.01:5 / warm 3 / 1.6 | ok | 0.29793% / 0.089517% / 0.10434% / 0.82442% | True | 0.059938% / 0.25442% | 32276.5 / 33704.6; 6336.45 | 0% / — | 1634.36 | 204.295 / 210.08 |
| poly / 2:0.01:5 / cold / 1.6 | ok | 0.35038% / 0.6263% / 0.21396% / 0.90382% | True | 0.079251% / 0.26573% | 45580.4 / 47584.8; 10129 | 0% / — | 1802.47 | 225.309 / 222.949 |
| poly / 2:0.01:5 / warm 1 / 1.6 | ok | 0.35038% / 0.6263% / 0.21396% / 0.90382% | True | 0.079251% / 0.26573% | 45580.4 / 47584.8; 10129 | 0% / — | 1727.92 | 215.99 / 222.831 |
| poly / 2:0.01:5 / warm 2 / 1.6 | ok | 0.35038% / 0.6263% / 0.21396% / 0.90382% | True | 0.079251% / 0.26573% | 45580.4 / 47584.8; 10129 | 0% / — | 1710.67 | 213.834 / 220.136 |
| poly / 2:0.01:5 / warm 3 / 1.6 | ok | 0.35038% / 0.6263% / 0.21396% / 0.90382% | True | 0.079251% / 0.26573% | 45580.4 / 47584.8; 10129 | 0% / — | 1718.6 | 214.825 / 222.482 |
| natural polynomial / 2:0.04:5 / cold / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 0.15885% / 0.24015% | 28331.1 / 29511; 6295.8 | — / — | 761.991 | 95.2488 / 91.9123 |
| natural polynomial / 2:0.04:5 / warm 1 / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 0.15885% / 0.24015% | 28331.1 / 29511; 6295.8 | — / — | 708.34 | 88.5424 / 91.2378 |
| natural polynomial / 2:0.04:5 / warm 2 / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 0.15885% / 0.24015% | 28331.1 / 29511; 6295.8 | — / — | 709.96 | 88.745 / 91.3969 |
| natural polynomial / 2:0.04:5 / warm 3 / 1.6 | ok | 0.34469% / 0.41106% / 0.17582% / 0.99514% | True | 0.15885% / 0.24015% | 28331.1 / 29511; 6295.8 | — / — | 708.341 | 88.5426 / 91.0407 |

Trained `2:0.01:5` repetition 0: whole/developed learned coordinate fraction 20.435%/21.204%; wake learned coordinate fraction 61.525%/62.147%; wake area coverage 99.008%/99.619%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.795%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.01:5` repetition 1: whole/developed learned coordinate fraction 20.435%/21.204%; wake learned coordinate fraction 61.525%/62.147%; wake area coverage 99.008%/99.619%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.795%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.01:5` repetition 2: whole/developed learned coordinate fraction 20.435%/21.204%; wake learned coordinate fraction 61.525%/62.147%; wake area coverage 99.008%/99.619%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.795%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.01:5` repetition 3: whole/developed learned coordinate fraction 20.435%/21.204%; wake learned coordinate fraction 61.525%/62.147%; wake area coverage 99.008%/99.619%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.795%. This excludes native wake leaves and is not a whole-wake energy fraction.
Warm `trained` `2:0.01:5`: all samples [162.90037988009863, 163.45161672891118, 163.69664480281062]; median 163.452, range 162.9–163.697, outliers 0. No sample was discarded.
Warm `pod` `2:0.01:5`: all samples [229.82357263937593, 231.219368299935, 231.30423807399347]; median 231.219, range 229.824–231.304, outliers 0. No sample was discarded.
Warm `bubble` `2:0.01:5`: all samples [203.45709004160017, 203.29562186147086, 204.2946200564038]; median 203.457, range 203.296–204.295, outliers 0. No sample was discarded.
Warm `poly` `2:0.01:5`: all samples [215.9895548215136, 213.833570063347, 214.8245952266734]; median 214.825, range 213.834–215.99, outliers 0. No sample was discarded.
Warm `natural` `2:0.04:5`: all samples [88.54244363913313, 88.74497776594944, 88.54260094696656]; median 88.5426, range 88.5424–88.745, outliers 0. No sample was discarded.

### cyr2rep9535: Frozen Re95 five-method cold and three-warm full-startup comparison: completed, retained and audited

GPU: `NVIDIA A100 80GB PCIe, GPU-6223c3e7-3f2e-9477-5bb9-23ed10f74dc2`; source `d272680fff5b630eeb9592e0b44327a005b30a88`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| trained / 2:0.01:5 / cold / 3.2 | ok | 0.058202% / 0.72257% / 0.021591% / 0.10237% | True | 0.10001% / 0.20327% | 30624.2 / 31769.9; 6239.47 | 19.914% / 61.42% | 1738.39 | 217.298 / 208.92 |
| trained / 2:0.01:5 / warm 1 / 3.2 | ok | 0.058202% / 0.72257% / 0.021591% / 0.10237% | True | 0.10001% / 0.20327% | 30624.2 / 31769.9; 6239.47 | 19.914% / 61.42% | 1643.42 | 205.428 / 207.129 |
| trained / 2:0.01:5 / warm 2 / 3.2 | ok | 0.058202% / 0.72257% / 0.021591% / 0.10237% | True | 0.10001% / 0.20327% | 30624.2 / 31769.9; 6239.47 | 19.914% / 61.42% | 1642.56 | 205.32 / 206.923 |
| trained / 2:0.01:5 / warm 3 / 3.2 | ok | 0.058202% / 0.72257% / 0.021591% / 0.10237% | True | 0.10001% / 0.20327% | 30624.2 / 31769.9; 6239.47 | 19.914% / 61.42% | 1573.72 | 196.715 / 185.519 |
| pod / 2:0.01:5 / cold / 1.6 | ok | 0.063254% / 0.80533% / 0.0040917% / 0.10318% | True | 0.18747% / 0.1937% | 30850.2 / 32174.9; 6279.07 | 0% / — | 2012.31 | 251.538 / 246.927 |
| pod / 2:0.01:5 / warm 1 / 1.6 | ok | 0.063254% / 0.80533% / 0.0040917% / 0.10318% | True | 0.18747% / 0.1937% | 30850.2 / 32174.9; 6279.07 | 0% / — | 1880.2 | 235.025 / 251.364 |
| pod / 2:0.01:5 / warm 2 / 1.6 | ok | 0.063254% / 0.80533% / 0.0040917% / 0.10318% | True | 0.18747% / 0.1937% | 30850.2 / 32174.9; 6279.07 | 0% / — | 1878.95 | 234.869 / 251.3 |
| pod / 2:0.01:5 / warm 3 / 1.6 | ok | 0.063254% / 0.80533% / 0.0040917% / 0.10318% | True | 0.18747% / 0.1937% | 30850.2 / 32174.9; 6279.07 | 0% / — | 1865.51 | 233.189 / 248.881 |
| bubble / 2:0.01:5 / cold / 1.6 | ok | 0.040137% / 0.40425% / 0.05142% / 0.083834% | True | 0.10705% / 0.22684% | 31619.3 / 32892.2; 6215.85 | 0% / — | 1850.39 | 231.299 / 220.467 |
| bubble / 2:0.01:5 / warm 1 / 1.6 | ok | 0.040137% / 0.40425% / 0.05142% / 0.083834% | True | 0.10705% / 0.22684% | 31619.3 / 32892.2; 6215.85 | 0% / — | 1691.17 | 211.396 / 219.705 |
| bubble / 2:0.01:5 / warm 2 / 1.6 | ok | 0.040137% / 0.40425% / 0.05142% / 0.083834% | True | 0.10705% / 0.22684% | 31619.3 / 32892.2; 6215.85 | 0% / — | 1685.89 | 210.736 / 217.558 |
| bubble / 2:0.01:5 / warm 3 / 1.6 | ok | 0.040137% / 0.40425% / 0.05142% / 0.083834% | True | 0.10705% / 0.22684% | 31619.3 / 32892.2; 6215.85 | 0% / — | 1665.82 | 208.228 / 211.275 |
| poly / 2:0.01:5 / cold / 1.6 | ok | 0.097574% / 1.0365% / 0.013782% / 0.14265% | False | 0.052486% / 0.20768% | 44699.8 / 46581.7; 9933.3 | 0% / — | 1756.51 | 219.564 / 220.393 |
| poly / 2:0.01:5 / warm 1 / 1.6 | ok | 0.097574% / 1.0365% / 0.013782% / 0.14265% | False | 0.052486% / 0.20768% | 44699.8 / 46581.7; 9933.3 | 0% / — | 1693.85 | 211.731 / 221.356 |
| poly / 2:0.01:5 / warm 2 / 1.6 | ok | 0.097574% / 1.0365% / 0.013782% / 0.14265% | False | 0.052486% / 0.20768% | 44699.8 / 46581.7; 9933.3 | 0% / — | 1689.9 | 211.238 / 220.246 |
| poly / 2:0.01:5 / warm 3 / 1.6 | ok | 0.097574% / 1.0365% / 0.013782% / 0.14265% | False | 0.052486% / 0.20768% | 44699.8 / 46581.7; 9933.3 | 0% / — | 1673.77 | 209.221 / 217.086 |
| natural polynomial / 2:0.04:5 / cold / 1.6 | ok | 0.12765% / 1.0601% / 0.020631% / 0.43699% | False | 0.073184% / 0.80916% | 27961.9 / 29123.5; 6213.75 | — / — | 659.039 | 82.3799 / 70.8061 |
| natural polynomial / 2:0.04:5 / warm 1 / 1.6 | ok | 0.12765% / 1.0601% / 0.020631% / 0.43699% | False | 0.073184% / 0.80916% | 27961.9 / 29123.5; 6213.75 | — / — | 597.167 | 74.6459 / 70.4458 |
| natural polynomial / 2:0.04:5 / warm 2 / 1.6 | ok | 0.12765% / 1.0601% / 0.020631% / 0.43699% | False | 0.073184% / 0.80916% | 27961.9 / 29123.5; 6213.75 | — / — | 596.84 | 74.605 / 70.6785 |
| natural polynomial / 2:0.04:5 / warm 3 / 1.6 | ok | 0.12765% / 1.0601% / 0.020631% / 0.43699% | False | 0.073184% / 0.80916% | 27961.9 / 29123.5; 6213.75 | — / — | 597.315 | 74.6643 / 70.5334 |

Trained `2:0.01:5` repetition 0: whole/developed learned coordinate fraction 19.914%/20.638%; wake learned coordinate fraction 61.42%/62.059%; wake area coverage 99.031%/99.64%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.379%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.01:5` repetition 1: whole/developed learned coordinate fraction 19.914%/20.638%; wake learned coordinate fraction 61.42%/62.059%; wake area coverage 99.031%/99.64%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.379%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.01:5` repetition 2: whole/developed learned coordinate fraction 19.914%/20.638%; wake learned coordinate fraction 61.42%/62.059%; wake area coverage 99.031%/99.64%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.379%. This excludes native wake leaves and is not a whole-wake energy fraction.
Trained `2:0.01:5` repetition 3: whole/developed learned coordinate fraction 19.914%/20.638%; wake learned coordinate fraction 61.42%/62.059%; wake area coverage 99.031%/99.64%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.379%. This excludes native wake leaves and is not a whole-wake energy fraction.
Warm `trained` `2:0.01:5`: all samples [205.42763650533743, 205.32005800772458, 196.71522553963587]; median 205.32, range 196.715–205.428, outliers 0. No sample was discarded.
Warm `pod` `2:0.01:5`: all samples [235.02510927175172, 234.86869784491137, 233.18896136409603]; median 234.869, range 233.189–235.025, outliers 0. No sample was discarded.
Warm `bubble` `2:0.01:5`: all samples [211.39593072305433, 210.73621691809967, 208.22810120717622]; median 210.736, range 208.228–211.396, outliers 0. No sample was discarded.
Warm `poly` `2:0.01:5`: all samples [211.73107263445854, 211.23798567894846, 209.22140899905935]; median 211.238, range 209.221–211.731, outliers 0. No sample was discarded.
Warm `natural` `2:0.04:5`: all samples [74.64586204686202, 74.60499886795878, 74.66434329398908]; median 74.6459, range 74.605–74.6643, outliers 0. No sample was discarded.

### cyr2half9536: Exact frozen trained Re95 full half-step trajectory; budget-staged qualification: completed, retained and half-step qualified

GPU: `NVIDIA A100 80GB PCIe, GPU-e2c95937-bb0e-947d-02fc-290362a2286b`; source `1b63b6aae0446b3b74186985837b2afc2b2f2ca7`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| trained / 2:0.01:5 / cold / 1.6 | ok | 0.058931% / 0.72483% / 0.021611% / 0.099881% | True | 0.099195% / 0.20398% | 30619.7 / 31769.9; 6238.72 | 19.909% / 61.419% | 1955.42 | 244.427 / 236.046 |

Trained `2:0.01:5` repetition 0: whole/developed learned coordinate fraction 19.909%/20.638%; wake learned coordinate fraction 61.419%/62.059%; wake area coverage 99.031%/99.64%. Wake denominators include native fine leaves at every level.
Its sampled median learned share of nonmean field energy on trained leaves is 50.378%. This excludes native wake leaves and is not a whole-wake energy fraction.

### cyr2phalf9537: Exact frozen POD Re95 half-step, limited to remaining reservation; incomplete results cannot qualify: TIMEOUT, retained partial trajectory, unqualified

GPU: `NVIDIA A100 80GB PCIe, GPU-7e4a47f7-94ae-5071-1329-bd1dd16a77be`; source `35204c179af7461cf7daf9d888d2bc9963822c53`.

| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |
|---|---|---|---|---|---|---|---:|---|
| pod / 2:0.01:5 / cold / 0.8 | interrupted | — / — / — / — | False | — / — | — / —; — | — / — | — | — / — |

Failure `pod_tol0.01_rep0`: `incomplete invocation`; last observed time 6.
Last retained checkpoint sample; stdout may advance further. Incomplete trajectory is never force-qualified.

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

| Reynolds / method / check | Both force screens | Largest stationary change | Largest literal-period change | Actual pressure residual / requested tolerance | Exact configuration/source match | Qualified |
|---|---|---:|---:|---|---|---|
| 100.0 / natural / half | True | 0.007393% | 0.0073673% | 6.0044e-14 / — | True | True |
| 100.0 / natural / half | True | 0.007393% | 0.0073673% | 6.0044e-14 / — | True | True |
| 100.0 / natural / half | True | 0.007393% | 0.0073673% | 6.0044e-14 / — | True | True |
| 100.0 / natural / half | True | 0.007393% | 0.0073673% | 6.0044e-14 / — | True | True |
| 100.0 / natural / half | True | 0.007393% | 0.0073673% | 6.0044e-14 / — | True | True |
| 100.0 / natural / half | True | 0.007393% | 0.0073673% | 6.0044e-14 / — | True | True |
| 100.0 / natural / tight_cg | True | 1.4952e-11% | 1.1408e-10% | 9.99995e-11 / 1e-10 | True | True |
| 100.0 / natural / tight_cg | True | 1.12e-11% | 1.7195e-11% | 9.99995e-11 / 1e-10 | True | True |
| 100.0 / natural / tight_cg | True | 1.1553e-11% | 4.3329e-11% | 9.99995e-11 / 1e-10 | True | True |
| 100.0 / natural / tight_cg | True | 1.1446e-11% | 1.0034e-10% | 9.99995e-11 / 1e-10 | True | True |
| 100.0 / natural / tight_cg | True | 3.6267e-11% | 6.5104e-11% | 9.99995e-11 / 1e-10 | True | True |
| 100.0 / natural / tight_cg | True | 2.2429e-11% | 6.24e-11% | 9.99995e-11 / 1e-10 | True | True |
| 100.0 / trained / half | True | 0.0039431% | 0.0039123% | 6.573e-14 / — | True | True |
| 100.0 / trained / half | True | 0.0039431% | 0.0039123% | 6.573e-14 / — | True | True |
| 100.0 / trained / half | True | 0.0039431% | 0.0039123% | 6.573e-14 / — | True | True |
| 100.0 / trained / half | True | 0.0039431% | 0.0039123% | 6.573e-14 / — | True | True |
| 100.0 / trained / half | True | 0.0039431% | 0.0039123% | 6.573e-14 / — | True | True |
| 100.0 / trained / tight_cg | True | 2.4533e-11% | 3.235e-11% | 1e-10 / 1e-10 | True | True |
| 100.0 / trained / tight_cg | True | 3.2644e-11% | 3.0437e-11% | 1e-10 / 1e-10 | True | True |
| 100.0 / trained / tight_cg | True | 1.817e-11% | 5.2819e-11% | 1e-10 / 1e-10 | True | True |
| 100.0 / trained / tight_cg | True | 3.5513e-11% | 1.959e-10% | 1e-10 / 1e-10 | True | True |
| 100.0 / trained / tight_cg | True | 2.3303e-11% | 1.5009e-10% | 1e-10 / 1e-10 | True | True |
| 100.0 / pod / half | True | 0.0009693% | 0.0012244% | 6.5184e-14 / — | True | True |
| 100.0 / pod / half | True | 0.0009693% | 0.0012244% | 6.5184e-14 / — | True | True |
| 100.0 / pod / half | True | 0.0009693% | 0.0012244% | 6.5184e-14 / — | True | True |
| 100.0 / pod / half | True | 0.0009693% | 0.0012244% | 6.5184e-14 / — | True | True |
| 100.0 / pod / half | True | 0.0009693% | 0.0012244% | 6.5184e-14 / — | True | True |
| 100.0 / pod / tight_cg | True | 2.3081e-11% | 9.3867e-11% | 1e-10 / 1e-10 | True | True |
| 100.0 / pod / tight_cg | True | 1.4379e-11% | 2.4019e-11% | 1e-10 / 1e-10 | True | True |
| 100.0 / pod / tight_cg | True | 1.1839e-11% | 2.1039e-11% | 1e-10 / 1e-10 | True | True |
| 100.0 / pod / tight_cg | True | 1.1973e-11% | 2.1591e-11% | 1e-10 / 1e-10 | True | True |
| 100.0 / pod / tight_cg | True | 1.5173e-11% | 2.9665e-11% | 1e-10 / 1e-10 | True | True |
| 95.0 / trained / half | True | 0.0025035% | 0.0024863% | 6.67266e-14 / — | True | True |
| 95.0 / trained / half | True | 0.0025035% | 0.0024863% | 6.67266e-14 / — | True | True |
| 95.0 / trained / half | True | 0.0025035% | 0.0024863% | 6.67266e-14 / — | True | True |
| 95.0 / trained / half | True | 0.0025035% | 0.0024863% | 6.67266e-14 / — | True | True |
| 95.0 / pod / half | False | — | — | — / — | True | False |
| 95.0 / pod / half | False | — | — | — / — | True | False |
| 95.0 / pod / half | False | — | — | — / — | True | False |
| 95.0 / pod / half | False | — | — | — / — | True | False |
No learned-leaf win is established under the declared qualification and comparison criteria. Re100: bubble lacks numerical checks; poly lacks numerical checks. Re100 trained/pod evolved count 0.995719, warm whole-run time 0.706911; matched qualification True. Re100 trained/bubble evolved count 0.973074, warm whole-run time 0.803371; matched qualification False. Re100 trained/natural evolved count 1.10859, warm whole-run time 1.84602; matched qualification True. Re95: trained lacks numerical checks; pod lacks numerical checks; bubble lacks numerical checks; poly lacks joint force screens, numerical checks; natural lacks joint force screens, numerical checks. Re95 trained/pod evolved count 0.992674, warm whole-run time 0.874191; matched qualification False. Re95 trained/bubble evolved count 0.968527, warm whole-run time 0.974299; matched qualification False. Re95 trained/natural evolved count 1.09521, warm whole-run time 2.75059; matched qualification False.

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

Charged allocation plus conservative local tests: 70.0594 GPU-hours of 70, snapshot 2026-12-09T16:17:52.506725+00:00. Every allocation is listed; pending reservations are not reported as spent compute.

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
| cyr2main28 / 8032146 | COMPLETED | 12041 | `f09d2f28526d4089c64a0147dceaba416bbbad2c` |
| cyr2fine29 / 8032264 | COMPLETED | 10588 | `4f52dffbd03e3ebdedc4c3b80bbbd260cd3f95d9` |
| cyr2nat30 / 8032429 | COMPLETED | 4421 | `cf238b9ca1e35454d4dd0c0784b69e232eae80ee` |
| cyr2front31 / 8033522 | COMPLETED | 17364 | `c726a0f4f981c2d73969caed17bbb439fb06b914` |
| cyr2tcheck32 / 8041137 | COMPLETED | 8115 | `4b096a0f9ea60d75b23b3be76f946af9565030ec` |
| cyr2pcheck33 / 8059686 | COMPLETED | 13485 | `fb210e71570a92db2a46dfb0941fefd665712a55` |
| cyr2rep10034 / 8067875 | COMPLETED | 29287 | `e78fd67c1ba6a3e4954f4208d7e0e4d8b460389b` |
| cyr2rep9535 / 8067946 | COMPLETED | 30471 | `d272680fff5b630eeb9592e0b44327a005b30a88` |
| cyr2half9536 / 8117088 | COMPLETED | 1985 | `1b63b6aae0446b3b74186985837b2afc2b2f2ca7` |
| cyr2phalf9537 / 8160492 | TIMEOUT | 2417 | `35204c179af7461cf7daf9d888d2bc9963822c53` |

**Budget-control failure:** the unchanged conservative charge exceeds the owner ceiling by 214 seconds. The final POD allocation requested 35 minutes but ran 2417 seconds. The observed cluster settings allow 5 minutes of overtime and 30 seconds of shutdown time. I treated the request as a hard cutoff and did not enforce an independent cumulative cutoff. No further GPU work will run. The owned submission guard now reserves 390 seconds per live/new job, including an extra margin; it would have rejected this reservation. [Exact accounting](evidence/r2-budget-overrun.json), [Slurm overtime policy](https://slurm.schedmd.com/slurm.conf.html#OPT_OverTimeLimit).


Prospective held-out inventory: 44 distinct physical settings, 7 attempted and 37 without a retained attempt. A complete cold-plus-warm invocation also covers its identical single-run physical setting. Failed attempts remain failures.

Registered settings without a retained attempt have no measured force or cost and support no conclusion.

| Unexecuted Re95 method | Threshold/specification | Step factor | Variant |
|---|---|---:|---|
| trained | 0.05 | 3.2 | primary_or_ladder |
| trained | 0.03 | 3.2 | primary_or_ladder |
| trained | 0.003 | 3.2 | primary_or_ladder |
| trained | 0.025 | 3.2 | primary_or_ladder |
| trained | 0.02 | 3.2 | primary_or_ladder |
| trained | 0.015 | 3.2 | primary_or_ladder |
| trained | 0.01 | 3.2 | tight_cg |
| pod | 0.05 | 3.2 | primary_or_ladder |
| pod | 0.03 | 3.2 | primary_or_ladder |
| pod | 0.01 | 3.2 | primary_or_ladder |
| pod | 0.003 | 3.2 | primary_or_ladder |
| pod | 0.025 | 3.2 | primary_or_ladder |
| pod | 0.02 | 3.2 | primary_or_ladder |
| pod | 0.015 | 3.2 | primary_or_ladder |
| pod | 0.02 | 1.6 | primary_or_ladder |
| pod | 0.015 | 1.6 | primary_or_ladder |
| pod | 0.01 | 1.6 | tight_cg |
| bubble | 0.05 | 1.6 | primary_or_ladder |
| bubble | 0.03 | 1.6 | primary_or_ladder |
| bubble | 0.003 | 1.6 | primary_or_ladder |
| bubble | 0.025 | 1.6 | primary_or_ladder |
| bubble | 0.02 | 1.6 | primary_or_ladder |
| bubble | 0.015 | 1.6 | primary_or_ladder |
| bubble | 0.01 | 0.8 | half |
| bubble | 0.01 | 1.6 | tight_cg |
| poly | 0.05 | 1.6 | primary_or_ladder |
| poly | 0.03 | 1.6 | primary_or_ladder |
| poly | 0.003 | 1.6 | primary_or_ladder |
| poly | 0.04 | 1.6 | primary_or_ladder |
| poly | 0.01 | 0.8 | half |
| poly | 0.01 | 1.6 | tight_cg |
| natural | 2:0.05:5 | 1.6 | primary_or_ladder |
| natural | 2:0.03:5 | 1.6 | primary_or_ladder |
| natural | 2:0.01:5 | 1.6 | primary_or_ladder |
| natural | 2:0.003:5 | 1.6 | primary_or_ladder |
| natural | 2:0.04:5 | 0.8 | half |
| natural | 2:0.04:5 | 1.6 | tight_cg |

## Glossary

Reynolds number (Re): inertia relative to viscosity. DFG: the published cylinder benchmark. Drag/lift (CD_max/CL_max): peak force along/across the channel. Strouhal (St): dimensionless shedding frequency. Pressure difference (dp): front-minus-back cylinder probe pressure at half a shedding period. Cycle/period: one complete vortex-shedding oscillation. Literal period: the last complete developed interval. Stationarity: small changes between successive cycles. Period spread: range of cycle lengths divided by their mean. Cycle-amplitude spread: largest range divided by mean magnitude among per-cycle peak drag, peak lift and midperiod pressure. Relative error: difference divided by reference magnitude. Absolute error: difference without division.

Leaf: one active rectangle of the quadtree. Rank: the number of active reduced coordinates. A setting p:t:L gives native polynomial degree, representation threshold and maximum tree level; the released setting adds Mach number. Modal count q is one greater than polynomial degree. Native/polynomial: directly evolved polynomial velocity coefficients. Decoder/encoder: learned maps from/to coordinates. Nested: the runtime supports several active coordinate counts; the selected model can use a single rank, and inactive entries are zero. POD: optimal linear modes from the same donors. Bubble: the full untrained admissible field control. Poly: polynomial leaves through the common replacement engine. Natural: the optimized native-polynomial implementation. Fixed coordinates: evolved pressure-compatible directions imposed analytically. Gate: measured representation acceptance threshold. Pattern/subface: which interfaces meet finer cells and the resulting partial faces. Tangent: derivative of the decoded field with respect to coordinates. Its condition measures unequal stretching. Nonlinearity/additivity defect: failure of decoded sums to equal sums of decoded fields. Linear skip: the decoder’s stored linear map from coordinates to its learned field. Nonlinear residual: the additional network branch. Field norm: volume-weighted magnitude; overlapping decoder components have a cross term in their energy.

Quadrature: approximating an integral by weighted point values; its order sets the integration rule. Step factor: multiplier on the computed stability step bound. Frame: field-change directions associated with the current coordinates. Gram matrix: inner products between those directions. Geometric mean: averaging positive values on a logarithmic scale. DG/LDG: weak face-coupled transport/diffusion discretizations. Weak form: integrated equations tested against basis functions. Projection/Poisson: pressure correction enforcing discrete divergence. Solenoidal/kernel: divergence-free fields or fields annihilated by a specified operator. Brinkman damping: friction representing the immersed solid. Mask/inset: the smoothed solid indicator and its inward shift. BDF/Adams–Bashforth: implicit/explicit multistep time formulas. CG/LU: iterative/direct sparse linear solves. Hyper-reduction: evaluating equations with fewer field samples.

Residual: remaining imbalance in the discrete equations. Tolerance: the requested relative linear-solve residual; direct LU has no iterative tolerance. Galerkin: projecting equations onto chosen basis functions. Normalization: dividing out field amplitude during fitting. Shedding: repeated release of vortices from the cylinder. Body-fitted: a mesh following the cylinder boundary. FE: finite elements, fields represented by mesh basis functions. Mach: maximum inflow speed divided by the artificial sound speed in the released compressible solver. PCIe: the accelerator-to-host interconnect type. Double precision: the arithmetic used in every accepted GPU run.

Evolved unknowns: all active time-updated coefficients, with physical-time mean. Pressure, weights, modes, reconstructed fields, padding and history arrays are auxiliary storage. Learned full/wake fraction: trained coordinates divided by all evolved coordinates in the full domain/interior wake; area coverage is a different measure. Cold/warm: first compiled solve/fresh complete repetition after compilation. Whole/developed: costs with startup/within the final developed window. A100: the cluster GPU. CPU: the host processor. Outlier: a timing flagged by the retained robust MAD rule; none are removed. MAD: median absolute deviation. Donor/validation/held out: fitting flow/configuration-selection flow/frozen generalization flow. MSE: mean squared reconstruction error. p99: the ninety-ninth percentile. Qualification: the declared force, stationarity and numerical checks. SHA256/commit: content hash/archived source revision.
