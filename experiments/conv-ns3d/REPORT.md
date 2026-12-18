# Harder Navier–Stokes family · convergence and accuracy-matched cost

On 16 new cases at five evolved output times, the model was faster in every comparison. The median-matched range was **1.492–4.741×** and the worst-matched range was **2.567–10.701×** across all settings. At every 0.01 on $128^3$, **the classical solver was faster for every median match** (0.376–0.593×). Worst matching on that grid gave 0.866–1.172×. The original spectral-tail check leaves these ratios provisional. The separate post-data check against a finer reference passed for every matched output mesh. The estimates use the frozen primary scores and include decoding and spectral mesh transfers.

For the accurate width-128 head on $128^3$ at spacing 0.04, speedups were 2.411 [1.154, 3.871]× at the median and 4.697 [4.247, 6.443]× at the worst case. At spacing 0.01, the same model took 60.84 ms. The median match took 28.47 ms, giving 0.468 [0.292, 0.584]×. The worst match took 52.72 ms, giving 0.866 [0.866, 1.198]×. The worst-match interval includes parity.

The [accepted smoother-family report](REPORT-v1.md) is unchanged. All amendment labels in this report refer to the [v2 design](DESIGN-v2.md). A1 corrected the inventory, A1b documented an implementation fix without changing the rules, and A2 and A3 added post-data checks. The [full match tables](v2/MATCHES.md) give every interval, solver choice, time and error. The [control tables](v2/CONTROL.md) give the published and repeated ratios.

![Accurate head speedups with case-bootstrap intervals](v2/matched.svg)

## Published control and new comparison

All 96 archived seed-zero matches reproduced, with maximum ratio difference 0. The replay of 6,144 trajectories differed in error by at most 2.99e-15. For the printed settings at the output times, median-matched speedups were 2.256–8.840× in published E1 and 2.224–6.643× in our native-grid repeat. Worst-case-matched speedups were 3.452–12.313× in E1 and 3.049–9.692× in the repeat. Hardware and block composition differ. This first replay timed the published winners at their native resolutions. It verifies the historical calculation without treating a repeat on another GPU as a new selection.

The fresh experiment uses seed 2026121703 after replay of public seed 2026111151. Each mesh gets one GPU allocation. Both paths start with the same device field and viscosity and finish with synchronized fields on that mesh. Timed work includes the classical input restriction or padding, solve and output interpolation. The model locates the frame, fits the code, evolves it and decodes the requested fields. This device-resident comparison excludes host transfers. The separate cost ladders below include them.

All 7 v2 jobs ran on node `pax010`, each with its own H200 during its allocation. The three held-out timing jobs overlapped one another and, at different times, `dev_1`, `fine_1`, and `verify_1`. Each speedup compares timings from the same job. In each held-out panel, drift checks compared timings during and after the first group with its warm baseline. The ratios spanned 0.942–1.003, with at most 2 slow calls per panel. We cannot rule out co-tenancy on the node as a source of timing noise.

We score $e=\max_{0<t\leq T}\|u(t)-u_*(t)\|_2/\|u_*(0)\|_2$. The horizon is 0.2. Initial time is returned and excluded from the maximum. For each statistic, the winner is the fastest stable solver at or below the model error. Every candidate is timed. Fixed-grid steps must reach every requested instant exactly. A nonfinite value, a failed score or linear solve, or any error above unity disqualifies a candidate.

The intervals are paired case-bootstrap percentiles (2,000 draws, seed 20261211). The eight timed cases and the other eight cases are resampled separately. Every draw repeats the accuracy match and speed selection with the full-cohort stability filter. Ratios above unity favour the model. For 2 worst matches at width 192 on grids 96, 128, 506 draws lacked a match. Their intervals condition on finding one.

### Ranges across all settings

Each cell gives the observed range and the number of model wins. Ranges describe variation across configurations. Confidence intervals are reported per configuration. All entries are provisional by the primary tail test and verified by A2. The spectral menu and the expanded menu gave identical winners and bootstrap results.

| Grid | Output spacing | Median match · wins | Worst match · wins | Stable / menu | Slow calls / total |
| --- | --- | --- | --- | --- | --- |
| 64 | 0.04 | 2.481–4.741× · 8/8 | 4.001–10.497× · 8/8 | 303/456 | 2/33408 |
| 64 | 0.01 | 0.950–1.586× · 7/8 | 2.109–3.710× · 8/8 | 218/261 | 1/19368 |
| 96 | 0.04 | 2.361–3.973× · 8/8 | 4.144–10.701× · 8/8 | 303/456 | 1/33408 |
| 96 | 0.01 | 0.643–0.925× · 0/8 | 1.298–2.033× · 8/8 | 218/261 | 0/19368 |
| 128 | 0.04 | 1.492–2.788× · 8/8 | 2.567–6.662× · 8/8 | 303/456 | 0/33408 |
| 128 | 0.01 | 0.376–0.593× · 0/8 | 0.866–1.172× · 5/8 | 218/261 | 0/19368 |

Across meshes, dense median matches gave 0.376–1.586× and dense worst matches gave 0.866–3.710×. The subset corresponding to E1’s printed rows gave worst matches of 2.567–10.701× at spacing 0.04 and 0.866–3.710× at spacing 0.01, using only exact supported cadences. The all-settings dense comparison includes explicitly registered longer runs for ten-step heads. Some longer settings coincide with another head’s accurate configuration. Counts refer to settings and can include duplicates. Each time is the pooled median of nine repetitions on each timed case. The methods ran in randomized order within memory-limited groups. The stability checks sampled the first group. They cannot rule out timing drift in later groups.

### Why the comparison changes

Returning more fields adds decode work. The error target also changes because the denser scoring grid can expose errors missed at the output instants. For the accurate width-128 head on $128^3$, median error rises from 0.00122 to 0.00639. A cheaper solver can then meet the target. Changing cadence therefore affects both sides of the ratio.

## Reference checks and scope

Family B consists of two periodic vortices with random location, spacing, strength and viscosity. We use the published centred POD banks and nonlinear heads. The development study uses 8 cases from seed 2026111112. The new comparison uses the separate sample above. No sealed source cohort was opened.

The primary dealiased Fourier reference used $256^3$ and 3200 steps against 1600. The maximum outer-band relative norm was 4.6e-05 on development and 6.76e-05 on the new sample, above the registered $10^{-5}$ cutoff. This affected 2 development cases and up to 4 fresh cases. A2 repeated the check at $384^3$ with twice the step counts. Each numbered column gives the largest change from the primary reference to the refined one projected on that output grid.

| Sample | Primary halving | A2 halving | A2 tail | Equal-step space gap | 32 | 64 | 96 | 128 | 256 | Head change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Development | 5.8e-06 | 1.45e-06 | 4.01e-07 | 4.95e-06 | 1.05e-06 | 1.38e-06 | 1.44e-06 | 1.45e-06 | 5.1e-06 | 1.72e-07 |
| Fresh | 4.3e-06 | 1.08e-06 | 1.67e-06 | 1.23e-05 | 8.48e-07 | 1.05e-06 | 1.08e-06 | 1.08e-06 | 1.24e-05 | 1.63e-07 |

The fresh $256^3$ projection remains above the threshold. It was not a matched output grid. All fresh comparisons use sizes through $128^3$. The refined tail, step change and relevant projection change were each below the cutoff and one percent of each model error. The independent width-128 replay recovered primary scores within 1.45e-16.

## Development results

Log–log slopes use case medians, paired percentile intervals and the registered common population. A2 and A3 are post-data sensitivities. The full-order and model comparisons use the same initial-norm denominator.

### Q1 · Spatial and temporal convergence

CN/AB2 time order was 2.053 [2.046, 4.132] with an unstable coarse step. The post-data stable-range estimate was 2.012 [2.011, 2.027]. FD-CG gave spatial order 1.992 [1.721, 2.050] and time order 2.263 [2.209, 3.003].

The spatial comparison holds time fixed at 1600 steps. We retain the missing Fourier modes in the error after prolongation. The trend is reported against the largest retained per-axis mode without a spatial power fit. The finest rows are provisional as a continuum comparison because of the primary tail miss.

| Grid | Mode | Median error | Interval | Worst error |
| --- | --- | --- | --- | --- |
| 32 | 10 | 0.0905 | 0.0589, 0.14 | 0.167 |
| 40 | 13 | 0.045 | 0.0262, 0.0784 | 0.0977 |
| 48 | 15 | 0.0283 | 0.0155, 0.0555 | 0.0715 |
| 64 | 21 | 0.00755 | 0.00347, 0.0219 | 0.0306 |
| 80 | 26 | 0.00272 | 0.00112, 0.0106 | 0.0157 |
| 96 | 31 | 0.00102 | 0.000384, 0.00519 | 0.00808 |
| 128 | 42 | 0.000122 | 4.4e-05, 0.00112 | 0.00186 |
| 192 | 63 | 2.32e-06 | 9.05e-07, 6.14e-05 | 0.000107 |

| Integrator | Steps | Valid cases | Median error | Worst error | Used |
| --- | --- | --- | --- | --- | --- |
| CN/AB2 | 20 | 1 | 1.35e+63 | 1.35e+63 | no |
| CN/AB2 | 40 | 8 | 0.00526 | 1.33e+14 | yes |
| CN/AB2 | 80 | 8 | 0.00119 | 0.0034 | yes |
| CN/AB2 | 160 | 8 | 0.000294 | 0.000823 | yes |
| CN/AB2 | 320 | 8 | 7.3e-05 | 0.000203 | yes |
| FD-CG | 20 | 8 | 0.0274 | 0.362 | yes |
| FD-CG | 40 | 8 | 0.00499 | 0.021 | yes |
| FD-CG | 80 | 8 | 0.00119 | 0.00471 | yes |
| FD-CG | 160 | 8 | 0.000291 | 0.00114 | no |

CN/AB2 at the native grid had reference step-halving change 1.54e-06. FD-CG had 1.35e-05. The former retained 40, 80, 160, 320 steps in the original rule. The worst error at the coarsest retained step was 1.33e+14. A2 restricts the fit to 80, 160, 320 steps. The full registered estimate is descriptive because a finite but divergent run passed the reference-only criterion.

#### Coarse and native comparisons

Median errors on the common grid include the transforms at input and output. Parentheses count valid cases. Values above unity indicate divergence. The spatial FD-CG row uses the fine reference and the last step count.

| Scheme | Solver grid | 20 | 40 | 80 | 160 |
| --- | --- | --- | --- | --- | --- |
| CN/AB2 | 32 | 0.0951 (8) | 0.0911 (8) | 0.0906 (8) | 0.0905 (8) |
| CN/AB2 | 48 | 0.117 (6) | 0.0286 (8) | 0.0283 (8) | 0.0283 (8) |
| CN/AB2 | 64 | 3.85e+56 (2) | 0.00751 (7) | 0.00757 (8) | 0.00751 (8) |
| RK4 | 32 | 0.0905 (8) | 0.0905 (8) | 0.0905 (8) | 0.0905 (8) |
| RK4 | 48 | 0.0283 (8) | 0.0283 (8) | 0.0283 (8) | 0.0283 (8) |
| RK4 | 64 | 0.00751 (8) | 0.0075 (8) | 0.0075 (8) | 0.0075 (8) |
| FD-CG | 32 | — | — | — | 0.217 (8) |
| FD-CG | 48 | — | — | — | 0.101 (8) |
| FD-CG | 64 | — | — | — | 0.0564 (8) |
| FD-CG | 96 | — | — | — | 0.0244 (8) |

### Q2 · Output mesh

Output error was flat by the registered band. The slope against $1/N$ was -0.0472 [-0.0485, -0.0400] (provisional under the primary tail test) and -0.0472 [-0.0485, -0.0400] with the finer A2 reference. The A2 median was 0.00646 on the finest grid.

The input, operator, and 40-step width-128 head stay fixed while the same fields are sampled on new meshes. The flatness band is $[-0.1,0.1]$. Projection to the coarsest output removes part of the error.

| Grid | Primary median · provisional | A2 median | A2 worst |
| --- | --- | --- | --- |
| 32 | 0.00579 | 0.00579 | 0.00939 |
| 64 | 0.00646 | 0.00646 | 0.0103 |
| 128 | 0.00646 | 0.00646 | 0.0103 |
| 256 | 0.00646 | 0.00646 | 0.0103 |

### Q3 · Model time order

The original tight solves left no complete time ladders. A2 production estimates span 1.885–2.005. At width 128 the A2 production order was 1.885 [1.815, 1.886].

The production head takes three fixed Gauss–Newton sweeps per step. Tight and control solve the same residual to 1e-09 and 1e-10 normalized stationarity. The initial LM rule failed on 182 development trajectories across the time and quadrature ladders. A2 widened the cost roundoff band only for tiny updates halving an already small gradient. This used 12,546 repairs and left 4 failures. The stationarity thresholds were unchanged.

At common evolved instants, $d$ measures the distance to the half-step rollout. The qualification test is $\tilde d\ge10\max(\tilde s_{\rm coarse},\tilde s_{\rm fine})$ for distances $s$ to tighter solves. At 20, 40, 80, 160, 320 steps the bootstrap repeats qualification at both endpoints. Each line below is post-data A2.

| Width | Level | Cases | Median distances | Thresholds | Pairs used | Order [95%] | Short draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | prod | 8 | 0.000686, 0.000162, 3.96e-05, 1.19e-05 | 1.24e-07, 8e-09, 6.09e-10, 3.83e-11 | 4/4 | 1.959 [1.800, 2.003] | 0 |
| 64 | tight | 8 | 0.000686, 0.000162, 3.96e-05, 1.19e-05 | 9.48e-11, 9.15e-11, 3.44e-11, 1.38e-11 | 4/4 | 1.959 [1.800, 2.003] | 0 |
| 96 | prod | 8 | 0.000541, 0.000125, 3.01e-05, 8.48e-06 | 3.65e-07, 2.63e-08, 1.7e-09, 1.03e-10 | 4/4 | 2.005 [1.738, 2.049] | 0 |
| 96 | tight | 8 | 0.000541, 0.000125, 3.01e-05, 8.48e-06 | 8.2e-11, 9.4e-11, 9.4e-11, 3.76e-11 | 4/4 | 2.005 [1.738, 2.049] | 0 |
| 128 | prod | 8 | 0.000571, 0.000144, 3.87e-05, 1.14e-05 | 1.45e-06, 1.55e-07, 1.27e-08, 8.71e-10 | 4/4 | 1.885 [1.815, 1.886] | 0 |
| 128 | tight | 6 | 0.000589, 0.000148, 4.03e-05, 1.2e-05 | 9.1e-11, 9.28e-11, 9.28e-11, 5.27e-11 | 4/4 | 1.873 [1.791, 1.963] | 0 |
| 192 | prod | 8 | 0.000683, 0.000173, 4.61e-05, 1.32e-05 | 2.35e-07, 2.82e-08, 3.09e-09, 2.35e-10 | 4/4 | 1.899 [1.868, 1.989] | 0 |
| 192 | tight | 6 | 0.000627, 0.000154, 3.96e-05, 1.08e-05 | 3.18e-11, 3.18e-11, 2.74e-11, 1.01e-11 | 4/4 | 1.953 [1.930, 1.996] | 0 |

### Q4 · Width floor

The original width fit was unavailable. The A2 tight width slope was -0.632 [-0.709, -0.609] on 6 complete cases. Median error fell from 0.0088 to 0.00434.

The A2 production slope was -0.632 [-0.709, -0.609]. All median changes and solver shares were below one percent. Each width uses its own frozen head and tests. The effect combines width with those choices.

| Width | Production error | Tight error | Worst tight | Step change | Solver share |
| --- | --- | --- | --- | --- | --- |
| 64 | 0.0088 | 0.0088 | 0.014 | 0.000109 | 1.7e-10 |
| 96 | 0.00724 | 0.00724 | 0.0117 | 0.000138 | 9.73e-11 |
| 128 | 0.00632 | 0.00632 | 0.0102 | 0.000589 | 1.34e-10 |
| 192 | 0.00434 | 0.00434 | 0.00716 | 4.6e-05 | 1.16e-10 |

### Q5 · Query cost

Against grid points the model exponent was 0.542 [0.536, 0.545], with evolution -0.00041 [-0.00083, -0.00025] and decode 0.855 [0.852, 0.862]. The stable-case A3 CN/AB2 exponent was 0.834 [0.821, 0.838]. Against steps, evolution gave 0.981 [0.978, 0.983] and A3 CN/AB2 gave 0.646 [0.601, 0.684].

This single-device host-to-host ladder returns six fields. Grid fits use $n=N^3$ for $N$ of 32, 64, 128, 256. The full solver uses 160 steps and native inputs. The model uses 40 steps and fixed input size 64. The step fits use 20, 40, 80, 160 steps. Stage medians need not sum to the query median. Initial reference flags for model costs cleared under A2.

| Axis | Path | Median ms in order | Exponent [95%] | Slow | Drift | Status |
| --- | --- | --- | --- | --- | --- | --- |
| points | head query | 21.270, 28.306, 95.481, 606.152 | 0.54175 [0.53597, 0.54456] | 0 | 1.017 | A2 checked |
| points | head input | 2.435, 2.402, 2.474, 2.482 | 0.00416 [-0.01515, 0.01180] | 5 | 1.081 | A2 checked |
| points | head evolve | 15.681, 15.571, 15.557, 15.641 | -0.00041 [-0.00083, -0.00025] | 0 | 1.009 | A2 checked |
| points | head decode | 3.083, 10.180, 77.360, 588.019 | 0.85509 [0.85210, 0.86211] | 0 | 1.028 | A2 checked |
| points | cn query | 15.054, 48.202, 338.233, 2545.293 | 0.83385 [0.82692, 0.83734] | 0 | 1.008 | provisional · failures |
| steps | head query | 20.748, 28.306, 43.633, 74.195 | 0.61395 [0.60597, 0.62909] | 0 | 1.017 | A2 checked |
| steps | head input | 2.494, 2.402, 2.517, 2.511 | 0.00970 [-0.03694, 0.03737] | 6 | 1.169 | descriptive · drift |
| steps | head evolve | 7.970, 15.571, 30.705, 61.319 | 0.98107 [0.97797, 0.98255] | 0 | 1.024 | A2 checked |
| steps | head decode | 10.172, 10.180, 10.268, 10.245 | 0.00433 [0.00125, 0.01232] | 0 | 1.008 | A2 checked |
| steps | cn query | 14.954, 19.810, 29.005, 48.202 | 0.56157 [0.53684, 0.58376] | 0 | 1.016 | provisional · failures |

CN/AB2 returned 2 unstable or unverified case-size combinations in the grid fit and 10 in the step fit. These raw timings describe attempted solves. A3 uses only cases passing every returned-field and reference check across the indicated ladder.

| A3 axis | Values | Cases | Median ms | Exponent [95%] |
| --- | --- | --- | --- | --- |
| Points | 32768, 262144, 2097152, 16777216 | 6 | 15.054, 48.126, 338.233, 2545.293 | 0.834 [0.821, 0.838] |
| Steps | 40, 80, 160 | 6 | 19.648, 28.969, 48.126 | 0.646 [0.601, 0.684] |

### Q6 · Off-mesh quadrature

The finite-range quadrature slope was -2.487 [-3.351, -2.166] on 3 complete cases. The A2 estimate was -2.736 [-3.089, -2.251] on 8 cases.

We changed the preassembled advection tensor by sampling the trigonometric bank and curl at shifted nodes. The finest rule agreed with the stored tensor to relative 1.19e-15. Distances use $m=p^3$ and compare with $p=72$. This measures offline quadrature accuracy over a finite range. No online quadrature speed claim follows.

| Side p | Points m | Primary distance | A2 distance | A2 worst |
| --- | --- | --- | --- | --- |
| 20 | 8000 | 0.0355 | 0.0581 | 0.088 |
| 24 | 13824 | 0.0165 | 0.0309 | 0.0701 |
| 28 | 21952 | 0.00825 | 0.00997 | 0.0259 |
| 32 | 32768 | 0.00309 | 0.00494 | 0.0184 |
| 40 | 64000 | 0.00102 | 0.00099 | 0.00328 |
| 48 | 110592 | 0.000149 | 0.000131 | 0.00063 |
| 56 | 175616 | 1.01e-05 | 8.97e-06 | 0.000122 |

## Verification, failures and accounting

7 H200 jobs, 48,805 GPU-seconds (13.5569 GPU-hours). The jobs reloaded 8,392 saved coefficient trajectories, rebuilt translations and fields independently in Fourier space, and reproduced the scores and fields within 2.98e-14. All 244 pairs of real negative controls failed the agreement test as required. Minimum discrepancies were 1.24 for case swaps and 0.729 for shifted times.

Development full-order scores included 6 nonfinite results, 10 independent norm disagreements on divergent fields, and 6 further errors above unity. The full-order timing fits retain attempted calls as marked. The matched comparisons exclude invalid candidates before selection. The older identifier check treated RK4 as a head because both names began with the same letter. The replay passed the stricter check. We corrected validation and selection before opening fresh cases. The separate iterative FD-CG comparator was missing from the initial inventory. A1 registered it before production. No primary number was replaced, no configuration was retuned, and no v1 finding was retracted.

All runs used the Tufts GPU partition, one H200 per allocation, JAX GPU backend, double precision and highest matmul precision. Input and output hashes, exact configuration, software revision, GPU UUID, Slurm receipts, raw timings and coefficients are in [the job archives](v2/runs/). The checksum-verified directories were removed from the cluster.

| Attempt | Job | Seed | Commit | Seconds | Trajectories | Max replay | Swap | Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| replay_1 | 8424523 | 2026111151 | b749aacb3e | 7448 | 6144 | 1.42e-14 | 1.38 | 0.729 |
| dev_1 | 8432768 | 2026111112 | fe820bdd01 | 2327 | 856 | 2.72e-14 | 1.24 | 0.87 |
| pair64_1 | 8432769 | 2026121703 | fe820bdd01 | 8959 | 256 | 1.19e-14 | 1.33 | 0.737 |
| pair96_1 | 8432770 | 2026121703 | fe820bdd01 | 9118 | 256 | 1.17e-14 | 1.33 | 0.736 |
| pair128_1 | 8432778 | 2026121703 | fe820bdd01 | 9473 | 256 | 1.08e-14 | 1.33 | 0.738 |
| fine_1 | 8436002 | 2026111112 | f446466cd6 | 3956 | 592 | 2.98e-14 | 1.24 | 0.87 |
| verify_1 | 8436009 | 2026121703 | f446466cd6 | 7524 | 32 | 9.79e-15 | 1.35 | 0.873 |

## Glossary

**Case, seed and sample.** A case fixes initial velocity and viscosity. A seed reproduces the draw. Development cases measure convergence. Fresh held-out cases were reserved for testing after design freeze. E1 is the published harder-family comparison.

**Grid, spacing and mode.** Grid size counts points along one edge of the periodic cube. Spacing in the match tables is time between returned fields. A mode counts oscillations across the domain. The tail is the relative norm near the high-frequency cutoff. Halving measures the effect of halving the time step. The space gap changes resolution at the same time step. Head change measures the change in scored error using finer truth.

**Solvers.** CN/AB2 combines Crank–Nicolson diffusion and Adams–Bashforth advection. RK4 is fourth-order Runge–Kutta. Both use Fourier modes. FD-CG uses centred finite differences with conjugate gradients for the pressure and viscous systems.

**Model.** POD, or proper orthogonal decomposition, extracts spatial patterns from training fields. Width counts retained patterns. The head maps a short code to their coefficients. Tests measure the equation residual against smooth fields. LM, or Levenberg–Marquardt, adjusts a nonlinear least-squares step. Stationarity means the normalized gradient is sufficiently small.

**Errors and orders.** Median is the middle case value and worst is the largest. Order and exponent are log–log slopes against the indicated variable. Brackets give the middle 95% of resampled estimates. Valid cases pass the indicated numerical checks. Pairs used meet the displayed solver-contamination threshold. Short draws lack enough accepted pairs. Step change compares the last two error medians. Solver share divides the tighter-solve change by the final error.

**Costs and matching.** A query produces all requested fields. Input includes projection, evolution advances the code and decode constructs fields. Time is in milliseconds. Stable counts candidates usable across cases. Wins count model times below the selected classical time. Slow calls exceed twice their case median. Drift is the larger first-to-last or inverse time ratio. A3 counts cases valid across the whole fit.

**Quadrature and verification.** Quadrature replaces an integral with a weighted sum. A tensor stores the quadratic advection coefficients. A trajectory is one saved sequence. Replay compares reconstructed and returned fields and errors. Swap and shift are deliberate mismatches. Attempt identifies an isolated directory, job identifies an allocation, commit identifies source and seconds measure allocated GPU time. A dash means unavailable.
