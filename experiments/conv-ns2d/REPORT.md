# Thin double shear layers in two-dimensional Navier–Stokes

The classical spectral solver was faster at matched accuracy at every tested width on the harder shear family. The v3 estimates are final for this bank and cohort, with the amended timing implementation and post-data checks identified below.

## Findings

- The classical pilot first met 0.1% median error at sampled side 768. Below side 512, the missing Fourier modes force at least 0.2898% median error against that reference.
- LSPG was faster at 0 of 4 matched widths when requiring both dense-time error thresholds. The widths are 32, 64, 96, 128. Values below unity favor the classical solver.
- Over 20 evolved times, the cheapest joint match was strip/768/80 at 100.47 ms. Model times in width order were 129.90, 138.46, 156.46, 172.63 ms. The ratios of classical to model time were 0.7734× [0.7717, 0.7751], 0.7256× [0.724, 0.7274], 0.6421× [0.6395, 0.6439], 0.582× [0.5773, 0.5849].
- Over 5 evolved times, the cheapest joint matches were strip/768/80 at 100.47 ms, strip/512/80 at 100.01 ms. The ratios of classical to model time were 0.7734× [0.7717, 0.7751], 0.7256× [0.724, 0.7274], 0.6421× [0.6395, 0.6439], 0.5793× [0.5764, 0.5842].
- Q1 spectral error falls from 6.24e-02 to 5.48e-05. CN/AB time order is 1.998 [1.997, 1.998]. FD orders are 1.425 [1.392, 1.436] in space and 1.997 [1.996, 1.998] in time.
- Q2 gives 8 flat fits out of 8. Q3 admits 80 of 80 halving pairs. At width 64 the tight orders are 1.996 [1.996, 1.998] for GAL and 0.959 [0.901, 1.014] for LSPG.
- Q4 errors increased with width. GAL medians are 0.135%, 0.1775%, 0.2399%, 0.2867%. The converged width slope is 0.547 [0.495, 0.617]. LSPG medians are 0.135%, 0.1767%, 0.2374%, 0.2848%. The descriptive width slope is 0.541 [0.486, 0.611].
- Post-data S1 used 2560 steps. LSPG medians are 0.135%, 0.1773%, 0.2392%, 0.2862%. The converged width slope is 0.545 [0.493, 0.615]. Independent projections of each held-out frame had median maximum errors of 0.12814%, 0.12741%, 0.1274%, 0.1274%.
- Q5 grid-point exponents are 1.0283 [1.0277, 1.0284] for full-square spectral, 0.764 [0.760, 0.768] for the complete model and 0.939 [0.936, 0.940] for decoding.
- Q6 descriptive slopes against quadrature count are -6.167 [-6.336, -6.091], -5.553 [-5.711, -5.444], -5.408 [-5.594, -5.256], -5.457 [-5.574, -5.297].

![Convergence and cost on the shear family](v3/checks/study.png)

The [v1 pilot](REPORT-v1.md) and [v2 smooth-pair study](REPORT-v2.md) use different flows. Their results remain separate. See the [registration and amendments](DESIGN-v3.md), [configuration](v3/study.json) and [fitted data](v3/checks/fits.json).

## Why the problem qualifies

Two thin counter-flowing layers on the unit square evolve without forcing to $T=0.04$. The initial velocity has components $u=\tanh(\sin(2\pi Y)/(2\pi\delta))$ and $v=a\sin(16\pi X)+b\sin(32\pi X)$ in translated coordinates. The thickness parameter is 0.00225. The amplitudes are uniform on $[0.06, 0.1]$ and $[-0.035, 0.035]$. Viscosity is log-uniform on $[1.6\times 10^{-5}, 3.2\times 10^{-5}]$. The streamwise period is one eighth of the square. Restricting Fourier evolution to that strip retains all nonzero harmonics of the exact flow.

$$e=\max_{j>0}\frac{\lVert u_j-u_j^{\rm ref}\rVert_2}{\lVert u_0^{\rm ref}\rVert_2}.$$

Use 20 evolved frames and report errors relative to the initial velocity norm. On 6 pilot cases (seed 2026121900), the reference side was 2048 with 1600 steps. Only classical outcomes were available when the problem was accepted.

| Pilot | Job | First passing side | Unresolved norm | Grid refinement | Time refinement | Square vs strip | Qualified |
|---|---|---|---|---|---|---|---|
| Original | 8421301 | 768 | 0.28983% | 1.64e-07 | 2.92e-07 | 6.58e-05 | no |
| P1 | 8421623 | 768 | 0.28983% | 1.64e-07 | 2.92e-07 | 4.63e-16 | yes |

**Failed original control.** The first square solve sampled the profile directly at side 512, introducing aliasing. P1 replaced only its initial field by the same spectral projection used on the strip. Both ladders are retained. The unresolved norm measures the median maximum component outside the square of modes through 170 per axis. Orthogonality makes it a lower bound on error for every smaller dealiased grid. We make no claim about the exact crossing between sampled sides.

## Q1. Classical convergence

The frozen evaluation seed 2026121903 gave 12 fresh cases after training. Brackets are paired percentile 95% intervals over 2000 case resamples, seed 20261211. We regress log medians against the log of the stated variable. Outliers exceed 3 times the median and remain included. Lists follow the registered level order. All fits use common valid cases within a comparison.

| Side | Mode cutoff | Pilot median | P1 median | Held-out median [95% CI] | Maximum | Outliers |
|---|---|---|---|---|---|---|
| 128 | 42 | 5.95e-02 | 5.95e-02 | 6.24e-02 [5.87e-02, 6.40e-02] | 6.58e-02 | 0 |
| 256 | 85 | 1.97e-02 | 1.97e-02 | 1.97e-02 [1.97e-02, 1.98e-02] | 2.01e-02 | 0 |
| 384 | 127 | 7.55e-03 | 7.55e-03 | 7.54e-03 [7.50e-03, 7.58e-03] | 7.62e-03 | 0 |
| 448 | 149 | 4.58e-03 | 4.58e-03 | 4.56e-03 [4.53e-03, 4.60e-03] | 4.63e-03 | 0 |
| 504 | 167 | 3.03e-03 | 3.03e-03 | 3.02e-03 [3.00e-03, 3.05e-03] | 3.17e-03 | 0 |
| 512 | 170 | 2.90e-03 | 2.90e-03 | 2.90e-03 [2.87e-03, 3.03e-03] | 3.67e-03 | 0 |
| 640 | 213 | 1.06e-03 | 1.06e-03 | 1.05e-03 [1.04e-03, 1.07e-03] | 1.24e-03 | 0 |
| 768 | 255 | 4.01e-04 | 4.01e-04 | 3.98e-04 [3.91e-04, 4.06e-04] | 5.34e-04 | 0 |
| 896 | 298 | 1.51e-04 | 1.51e-04 | 1.52e-04 [1.47e-04, 1.66e-04] | 2.53e-04 | 0 |
| 1024 | 341 | 5.42e-05 | 5.42e-05 | 5.48e-05 [5.21e-05, 6.46e-05] | 1.05e-04 | 0 |

The coarse comparator is the first row. Spectral error decays with retained modes and has no fixed power-law order. Refining side 2048 to 3072 changed held-out trajectories by 1.68e-08 [1.35e-08, 4.07e-08] in the median, maximum 1.38e-07. Doubling the step count gave 2.55e-07 [1.85e-07, 2.71e-07], maximum 2.99e-07. The registered absolute tolerance is 1.00e-05.

| Fit | Grid sides or coarse steps | Median errors or distances | Outliers | Order [95% CI] |
|---|---|---|---|---|
| Spectral time | 160, 320, 640 | 2.54e-05, 6.36e-06, 1.59e-06 | 0, 0, 0 | 1.998 [1.997, 1.998] |
| FD space | 128, 256, 512, 1024 | 6.67e-02, 3.55e-02, 1.57e-02, 4.93e-03 | 0, 0, 0, 0 | 1.425 [1.392, 1.436] |
| FD time | 80, 160, 320 | 7.16e-05, 1.79e-05, 4.49e-06 | 0, 0, 0 | 1.997 [1.996, 1.998] |

Time order uses successive step halvings. The spectral side is 1024 and the Arakawa FD side is 512. FD space uses 1280 steps and fits the finest three sides. The observed spatial rate falls short of the stencil’s formal second order on these thin layers. The separate iterative midpoint FD solve on side 128 gave 6.67e-02 [6.33e-02, 6.84e-02] with largest Newton residual 2.31e-16.

## Bank and tested equations

The bank uses 512 training trajectories (seed 2026121901) with 21 frames each, grid side 1024 and 320 steps. The network seed is 2026121902. We align translations by the phases of the two fundamental harmonics. Joint inversion leaves the aligned potential even and its velocity odd. The translation is fixed in this symmetric subspace. The two free translation directions of the smooth-pair study decouple.

The streamfunction network takes mixed cosine features derived from the first 256 training components, then applies 4 trainable SiLU layers of width 512 and a linear readout. Its Fourier interpolant gives the divergence-free curl. We retain 12 streamwise harmonics and transverse frequencies through 320. Adam used 1000 updates followed by two L-BFGS phases. The loss uses 512 compressed training components, penalizes energy above 304 and adds an orthogonality term after QR conditioning.

| Stage | Projection loss | High energy | Orthogonality error | L-BFGS iterations |
|---|---|---|---|---|
| initial | 5.70e-08 | 4.56e-02 | 7.42e-06 | — |
| Adam | 1.58e-06 | 2.16e-02 | 2.95e+00 | — |
| LBFGS-0 | 4.97e-06 | 1.74e-04 | 1.12e+01 | 100 |
| QR | 4.97e-06 | 3.03e-04 | 1.40e-27 | — |
| LBFGS-1 | 1.26e-06 | 1.48e-04 | 1.97e-05 | 100 |

| Width | Training POD error | Training neural error | Tests | Minimum coverage | Compressed rows | Discarded fraction | Tensor check |
|---|---|---|---|---|---|---|---|
| 32 | 0.006466% | 0.1125% | 13348 | 98.031% | 320 | 8.09e-06 | 8.23e-16 |
| 64 | 0.0007869% | 0.1123% | 13852 | 98% | 384 | 8.78e-06 | 8.40e-16 |
| 96 | 0.0001659% | 0.1123% | 14168 | 98.034% | 448 | 4.59e-06 | 8.50e-16 |
| 128 | 4.511e-05% | 0.1123% | 14348 | 98.019% | 512 | 1.84e-06 | 8.53e-16 |

Training errors are relative root-sum-squares within the retained Fourier band. POD is a randomized training-only reference. A singular value decomposition orders the normalized projected snapshots. The smallest multiple of four tests covering 98% of every bank column fixes the nominal count. The even rows vanish by symmetry. LSPG retains the linear and viscous columns and the strongest quadratic interactions in an orthogonal row basis. The discarded fraction is the relative norm of the omitted tensor weighted by training spreads. It does not bound rollout error. GAL tests the span directly. Each method advances the span coefficients by implicit midpoint. GAL uses Newton iteration. LSPG uses Levenberg–Marquardt on the compressed weak residual.

## Q2. Output resolution

On sides 512, 1024, 2048, 4096, we evaluate the same 80-step production trajectory and the checked reference in each open Nyquist box. The coarsest side clips some bank frequencies. The finest side interpolates the resolved reference. Flat requires the full slope interval in $[-0.1,0.1]$ against $h=1/N$.

| Width / method | Cases | Median relative errors | Outliers | Slope [95% CI] | Flat |
|---|---|---|---|---|---|
| 32/GAL | 12 | 0.11664%, 0.13508%, 0.13508%, 0.13508% | 0, 0, 0, 0 | -0.06352 [-0.06591, -0.05561] | yes |
| 32/LSPG | 12 | 0.11647%, 0.13493%, 0.13493%, 0.13493% | 0, 0, 0, 0 | -0.06368 [-0.06821, -0.05548] | yes |
| 64/GAL | 12 | 0.16377%, 0.17761%, 0.17761%, 0.17761% | 0, 0, 0, 0 | -0.03509 [-0.03793, -0.03184] | yes |
| 64/LSPG | 12 | 0.15897%, 0.17268%, 0.17268%, 0.17268% | 0, 0, 0, 0 | -0.03580 [-0.04093, -0.03275] | yes |
| 96/GAL | 12 | 0.22826%, 0.24011%, 0.24011%, 0.24011% | 0, 0, 0, 0 | -0.02190 [-0.02473, -0.02141] | yes |
| 96/LSPG | 12 | 0.21024%, 0.22227%, 0.22227%, 0.22227% | 0, 0, 0, 0 | -0.02407 [-0.02799, -0.02276] | yes |
| 128/GAL | 12 | 0.27811%, 0.28676%, 0.28676%, 0.28676% | 0, 0, 0, 0 | -0.01326 [-0.01749, -0.01138] | yes |
| 128/LSPG | 12 | 0.26555%, 0.27417%, 0.27417%, 0.27417% | 0, 0, 0, 0 | -0.01383 [-0.01968, -0.01216] | yes |

All slopes are slightly negative, and all intervals exclude zero. They meet the registered definition of practical flatness. The increase in error is concentrated between sides 512 and 1024, where more frequencies enter the comparison.

## Q3. Time refinement

Step counts are 20, 40, 80, 160, 320, 640. Production, tight and audit thresholds are 1.00e-07, 1.00e-09 and 1.00e-11. Each distance compares a rollout with twice as many steps. Each resample requires the median distance to reach 10 times the larger median change on tightening at its two endpoints. Short draws have fewer than two qualifying distances and do not enter the interval.

| Width / method / level | Cases | Median distances | Thresholds | Pass | Order [95% CI] | Short draws |
|---|---|---|---|---|---|---|
| 32/GAL/prod | 12 | 2.61e-04, 6.56e-05, 1.64e-05, 4.11e-06, 1.03e-06 | 0.00e+00, 3.55e-08, 3.55e-08, 1.34e-08, 6.22e-10 | YYYYY | 1.997 [1.996, 1.998] | 0% |
| 32/GAL/tight | 12 | 2.61e-04, 6.56e-05, 1.64e-05, 4.11e-06, 1.03e-06 | 4.63e-11, 0.00e+00, 0.00e+00, 3.08e-10, 3.08e-10 | YYYYY | 1.997 [1.996, 1.998] | 0% |
| 32/LSPG/prod | 12 | 2.57e-04, 7.69e-05, 2.93e-05, 1.42e-05, 6.97e-06 | 2.93e-09, 5.34e-10, 2.20e-10, 4.85e-11, 2.36e-11 | YYYYY | 1.285 [1.157, 1.353] | 0% |
| 32/LSPG/tight | 12 | 2.57e-04, 7.69e-05, 2.93e-05, 1.42e-05, 6.97e-06 | 6.85e-13, 4.35e-11, 1.09e-10, 1.09e-10, 5.48e-11 | YYYYY | 1.285 [1.157, 1.353] | 0% |
| 64/GAL/prod | 12 | 2.78e-04, 7.00e-05, 1.75e-05, 4.39e-06, 1.10e-06 | 0.00e+00, 6.82e-08, 6.82e-08, 1.91e-08, 8.26e-10 | YYYYY | 1.996 [1.996, 1.998] | 0% |
| 64/GAL/tight | 12 | 2.78e-04, 7.00e-05, 1.75e-05, 4.39e-06, 1.10e-06 | 9.13e-11, 0.00e+00, 0.00e+00, 5.22e-10, 5.22e-10 | YYYYY | 1.996 [1.996, 1.998] | 0% |
| 64/LSPG/prod | 12 | 3.14e-04, 1.35e-04, 7.43e-05, 4.00e-05, 2.08e-05 | 4.74e-09, 8.00e-10, 2.13e-10, 4.85e-11, 2.36e-11 | YYYYY | 0.959 [0.901, 1.014] | 0% |
| 64/LSPG/tight | 12 | 3.14e-04, 1.35e-04, 7.43e-05, 4.00e-05, 2.08e-05 | 2.79e-12, 6.11e-11, 1.15e-10, 1.15e-10, 5.73e-11 | YYYYY | 0.959 [0.901, 1.014] | 0% |
| 96/GAL/prod | 12 | 2.92e-04, 7.36e-05, 1.84e-05, 4.61e-06, 1.15e-06 | 0.00e+00, 7.81e-08, 7.81e-08, 2.06e-08, 8.71e-10 | YYYYY | 1.997 [1.996, 1.997] | 0% |
| 96/GAL/tight | 12 | 2.92e-04, 7.36e-05, 1.84e-05, 4.61e-06, 1.15e-06 | 1.08e-10, 0.00e+00, 0.00e+00, 5.91e-10, 5.91e-10 | YYYYY | 1.997 [1.996, 1.997] | 0% |
| 96/LSPG/prod | 12 | 3.99e-04, 2.22e-04, 1.27e-04, 6.80e-05, 3.52e-05 | 6.94e-09, 9.82e-10, 2.08e-10, 4.85e-11, 2.35e-11 | YYYYY | 0.871 [0.839, 0.915] | 0% |
| 96/LSPG/tight | 12 | 3.99e-04, 2.22e-04, 1.27e-04, 6.80e-05, 3.52e-05 | 7.18e-12, 7.73e-11, 1.17e-10, 1.17e-10, 5.87e-11 | YYYYY | 0.871 [0.839, 0.915] | 0% |
| 128/GAL/prod | 12 | 3.00e-04, 7.62e-05, 1.91e-05, 4.79e-06, 1.20e-06 | 0.00e+00, 9.01e-08, 9.01e-08, 2.20e-08, 9.24e-10 | YYYYY | 1.993 [1.991, 1.995] | 0% |
| 128/GAL/tight | 12 | 3.00e-04, 7.62e-05, 1.91e-05, 4.79e-06, 1.20e-06 | 1.42e-10, 0.00e+00, 0.00e+00, 6.52e-10, 6.52e-10 | YYYYY | 1.993 [1.991, 1.995] | 0% |
| 128/LSPG/prod | 12 | 4.83e-04, 2.80e-04, 1.61e-04, 8.73e-05, 4.54e-05 | 1.02e-08, 1.25e-09, 2.10e-10, 4.86e-11, 2.35e-11 | YYYYY | 0.850 [0.826, 0.879] | 0% |
| 128/LSPG/tight | 12 | 4.83e-04, 2.80e-04, 1.61e-04, 8.73e-05, 4.54e-05 | 1.06e-11, 9.31e-11, 1.19e-10, 1.19e-10, 5.91e-11 | YYYYY | 0.850 [0.826, 0.879] | 0% |

GAL tracks second order throughout this ladder. The LSPG rate decreases with width even after tightening. These rates describe convergence toward each method’s own trajectory. Time refinement need not reduce error against the reference.

## Q4. Width floor

Compare 640 tight steps against 320. The change in median error, median rollout distance and median audit change must each stay below 1% of the fine median. All-width rates are descriptive if any check fails. The rates include changing test counts.

| Method | Width | Cases | Median [95% CI] | Maximum | Outliers | Change / floor | Distance / floor | Solver / floor | Pass |
|---|---|---|---|---|---|---|---|---|---|
| GAL | 32 | 12 | 0.135% [0.1288%, 0.1426%] | 0.151% | 0 | 0.0017% | 0.0762% | 3.93e-07% | yes |
| GAL | 64 | 12 | 0.1775% [0.1719%, 0.1989%] | 0.222% | 0 | 0.00324% | 0.0618% | 4.25e-07% | yes |
| GAL | 96 | 12 | 0.2399% [0.2245%, 0.2479%] | 0.28% | 0 | 0.0043% | 0.0481% | 3.4e-07% | yes |
| GAL | 128 | 12 | 0.2867% [0.2681%, 0.336%] | 0.41% | 0 | 0.000669% | 0.0417% | 3.04e-07% | yes |
| LSPG | 32 | 12 | 0.135% [0.1287%, 0.1424%] | 0.15% | 0 | 0.0197% | 0.516% | 2.04e-07% | yes |
| LSPG | 64 | 12 | 0.1767% [0.1711%, 0.198%] | 0.22% | 0 | 0.42% | 1.18% | 1.62e-07% | no |
| LSPG | 96 | 12 | 0.2374% [0.2226%, 0.2458%] | 0.278% | 0 | 1.02% | 1.48% | 1.24e-07% | no |
| LSPG | 128 | 12 | 0.2848% [0.2651%, 0.3331%] | 0.406% | 0 | 0.629% | 1.59% | 1.04e-07% | no |

GAL medians are 0.135%, 0.1775%, 0.2399%, 0.2867%. The converged width slope is 0.547 [0.495, 0.617]. LSPG medians are 0.135%, 0.1767%, 0.2374%, 0.2848%. The descriptive width slope is 0.541 [0.486, 0.611].

### Post-data sensitivity S1

The original LSPG distance check failed at widths 64, 96, 128. We kept those estimates above and repeated the check at 1280 and 2560 steps. For a separate diagnostic we project each reference frame onto the trained prefix at the recovered input translation. This gives the smallest possible error at that alignment and width if coefficients were known at every frame.

| Width | Best projection [95% CI] | Tight LSPG [95% CI] | Maximum LSPG | Outliers | Change / floor | Distance / floor | Solver / floor | Pass |
|---|---|---|---|---|---|---|---|---|
| 32 | 0.1281% [0.1175%, 0.1307%] | 0.135% [0.1287%, 0.1425%] | 0.151% | 0 | 0.00614% | 0.126% | 5.1e-08% | yes |
| 64 | 0.1274% [0.1172%, 0.1296%] | 0.1773% [0.1717%, 0.1987%] | 0.221% | 0 | 0.111% | 0.302% | 4.05e-08% | yes |
| 96 | 0.1274% [0.1172%, 0.1296%] | 0.2392% [0.224%, 0.2474%] | 0.28% | 0 | 0.265% | 0.377% | 3.08e-08% | yes |
| 128 | 0.1274% [0.1172%, 0.1296%] | 0.2862% [0.2673%, 0.3353%] | 0.409% | 0 | 0.166% | 0.409% | 2.58e-08% | yes |

Post-data S1 used 2560 steps. LSPG medians are 0.135%, 0.1773%, 0.2392%, 0.2862%. The converged width slope is 0.545 [0.493, 0.615]. Independent projections of each held-out frame had median maximum errors of 0.12814%, 0.12741%, 0.1274%, 0.1274%.

Even the best aligned projection at the largest width misses the 0.1% target. The nested spans cannot lose approximation capacity as columns are added. The larger rollout errors arise during evolution in these tested spaces. This comparison does not isolate the effects of the test set, compression and dynamics. The training run and bank stayed fixed.

### Total error as the step count increases

| Width / form / level | Median error | Maximum | Outliers |
|---|---|---|---|
| 32/GAL/prod | 0.1395%, 0.1355%, 0.1351%, 0.135%, 0.135%, 0.135% | 0.152%, 0.149%, 0.15%, 0.15%, 0.151%, 0.151% | 0, 0, 0, 0, 0, 0 |
| 32/GAL/tight | 0.1395%, 0.1355%, 0.1351%, 0.135%, 0.135%, 0.135% | 0.152%, 0.149%, 0.15%, 0.15%, 0.151%, 0.151% | 0, 0, 0, 0, 0, 0 |
| 32/LSPG/prod | 0.139%, 0.1355%, 0.1349%, 0.1349%, 0.135%, 0.135% | 0.153%, 0.149%, 0.15%, 0.15%, 0.15%, 0.15% | 0, 0, 0, 0, 0, 0 |
| 32/LSPG/tight | 0.139%, 0.1355%, 0.1349%, 0.1349%, 0.135%, 0.135% | 0.153%, 0.149%, 0.15%, 0.15%, 0.15%, 0.15% | 0, 0, 0, 0, 0, 0 |
| 64/GAL/prod | 0.184%, 0.1782%, 0.1776%, 0.1775%, 0.1775%, 0.1775% | 0.218%, 0.22%, 0.221%, 0.222%, 0.222%, 0.222% | 0, 0, 0, 0, 0, 0 |
| 64/GAL/tight | 0.184%, 0.1782%, 0.1776%, 0.1775%, 0.1775%, 0.1775% | 0.218%, 0.22%, 0.221%, 0.222%, 0.222%, 0.222% | 0, 0, 0, 0, 0, 0 |
| 64/LSPG/prod | 0.1712%, 0.1704%, 0.1727%, 0.1746%, 0.1759%, 0.1767% | 0.194%, 0.204%, 0.212%, 0.217%, 0.219%, 0.22% | 0, 0, 0, 0, 0, 0 |
| 64/LSPG/tight | 0.1712%, 0.1704%, 0.1727%, 0.1746%, 0.1759%, 0.1767% | 0.194%, 0.204%, 0.212%, 0.217%, 0.219%, 0.22% | 0, 0, 0, 0, 0, 0 |
| 96/GAL/prod | 0.2429%, 0.2409%, 0.2401%, 0.2399%, 0.2399%, 0.2399% | 0.274%, 0.278%, 0.279%, 0.28%, 0.28%, 0.28% | 0, 0, 0, 0, 0, 0 |
| 96/GAL/tight | 0.2429%, 0.2409%, 0.2401%, 0.2399%, 0.2399%, 0.2399% | 0.274%, 0.278%, 0.279%, 0.28%, 0.28%, 0.28% | 0, 0, 0, 0, 0, 0 |
| 96/LSPG/prod | 0.1987%, 0.2097%, 0.2223%, 0.2304%, 0.2349%, 0.2374% | 0.234%, 0.253%, 0.266%, 0.273%, 0.276%, 0.278% | 0, 0, 0, 0, 0, 0 |
| 96/LSPG/tight | 0.1987%, 0.2097%, 0.2223%, 0.2304%, 0.2349%, 0.2374% | 0.234%, 0.253%, 0.266%, 0.273%, 0.276%, 0.278% | 0, 0, 0, 0, 0, 0 |
| 128/GAL/prod | 0.288%, 0.2869%, 0.2868%, 0.2867%, 0.2867%, 0.2867% | 0.403%, 0.408%, 0.41%, 0.41%, 0.41%, 0.41% | 0, 0, 0, 0, 0, 0 |
| 128/GAL/tight | 0.288%, 0.2869%, 0.2868%, 0.2867%, 0.2867%, 0.2867% | 0.403%, 0.408%, 0.41%, 0.41%, 0.41%, 0.41% | 0, 0, 0, 0, 0, 0 |
| 128/LSPG/prod | 0.256%, 0.2664%, 0.2742%, 0.2797%, 0.283%, 0.2848% | 0.326%, 0.358%, 0.381%, 0.395%, 0.402%, 0.406% | 0, 0, 0, 0, 0, 0 |
| 128/LSPG/tight | 0.256%, 0.2664%, 0.2742%, 0.2797%, 0.283%, 0.2848% | 0.326%, 0.358%, 0.381%, 0.395%, 0.402%, 0.406% | 0, 0, 0, 0, 0, 0 |

## Q5. When does grid size drive query cost?

Job 8424662 used one NVIDIA A100-PCIE-40GB and 4 cases. Each candidate had 3 timed repetitions per case. A block used at least 0.2 seconds of GPU burn-in after compilation. Block order used seed 2026121904. We take medians over repetitions, then cases. The full spectral solver uses 800 steps. LSPG uses width 64 at 80 production steps. Host-to-host timing includes input transfer and transfer of six physical frames. Stage medians need not add up to the total median. Here the input is sampled at each grid size. At side 512 some input frequencies alias because the bank exceeds its Nyquist limit. The output-resolution study instead keeps the input and trajectory fixed.

| Side | Spectral ms | Model ms | Project ms | Evolve ms | Decode ms | Spectral error | Model error | Outliers PS / model |
|---|---|---|---|---|---|---|---|---|
| 512 | 150 | 57.4 | 2.14 | 43.3 | 12.2 | 0.286% | 0.188% | 0 / 0 |
| 1024 | 653 | 90 | 3.66 | 43.3 | 43.4 | 0.00541% | 0.175% | 0 / 0 |
| 1536 | 1.64e+03 | 148 | 7.54 | 43.1 | 97.2 | 0.000167% | 0.175% | 0 / 0 |
| 2048 | 2.55e+03 | 227 | 12.8 | 43.2 | 171 | 0.000107% | 0.175% | 0 / 0 |
| 2560 | 4.37e+03 | 328 | 19.4 | 43.2 | 266 | 0.000108% | 0.175% | 0 / 0 |
| 3072 | 6.47e+03 | 452 | 27.7 | 42.9 | 381 | 0.000108% | 0.175% | 0 / 0 |
| 3584 | 8.5e+03 | 523 | 38.3 | 43.1 | 442 | 0.000108% | 0.175% | 0 / 0 |
| 4096 | 1.05e+04 | 668 | 47.9 | 43.3 | 577 | 0.000108% | 0.175% | 0 / 0 |

Fit only the high-end contiguous range sustaining at least 70% of each path's peak observed grid throughput, with at least three levels. This is a throughput criterion for a complete path including transfers. It cannot measure occupancy of individual kernels. Evolution has fixed dimension and no mesh exponent.

| Path | Throughput by side (million grid points/s) | Qualifying sides | Exponent in $n=N^2$ [95% CI] |
|---|---|---|---|
| Spectral | 1.752, 1.606, 1.441, 1.646, 1.500, 1.458, 1.511, 1.597 | 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096 | 1.0283 [1.0277, 1.0284] |
| Model | 4.570, 11.646, 15.947, 18.448, 19.972, 20.897, 24.578, 25.105 | 2048, 2560, 3072, 3584, 4096 | 0.764 [0.760, 0.768] |
| Project | 122.278, 286.119, 313.064, 328.814, 338.108, 340.932, 335.209, 350.332 | 1024, 1536, 2048, 2560, 3072, 3584, 4096 | 0.934 [0.928, 0.942] |
| Decode | 21.528, 24.180, 24.270, 24.472, 24.668, 24.784, 29.054, 29.072 | 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096 | 0.939 [0.936, 0.940] |

Across these sizes the evolution median ranges from 42.94 to 43.27 ms. At side 4096, decoding accounts for about 86.4% of the median query time.

The separate step ladder holds the grid side at 1024. Each fit uses the full registered step ladder. The step counts differ across methods.

| Path | Steps | Median ms | Outliers | Exponent in steps [95% CI] |
|---|---|---|---|---|
| PS total | 160, 320, 640, 1280 | 170, 291, 533, 1.02e+03 | 0, 0, 0, 0 | 0.863 [0.863, 0.865] |
| model decode | 20, 40, 80, 160, 320, 640 | 43.7, 44, 43.4, 43.7, 43.5, 43.9 | 0, 0, 0, 0, 0, 0 | 0.000 [-0.001, 0.001] |
| model evolve | 20, 40, 80, 160, 320, 640 | 12.3, 22, 43.3, 86.1, 169, 345 | 0, 0, 0, 0, 0, 0 | 0.968 [0.966, 0.980] |
| model project | 20, 40, 80, 160, 320, 640 | 3.7, 4, 3.66, 3.76, 3.72, 3.71 | 0, 0, 0, 0, 0, 0 | -0.007 [-0.017, 0.005] |
| model total | 20, 40, 80, 160, 320, 640 | 59.5, 70.1, 90, 134, 216, 393 | 0, 0, 0, 0, 0, 0 | 0.545 [0.539, 0.546] |

### Which classical query matches the model most cheaply?

Original matching job 8424661 on NVIDIA A100-PCIE-40GB timed out after 3307 GPU seconds with 31 of 72 configurations logged as complete. It produced no accepted comparison. Its [log and accounting](v3/runs/wmatch) remain in the archive. S1 job 8424829 repeated the full menu with contiguous restriction and zero padding. The [copy checks](v3/checks/copy.log) gave identical coefficients for the tested square and strip shapes. Both attempts used the same bank, inputs, step counts, timing boundaries and selection rule.

The matching estimates below use job 8424829 on one NVIDIA A100 80GB PCIe. Every query reads the same side-1024 velocity field and returns 21 full square frames. All 12 cases have 3 timed calls per candidate. We include velocity conversion, restriction, interpolation, replication and host transfers. Each timed output also provided its error. The dense and sparse windows differ only in the frames scored.

Classical steps 80, 160, 320, 640 are crossed with square PS sides 256, 512, 768, 1024, strip PS sides 128, 256, 384, 512, 640, 768, 896, 1024 and strip FD sides 128, 256, 512, 768, 1024. Each LSPG model uses 80 production steps. Discard an entire candidate if any solve fails or a score is nonfinite or exceeds unity. Select the lowest median time meeting the model median, maximum, or both. Recompute those thresholds and reselect in each case resample with stability fixed. Intervals condition on a match. They capture case sampling with the measured timings fixed. They do not quantify clock variation across jobs, retiming, or different training seeds.

Across all model and classical repetitions in job 8424829, the largest within-case, within-configuration change of any frame score was 0.00e+00.

#### S1 maximum over 20 evolved times

Stable classical candidates numbered 67 of 68.

| Excluded | Median | Maximum | Above unity | Outliers | Failed cases |
|---|---|---|---|---|---|
| PS/1024/80 | 85.475% | 2471.7% | 6 | 4 | 0 |

| Width | Median | Maximum | Outliers | Model ms | Project ms | Evolve ms | Decode ms | Failed cases |
|---|---|---|---|---|---|---|---|---|
| 32 | 0.1349% | 0.1498% | 0 | 129.90 | 3.29 | 35.68 | 90.89 | 0 |
| 64 | 0.1727% | 0.2122% | 0 | 138.46 | 3.34 | 42.90 | 92.13 | 0 |
| 96 | 0.2223% | 0.2657% | 0 | 156.46 | 3.31 | 62.10 | 91.07 | 0 |
| 128 | 0.2742% | 0.3809% | 0 | 172.63 | 3.33 | 77.20 | 92.00 | 0 |

At width 32, decoding and returning the physical frames alone took 90.89 ms, about 70% of total query time.

| Width | Match | Winner | Median | Maximum | ms | Speedup [95% CI] | Unmatched draws | Best strip | Best square PS | Best FD |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | median | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.7734× [0.7717, 0.7751] | 0 | strip/768/80 | PS/768/80 | none |
| 32 | worst | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.7734× [0.7717, 0.7751] | 0 | strip/768/80 | PS/768/80 | none |
| 32 | joint | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.7734× [0.7717, 0.7751] | 0 | strip/768/80 | PS/768/80 | none |
| 64 | median | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.7256× [0.724, 0.7274] | 0 | strip/768/80 | PS/768/80 | none |
| 64 | worst | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.7256× [0.724, 0.7274] | 0 | strip/768/80 | PS/768/80 | none |
| 64 | joint | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.7256× [0.724, 0.7274] | 0 | strip/768/80 | PS/768/80 | none |
| 96 | median | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.6421× [0.6395, 0.6439] | 0 | strip/768/80 | PS/768/80 | none |
| 96 | worst | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.6421× [0.6395, 0.6439] | 0 | strip/768/80 | PS/768/80 | none |
| 96 | joint | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.6421× [0.6395, 0.6439] | 0 | strip/768/80 | PS/768/80 | none |
| 128 | median | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.582× [0.5773, 0.5849] | 0 | strip/768/80 | PS/768/80 | none |
| 128 | worst | strip/512/80 | 0.2906% | 0.3679% | 100.01 | 0.5793× [0.5763, 0.584] | 0 | strip/512/80 | PS/512/80 | none |
| 128 | joint | strip/768/80 | 0.04015% | 0.05582% | 100.47 | 0.582× [0.5773, 0.5849] | 0 | strip/768/80 | PS/768/80 | none |

Restricting the comparison to full-square spectral solves gives joint speedups of 0.9964× [0.991, 0.9992], 0.9348× [0.9296, 0.9372], 0.8272× [0.8209, 0.8299], 0.7497× [0.6501, 0.7522]. The strip comparator exploits the same periodicity as the model. Both still return the whole square. The lowest FD median was 0.4927% at FD/1024/640.

#### S1 maximum over 5 evolved times

Stable classical candidates numbered 67 of 68.

| Excluded | Median | Maximum | Above unity | Outliers | Failed cases |
|---|---|---|---|---|---|
| PS/1024/80 | 85.475% | 2471.7% | 6 | 4 | 0 |

| Width | Median | Maximum | Outliers | Model ms | Project ms | Evolve ms | Decode ms | Failed cases |
|---|---|---|---|---|---|---|---|---|
| 32 | 0.1349% | 0.1498% | 0 | 129.90 | 3.29 | 35.68 | 90.89 | 0 |
| 64 | 0.1727% | 0.2122% | 0 | 138.46 | 3.34 | 42.90 | 92.13 | 0 |
| 96 | 0.2223% | 0.2657% | 0 | 156.46 | 3.31 | 62.10 | 91.07 | 0 |
| 128 | 0.2742% | 0.3809% | 0 | 172.63 | 3.33 | 77.20 | 92.00 | 0 |

| Width | Match | Winner | Median | Maximum | ms | Speedup [95% CI] | Unmatched draws | Best strip | Best square PS | Best FD |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | median | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.7734× [0.7717, 0.7751] | 0 | strip/768/80 | PS/768/80 | none |
| 32 | worst | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.7734× [0.7717, 0.7751] | 0 | strip/768/80 | PS/768/80 | none |
| 32 | joint | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.7734× [0.7717, 0.7751] | 0 | strip/768/80 | PS/768/80 | none |
| 64 | median | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.7256× [0.724, 0.7274] | 0 | strip/768/80 | PS/768/80 | none |
| 64 | worst | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.7256× [0.724, 0.7274] | 0 | strip/768/80 | PS/768/80 | none |
| 64 | joint | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.7256× [0.724, 0.7274] | 0 | strip/768/80 | PS/768/80 | none |
| 96 | median | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.6421× [0.6395, 0.6439] | 0 | strip/768/80 | PS/768/80 | none |
| 96 | worst | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.6421× [0.6395, 0.6439] | 0 | strip/768/80 | PS/768/80 | none |
| 96 | joint | strip/768/80 | 0.03317% | 0.05582% | 100.47 | 0.6421× [0.6395, 0.6439] | 0 | strip/768/80 | PS/768/80 | none |
| 128 | median | strip/512/80 | 0.2649% | 0.3679% | 100.01 | 0.5793× [0.5764, 0.5839] | 0 | strip/512/80 | PS/512/80 | none |
| 128 | worst | strip/512/80 | 0.2649% | 0.3679% | 100.01 | 0.5793× [0.5763, 0.584] | 0 | strip/512/80 | PS/512/80 | none |
| 128 | joint | strip/512/80 | 0.2649% | 0.3679% | 100.01 | 0.5793× [0.5764, 0.5842] | 0 | strip/512/80 | PS/512/80 | none |

Restricting the comparison to full-square spectral solves gives joint speedups of 0.9964× [0.991, 0.9992], 0.9348× [0.9296, 0.9372], 0.8272× [0.8209, 0.8299], 0.6509× [0.6498, 0.7518]. The strip comparator exploits the same periodicity as the model. Both still return the whole square. The lowest FD median was 0.4927% at FD/1024/640.

The [fitted archive](v3/checks/fits.json) includes per-family matches, winning frequencies and intervals. The [independent selection check](v3/check_matches.py) repeats the search from the saved calls and verifies the winners on the cohort, their bootstrap counts and speedup intervals. Speedups are conditional on the measured menu, one model training and one output resolution. Fixed-step scaling cannot establish speedups at matched accuracy.

## Q6. Off-mesh quadrature

Shifted product rules on one strip use $m=q^2/16$ samples. The largest rule integrates every retained triple product exactly. At 80 tight LSPG steps we compare counts 9216, 12544, 16384, 20736, 25600, 36864, 50176 against 65536. An asterisk marks a distance at or below the larger of 1.00e-13 and 10 times the solver change. Flagged distances numbered 0. The descriptive fits use every non-finest level. Their slopes need not generalize to other rules.

| Width | Cases | Median distances to finest | Outliers | Slope [95% CI] |
|---|---|---|---|---|
| 32 | 12 | 1.09e-02, 3.80e-03, 7.88e-04, 2.57e-04, 6.95e-05, 5.04e-06, 3.03e-07 | 0, 0, 0, 0, 0, 0, 0 | -6.167 [-6.336, -6.091] |
| 64 | 12 | 1.87e-02, 5.63e-03, 2.78e-03, 1.36e-03, 3.46e-04, 2.16e-05, 1.18e-06 | 0, 0, 0, 0, 0, 0, 0 | -5.553 [-5.711, -5.444] |
| 96 | 12 | 3.33e-02, 8.16e-03, 2.92e-03, 2.54e-03, 6.82e-04, 3.48e-05, 2.38e-06 | 0, 0, 0, 0, 0, 0, 0 | -5.408 [-5.594, -5.256] |
| 128 | 12 | 4.39e-02, 1.13e-02, 5.30e-03, 2.47e-03, 6.82e-04, 3.32e-05, 4.09e-06 | 0, 0, 0, 0, 0, 0, 0 | -5.457 [-5.574, -5.297] |

## Verification and limitations

The 9 v3 jobs used 1.6639 GPU-hours including incomplete work. Independent checks reproduced 121,038 frame scores with maximum discrepancy 1.78e-15. Every swapped-case and shifted-time control failed as intended. The smallest discrepancies were 2.72e-02 and 8.06e-04, both above 1.00e-06. The largest checked difference between coefficient and Fourier self-distances was 1.88e-17.

The [reservation ledger](v3/checks/allocated-v3) totals 36 GPU-hours under the 40 GPU-hour cap. Actual usage sums scheduler elapsed seconds for all single-GPU jobs. Each job directory was removed after checksum verification.

A second process reconstructed the velocity from spectral coefficients and the network from its stored weights. Timing checks compare returned physical fields to an independent energy sum over the streamwise mean across periods and deviations from it. Each model check includes the input shift and reference energy outside the model band. Every job logged `jax_backend=gpu`, double precision and highest matrix multiplication precision on Tufts. The [archives](v3/runs) include transfer and source hashes. A local smoke attempt ran out of free GPU memory during CUDA initialization. A fresh isolated run passed. No CPU fallback was accepted.

| Task | Job | GPU | GPU seconds | Trajectories | Invalid | Affinity warnings | Commit |
|---|---|---|---|---|---|---|---|
| classical | 8424601 | NVIDIA A100-PCIE-40GB | 262 | 276 | 0 | 2 | d34155878fcf |
| floor | 8424830 | NVIDIA A100 80GB PCIe | 323 | 144 | 0 | 0 | 703058dd8f05 |
| match2 | 8424829 | NVIDIA A100 80GB PCIe | 634 | 2592 | 0 | 0 | 703058dd8f05 |
| pilot | 8421301 | NVIDIA A100-PCIE-40GB | 117 | 84 | 0 | 0 | 692ad7f65edb |
| pilot2 | 8421623 | NVIDIA A100-PCIE-40GB | 105 | 84 | 0 | 0 | 6a74336615d3 |
| scale | 8424662 | NVIDIA A100-PCIE-40GB | 698 | 300 | 0 | 2 | 7ebdbb96d4ff |
| span | 8424638 | NVIDIA H100 PCIe | 431 | 2496 | 0 | 0 | 42374eab0365 |
| train | 8424516 | NVIDIA H100 PCIe | 113 | 2 | 0 | 0 | e3a517c304fb |

Affinity warnings indicate that the runtime could not pin a host thread to a requested processor. They may affect host timing variability. Each speed comparison is within one allocation. The first pilot passed the reconstruction audit but failed the scientific equivalence control.

A longer horizon, disturbances that break the strip symmetry, retraining variation and accuracy matching on other output grids remain open. The result concerns the specified flow and menu. It does not establish the relative speed of all reduced or classical solvers.

## Glossary

- **Case, side, cutoff, step.** A case fixes the layer positions, perturbations and viscosity. Held-out cases are unseen in training. A square grid of side $N$ contains $N^2$ points. The cutoff is the largest retained integer frequency per coordinate. Steps divide the same time horizon into equal intervals.
- **Spectral or PS, CN/AB, coarse, FD.** PS evolves Fourier coefficients and removes frequencies that would fold back into retained modes. CN/AB pairs Crank–Nicolson diffusion with Adams–Bashforth advection. Coarse means evolving a restricted input and enlarging its output. FD uses nearby grid values and an Arakawa advection stencil, with CN/AB or a separate implicit midpoint comparator. Newton and BiCGStab solve its nonlinear and linear systems.
- **Pilot, P1, S1.** The pilot checks the problem using only classical solvers. P1 corrects the initial field in its square-versus-strip control. S1 checks smaller model time steps and changes how the classical solvers copy Fourier coefficients in the timing study. The unresolved norm measures velocity missing from the retained frequencies. Refinement columns show the largest change when increasing resolution or step count.
- **Median, maximum, outliers, exclusions.** Errors are relative velocity distances. The median is the middle of the ordered sample and the maximum is its largest value. Outliers exceed the stated multiple of the median. Above unity counts relative errors greater than one. Failed cases have at least one unsuccessful solve. A self-distance compares two computed solutions without assuming either is exact.
- **Bank, width, prefix, frame.** The bank is an ordered list of velocity fields. Its first $R'$ columns form a prefix of width $R'$. A frame is one output time or, in the moving-frame equations, the translating coordinate system.
- **SiLU, Adam, L-BFGS, QR, POD.** SiLU is the smooth neural activation. Adam and L-BFGS are gradient-based training algorithms. QR gives orthonormal columns. Proper orthogonal decomposition (POD) selects the best linear span for the training data in squared error. Projection loss measures the part outside the span. High energy measures fine-scale content. Orthogonality error measures departure from mutually perpendicular unit columns.
- **Tests, coverage, tensor, quadrature.** Tests are Fourier modes used to measure equation errors. Minimum coverage is the least fraction of a bank column's energy visible to the tests. A tensor stores interactions between columns. Its discrepancy compares two independent integration rules. Quadrature approximates an integral with weighted samples away from the output grid. The strip rule uses $q$ transverse and $q/16$ streamwise samples.
- **Form, level, threshold, qualified, short draws.** Least-squares Petrov–Galerkin (LSPG) minimizes the squared tested residual. Galerkin (GAL) sets its projection on allowed variations to zero. Levels specify solver stopping tolerances. A Y marks a time pair that passes the contamination threshold. Short draws have too few passing distances to fit an order.
- **Floor, change, distance, solver.** The floor estimates the error left at the finest tight time step. The three checks compare the change of median error, the median distance between trajectories and the effect of tightening the solver, each divided by the floor.
- **Order, slope, exponent, rate, CI.** These log–log slopes measure the response to a change in grid spacing, step size, width, cost variable or point count. Adjacent values use successive levels. CI is a case-bootstrap confidence interval. A descriptive fit may include unresolved numerical error.
- **Project, evolve, decode, throughput.** Projection extracts the starting coefficients. Evolution advances them. Decoding produces grid velocities and returns them to the host. Times are in milliseconds (ms). Throughput divides grid points by elapsed seconds.
- **Match, joint, cheapest, speedup.** A match meets or improves an error threshold. Joint requires both median and maximum. Solver labels list scheme, side and steps. Strip uses the smallest repeating domain. PS without the strip label uses the whole square. Cheapest means the lowest measured median time among eligible configurations. Unmatched draws count resamples in which no eligible solver was found. A speedup above unity favors the model.
- **Job, rows, invalid, warnings, commit.** A job is one scheduler allocation on one graphics processor (GPU). Each trajectory includes a timed repetition where relevant. Invalid trajectories fail the numerical gate. Compressed rows count residual coordinates after projection. Warnings count host thread placement failures. The commit identifies the staged source version.
