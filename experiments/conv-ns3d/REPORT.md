# Convergence and query cost for the original three-dimensional Navier–Stokes family

These results are final for the registered development study. Brackets give paired case-bootstrap intervals. Timing or convergence checks that limit a claim are identified beside the estimate.

- **Full order.** The registered CN/AB time order was 2.8730 [2.0470, 3.7928]. The three finest qualified steps gave 2.0095 [2.0047, 2.0117] (post-data sensitivity). The equal-step spectral errors at the two ends of the mode ladder were 3.51e-03 and 5.55e-14.
- **Output mesh.** The error slope in $h$ was 0.1256 [0.0002, 0.4228] (flatness not established). The median errors were 0.122%, 0.0909%, 0.0909%, 0.0909% in increasing mesh order.
- **Model time order.** For widths 48, 56, 64, the tight-solve orders were 1.7655 [1.6802, 1.9029] / 1.8775 [1.7931, 1.9231] / 1.9208 [1.8083, 1.9543].
- **Width.** The all-width rate was -1.2780 [-1.9072, -0.8995] (time and solver checks passed). The median errors at the finest step were 0.15%, 0.112%, 0.104%.
- **Query cost.** The fitted exponents in $n$ were 0.8206 [0.8196, 0.8229] (descriptive) for CN/AB, 0.0009 [0.0001, 0.0024] for reduced evolution, 0.8917 [0.8865, 0.8945] for decode and transfer, and 0.5766 [0.5618, 0.5832] for the complete model query. The post-data CN/AB repeat gave 0.8261 [0.8241, 0.8276] in $n$ and 0.5166 [0.5029, 0.5528] in step count.
- **Quadrature.** Distance to the finest shifted rule had finite-range slope -7.9960 [-8.2551, -7.2855] in $m$.

![Case medians for the six registered questions](curves.svg)

## What was held fixed

The unforced periodic two-vortex problem uses development seed 202609202, with 16 cases for the solver and quadrature study and the first 8 for mesh and timing. The frozen coordinate network trained on seed 202609201 supplies an ordered bank on $64^3$. The model fits the implicit midpoint residual jointly over the prefix coefficients and a moving frame. The smallest set of solenoidal Fourier tests seeing at least 98% of each column is compressed offline at relative singular-value cutoff 1e-06. The residual omits row scaling.

The error is $e=\max_{0<t\le T}\|u(t)-u_{\rm ref}(t)\|_2/\|u_{\rm ref}(0)\|_2$ with $T=0.2$. The time and width study uses every reduced step. Mesh comparisons use every 0.01 and timed queries use the five evolved fields. Fits use least squares on log medians and log abscissae. Each 95% interval uses 2000 paired case resamples with seed 20261211. The primary fits were registered before production. The amendments identify post-data analyses. Intervals describe case variation on this sample.

## Q1. Fourier resolution and time order

The spatial comparison pads each dealiased Fourier solution to $256^3$ at the same 800 steps. The table shows errors by mode count without a spatial power fit.

| $N$ | largest frequency per axis | cases | median error | 95% interval | worst error |
|---|---|---|---|---|---|
| 24 | 7 | 8 | 3.51e-03 | 2.30e-03, 1.23e-02 | 1.56e-02 |
| 32 | 10 | 8 | 3.62e-04 | 1.74e-04, 2.58e-03 | 3.65e-03 |
| 40 | 13 | 8 | 3.95e-05 | 1.39e-05, 5.94e-04 | 9.19e-04 |
| 48 | 15 | 8 | 9.17e-06 | 2.59e-06, 2.31e-04 | 3.77e-04 |
| 64 | 21 | 8 | 1.20e-07 | 1.67e-08, 1.45e-05 | 2.66e-05 |
| 96 | 31 | 8 | 1.11e-10 | 3.43e-12, 1.09e-07 | 3.24e-07 |
| 128 | 42 | 8 | 5.55e-14 | 6.40e-16, 3.83e-10 | 2.50e-09 |

The $64^3$ time reference used 1600 steps. Doubling them changed the solution by at most 7.29e-07. The order in $\Delta t$ was **2.8730 [2.0470, 3.7928]** using step counts 20, 40, 80, 160. Rows failing the reference check on any case are excluded from this fit.

| steps | median error | 95% interval | worst error | reference failures |
|---|---|---|---|---|
| 20 | 2.75e-02 | 3.65e-03, 2.77e-01 | 6.86e+00 | 0 |
| 40 | 9.27e-04 | 7.51e-04, 1.11e-03 | 3.85e-03 | 0 |
| 80 | 2.31e-04 | 1.87e-04, 2.75e-04 | 3.88e-04 | 0 |
| 160 | 5.72e-05 | 4.65e-05, 6.81e-05 | 9.62e-05 | 0 |
| 320 | 1.39e-05 | 1.13e-05, 1.65e-05 | 2.33e-05 | 16 |

The successive orders on the qualified points were 4.888, 2.008, 2.011. The large first drop makes the registered order sensitive to the coarsest step. Using only 40, 80, 160 steps gives **2.0095 [2.0047, 2.0117]** (post-data sensitivity, A2). The finer pairs are the more relevant evidence for second-order behavior.

The §7 comparison takes $64^3$ input, restricts it spectrally, then pads the result to that grid. The second-order solver is CN/AB on the same Fourier discretization. RK4 is the other integrator. There is no separate iterative full-order method in this problem. Each cell gives the median qualified error as a percentage. Parentheses count excluded cases, including any nonfinite trajectories.

### Second-order CN/AB

| $N$ | 20 steps | 25 steps | 40 steps | 50 steps | 60 steps | 80 steps |
|---|---|---|---|---|---|---|
| 24 | 0.936% | 0.893% | 0.861% | 0.857% | 0.855% | 0.853% |
| 28 | 0.447% | 0.325% | 0.265% | 0.257% | 0.254% | 0.252% |
| 32 | 0.419% | 0.27% | 0.16% | 0.148% | 0.143% | 0.14% |
| 40 | 0.436% | 0.248% | 0.0981% | 0.0634% | 0.0452% | 0.0306% |
| 42 | 0.436% | 0.248% | 0.0981% | 0.0634% | 0.0452% | 0.0306% |
| 44 | 0.608% | 0.243% | 0.0974% | 0.0624% | 0.0436% | 0.0253% |
| 46 | 0.912% | 0.243% | 0.096% | 0.0621% | 0.0432% | 0.0244% |
| 48 | 0.912% | 0.243% | 0.096% | 0.0621% | 0.0432% | 0.0244% |
| 64 | 2.75% | 0.606% | 0.0919% | 0.0587% | 0.0407% | 0.0228% |

### Fourth-order Runge–Kutta

| $N$ | 5 steps | 10 steps | 15 steps | 20 steps |
|---|---|---|---|---|
| 24 | 0.841% | 0.851% | 0.852% | 0.851% |
| 28 | 0.52% | 0.251% | 0.251% | 0.25% |
| 32 | 1.16% | 0.138% | 0.138% | 0.138% |
| 40 | 3.59e+03% (2 excluded, descriptive) | 0.0354% | 0.0467% (4 excluded, descriptive) | 0.0466% (4 excluded, descriptive) |
| 42 | 1.17e+04% | 0.0354% | 0.0467% (4 excluded, descriptive) | 0.0466% (4 excluded, descriptive) |
| 44 | 9.18e+06% (2 excluded, descriptive) | 0.0436% | 0.0278% (4 excluded, descriptive) | 0.0277% (4 excluded, descriptive) |
| 46 | 4.7e+05% (5 excluded, descriptive) | 0.0387% (1 excluded, descriptive) | 0.0262% (6 excluded, descriptive) | 0.026% (6 excluded, descriptive) |
| 48 | 4.57e+06% (4 excluded, descriptive) | 0.0394% | 0.0262% (6 excluded, descriptive) | 0.026% (6 excluded, descriptive) |
| 64 | 2.43e+32% (2 excluded, descriptive) | 104% (10 excluded, descriptive) | 0.105% (10 excluded, descriptive) | 2.61% (15 excluded, descriptive) |

Under post-data amendment A1, 18 comparator rows failed the score check. Nonfinite comparator trajectories totaled 13. Per-configuration intervals, maxima and exclusions are in `checks/fits.json`.

Passing the arithmetic and reference checks does not guarantee a useful solution. Some trajectories diverged. The post-data count above unit relative error (A2) includes every such observation in the reported medians.

| method | qualified | error above unity | worst qualified error | nonfinite | score mismatch | reference failures |
|---|---|---|---|---|---|---|
| cnab2 | 864 | 2 | 6.86e+00 | 0 | 0 | 0 |
| rk4 | 477 | 71 | 1.73e+128 | 13 | 18 | 68 |

## Q2. Error against output resolution

The full-width tight solution with 20 steps was sampled on each output grid. Each reference was solved natively with 800 steps and checked with twice as many. The slope in $h=1/N$ is **0.1256 [0.0002, 0.4228]** on 8 common cases (flatness not established). Flatness requires the entire interval inside $[-0.1,0.1]$.

| $N$ | initial median | evolved median | 95% interval | worst | max step check | max tail |
|---|---|---|---|---|---|---|
| 32 | 0.0384% | 0.122% | 0.0804%, 0.25% | 0.339% | 2.54e-06 | 9.16e-03 |
| 64 | 0.0385% | 0.0909% | 0.0745%, 0.13% | 0.198% | 2.53e-06 | 2.36e-04 |
| 128 | 0.0385% | 0.0909% | 0.0745%, 0.13% | 0.198% | 2.53e-06 | 1.38e-07 |
| 256 | 0.0385% | 0.0909% | 0.0745%, 0.13% | 0.198% | 2.53e-06 | 2.19e-14 |

Both fine grids passed the spectral-tail check. The tail is the fraction in norm outside 80% of the retained per-axis cutoff, maximized over cases and times. Its threshold is $10^{-5}$. These are same-grid errors, including on the coarsest mesh.

The coarsest mesh has the largest reference tail. The slope on side lengths 64, 128, 256 alone was -3.550e-12 [-1.33e-08, 1.79e-09] (post-data sensitivity, A3). The four-grid test remains primary.

## Q3. Time self-convergence

Step counts were 20, 40, 80, 160, 320. Stationarity tolerances were control 1e-10, prod 1e-07, tight 1e-09. A pair qualifies when the median distance at common evolved times satisfies $\tilde d\ge 10\max(\tilde s_{\rm coarse},\tilde s_{\rm fine})$. Each resample repeats this test. At least two qualifying pairs are needed. The order is empirical.

| width | level | valid cases | qualified | median pair orders | fitted order [95%] | short draws |
|---|---|---|---|---|---|---|
| 48 | prod | 16 | YYYY | 1.945, 1.842, 1.585 | 1.7655 [1.6802, 1.9029] | 0% |
| 48 | tight | 16 | YYYY | 1.945, 1.842, 1.585 | 1.7655 [1.6802, 1.9029] | 0% |
| 56 | prod | 16 | YYYY | 1.977, 1.924, 1.656 | 1.8775 [1.7931, 1.9231] | 0% |
| 56 | tight | 16 | YYYY | 1.977, 1.924, 1.656 | 1.8775 [1.7931, 1.9231] | 0% |
| 64 | prod | 16 | YYYY | 1.986, 1.949, 1.690 | 1.9208 [1.8083, 1.9543] | 0% |
| 64 | tight | 16 | YYYY | 1.986, 1.949, 1.690 | 1.9208 [1.8083, 1.9543] | 0% |

Each Y denotes a qualified pair in coarse-to-fine order. A dagger marks an order using an unqualified distance. Short draws have too few pairs. The interval uses the remaining draws.

| width | level | median distances | ten times larger endpoint contamination |
|---|---|---|---|
| 48 | prod | 2.49e-04, 6.29e-05, 1.63e-05, 6.61e-06 | 1.53e-09, 1.53e-09, 7.65e-10, 2.72e-10 |
| 48 | tight | 2.49e-04, 6.29e-05, 1.63e-05, 6.61e-06 | 1.91e-11, 8.48e-13, 3.18e-12, 3.85e-11 |
| 56 | prod | 2.52e-04, 6.36e-05, 1.64e-05, 5.16e-06 | 1.90e-09, 1.90e-09, 7.04e-10, 3.17e-10 |
| 56 | tight | 2.52e-04, 6.36e-05, 1.64e-05, 5.16e-06 | 1.60e-11, 0.00e+00, 2.35e-12, 2.56e-11 |
| 64 | prod | 2.52e-04, 6.31e-05, 1.59e-05, 4.72e-06 | 2.70e-09, 2.70e-09, 1.82e-09, 7.32e-10 |
| 64 | tight | 2.52e-04, 6.31e-05, 1.59e-05, 4.72e-06 | 1.31e-11, 3.45e-12, 3.40e-12, 1.68e-11 |

## Q4. Width and the remaining error

The all-width log slope at 320 steps is **-1.2780 [-1.9072, -0.8995]** on 16 cases (time and solver checks passed). Both the median error change and the median displacement after tightening the solve must be less than 1% of the finest tight error. All prefixes selected the same test count. The compression rank varied.

| width | tests | retained rows | median error | change | anchor distance | solver share | passed |
|---|---|---|---|---|---|---|---|
| 48 | 35432 | 226 | 0.15% | 0.00995% | 6.61e-06 | 2.57e-07% | yes |
| 56 | 35432 | 255 | 0.112% | 0.137% | 5.16e-06 | 2.28e-07% | yes |
| 64 | 35432 | 279 | 0.104% | 0.111% | 4.72e-06 | 1.61e-07% | yes |

| width | level | median error by increasing step count | worst error | valid cases |
|---|---|---|---|---|
| 48 | prod | 0.151%, 0.15%, 0.15%, 0.15%, 0.15% | 0.281%, 0.281%, 0.281%, 0.281%, 0.282% | 16, 16, 16, 16, 16 |
| 48 | tight | 0.151%, 0.15%, 0.15%, 0.15%, 0.15% | 0.281%, 0.281%, 0.281%, 0.281%, 0.282% | 16, 16, 16, 16, 16 |
| 56 | prod | 0.112%, 0.111%, 0.112%, 0.112%, 0.112% | 0.217%, 0.217%, 0.218%, 0.218%, 0.218% | 16, 16, 16, 16, 16 |
| 56 | tight | 0.112%, 0.111%, 0.112%, 0.112%, 0.112% | 0.217%, 0.217%, 0.218%, 0.218%, 0.218% | 16, 16, 16, 16, 16 |
| 64 | prod | 0.103%, 0.104%, 0.104%, 0.104%, 0.104% | 0.198%, 0.197%, 0.198%, 0.198%, 0.198% | 16, 16, 16, 16, 16 |
| 64 | tight | 0.103%, 0.104%, 0.104%, 0.104%, 0.104% | 0.198%, 0.197%, 0.198%, 0.198%, 0.198% | 16, 16, 16, 16, 16 |

## Q5. Warm query cost

Primary times came from job 8408756 on one NVIDIA H200. Each query returns six fields to the host. The mesh ladder uses 160 CN/AB steps on native input and 20 model steps with fixed $64^3$ input. These slopes describe scaling under different input and step contracts. The step ladder uses $64^3$ for both. We retain all 5 repetitions and take the median of per-case medians.

### Grid points

Mesh side lengths in order are 32, 64, 128, 256.

| method | stage | cases | median times (ms) | slope [95%] | max drift | outliers / calls | reference failures | status |
|---|---|---|---|---|---|---|---|---|
| fom | query | 8 | 16.4, 48.6, 339, 2.54e+03 | 0.8206 [0.8196, 0.8229] | 1.024 | 0 / 160 | 160 | descriptive |
| model | input | 8 | 3.03, 3.29, 3.1, 3.1 | 0.0001 [-0.0253, 0.0159] | 1.055 | 0 / 160 | 0 | qualified |
| model | evolve | 8 | 11.5, 11.6, 11.6, 11.6 | 0.0009 [0.0001, 0.0024] | 1.055 | 0 / 160 | 0 | qualified |
| model | decode | 8 | 2.39, 10.2, 76.5, 589 | 0.8917 [0.8865, 0.8945] | 1.055 | 0 / 160 | 0 | qualified |
| model | query | 8 | 17, 25.4, 91.3, 604 | 0.5766 [0.5618, 0.5832] | 1.055 | 0 / 160 | 0 | qualified |

### Step count

Step counts in order are 20, 40, 80, 160.

| method | stage | cases | median times (ms) | slope [95%] | max drift | outliers / calls | reference failures | status |
|---|---|---|---|---|---|---|---|---|
| fom | query | 8 | 17.1, 21.9, 30.9, 48.6 | 0.5018 [0.4908, 0.5150] | 1.085 | 0 / 160 | 40 | descriptive |
| model | input | 8 | 3.29, 3.39, 3.3, 3.39 | 0.0089 [-0.0339, 0.0273] | 1.040 | 1 / 160 | 0 | qualified |
| model | evolve | 8 | 11.6, 19, 36.9, 72.3 | 0.8885 [0.8299, 0.9145] | 1.040 | 0 / 160 | 0 | qualified |
| model | decode | 8 | 10.2, 10.2, 10.5, 10.2 | 0.0014 [-0.0118, 0.0131] | 1.040 | 0 / 160 | 0 | qualified |
| model | query | 8 | 25.4, 32.6, 50.4, 85.7 | 0.5898 [0.5755, 0.6125] | 1.040 | 0 / 160 | 0 | qualified |

Input includes upload and projection. Decode includes host transfer. Query is the measured elapsed time. Drift compares the first and last round medians of complete queries as larger divided by smaller. Drift above 1.10 or any unresolved timed error makes the associated fit descriptive. Outliers exceed twice their case median. Each timed call supplied its own accuracy measurement.

The near-zero evolution slope reflects a fixed reduced solve. The larger fields still have to be formed and transferred. At the largest output size this accounts for most of the complete model latency. The different step counts and input resolutions preclude an equal-accuracy speedup claim from these ladders.

### Post-data confirmation with a finer reference (A3)

The original reference check failed for every full-order call at 160 steps. Job 8410670 repeated the whole panel on a single NVIDIA H200 with 1600 reference steps checked against 3200. The largest half-step discrepancy was 6.34e-07. The maximum absolute change in a model error was 3.43e-07. Both fine-grid tail checks passed. Each timing slope uses only this repeat allocation.

| axis | method | stage | cases | median times (ms) | slope [95%] | max drift | outliers / calls | reference failures | status |
|---|---|---|---|---|---|---|---|---|---|
| n | fom | query | 8 | 15.9, 48.2, 338, 2.56e+03 | 0.8261 [0.8241, 0.8276] | 1.040 | 0 / 160 | 0 | qualified |
| n | model | input | 8 | 2.93, 3.23, 3.07, 2.93 | -0.0024 [-0.0701, 0.0061] | 1.013 | 0 / 160 | 0 | qualified |
| n | model | evolve | 8 | 11.5, 11.5, 11.5, 11.5 | 0.0004 [-0.0001, 0.0009] | 1.013 | 0 / 160 | 0 | qualified |
| n | model | decode | 8 | 2.35, 9.6, 77.6, 592 | 0.8985 [0.8929, 0.9055] | 1.013 | 0 / 160 | 0 | qualified |
| n | model | query | 8 | 17.1, 24.7, 92, 607 | 0.5782 [0.5686, 0.5892] | 1.013 | 0 / 160 | 0 | qualified |
| steps | fom | query | 8 | 16.6, 20.5, 29.9, 48.2 | 0.5166 [0.5029, 0.5528] | 1.059 | 0 / 160 | 0 | qualified |
| steps | model | input | 8 | 3.23, 3.16, 3.3, 3.2 | 0.0031 [-0.0182, 0.0298] | 1.032 | 1 / 160 | 0 | qualified |
| steps | model | evolve | 8 | 11.5, 18.8, 36.5, 71.9 | 0.8877 [0.8315, 0.9156] | 1.032 | 0 / 160 | 0 | qualified |
| steps | model | decode | 8 | 9.6, 10, 10.1, 9.95 | 0.0174 [-0.0210, 0.0328] | 1.032 | 0 / 160 | 0 | qualified |
| steps | model | query | 8 | 24.7, 31.9, 49.8, 84.9 | 0.5984 [0.5879, 0.6280] | 1.032 | 0 / 160 | 0 | qualified |

## Q6. Shifted off-mesh quadrature

At full width with 20 tight steps the fitted slope in $m$ was **-7.9960 [-8.2551, -7.2855]** over 16 cases. The fixed compressed test space isolates changes in quadrature. The finest rule has $64^3$ shifted points. Its tested tensor agreed with the original grid tensor to 7.72e-16 relative. The finite Fourier series is integrated exactly once the rule resolves all product modes. This slope describes only the sampled range.

| points $m$ | median to finest | worst to finest | median to next | successive slope |
|---|---|---|---|---|
| 32768 | 4.11e-06 | 1.94e-05 | 4.67e-06 | -4.944 |
| 46656 | 7.17e-07 | 3.30e-06 | 7.16e-07 | -8.620 |
| 64000 | 4.70e-08 | 3.70e-07 | 4.68e-08 | -9.691 |
| 85184 | 2.94e-09 | 2.87e-08 | 3.07e-09 | -6.967 |
| 110592 | 4.78e-10 | 4.60e-09 | 4.75e-10 | -9.647 |
| 140608 | 4.71e-11 | 3.13e-10 | 4.71e-11 | — |

## Verification and limits

Job 8408757 (core1, 123 GPU-seconds) stopped when two norm calculations differed by 3.0518e-05 on an unidentified classical candidate. Its measurements are excluded. Amendment A1 retained the same rejection threshold and allowed the retry to finish other candidates. The retry excluded 18 comparator observations for score disagreement, 13 for nonfinite values and 68 for reference uncertainty.

The jobs used 2687 allocated GPU-seconds (0.7464 GPU-hours). Independent reconstruction covered 1440 saved model trajectories. The largest model score discrepancy was 2.018e-15. Including classical comparisons that passed the arithmetic check, the maximum was 4.657e-10. The smallest discrepancies after swapping cases and shifting output times were 1.41e+00 and 6.26e-01. The largest absolute change from the archived matching development scores was 1.94e-16.

| attempt | job | GPU | source | seconds | rollouts | scores | max replay gap | swap | time shift | Jacobian gap |
|---|---|---|---|---|---|---|---|---|---|---|
| core2 | 8409752 | NVIDIA H100 PCIe | ed3358541c | 468 | 816 | 2321 | 4.66e-10 | 1.41e+00 | 6.26e-01 | 1.36e-11 |
| mesh1 | 8408756 | NVIDIA H200 | b0ecd2b382 | 916 | 312 | 680 | 5.31e-16 | 1.41e+00 | 6.26e-01 | 4.39e-12 |
| mesh2 | 8410670 | NVIDIA H200 | 454932f704 | 1180 | 312 | 680 | 4.82e-16 | 1.41e+00 | 6.26e-01 | 4.41e-12 |

Across 3 accepted jobs, 0 saved model rollouts missed stationarity, 0 model scores missed the reference check and 0 paired solves missed the tolerance check. 2 primary timing fits and 0 repeat fits are descriptive under the drift and accuracy rules. The reference limit is $\min(10^{-5},0.01e)$ and the solver check uses $\min(10^{-6},0.01e)$. Checks compare all frames with independent Fourier reconstruction from saved coefficients and accumulated translations. The swapped-case and shifted-time controls must each exceed $10^{-9}$. Acceptance binds the git sources, input bank, GPU logs, job identities, result JSON and coefficient files by SHA256.

Only development cases were used. Output sampling holds the projected bank fixed. The shifted quadrature is assembled offline. Transfer to new families, rebuilding the bank per mesh and the cost of direct online point evaluation remain open. The harder family was outside this registration.

## Glossary

- **Case and cohort** A case is one initial field and viscosity. The cohort is the set of cases tested together.
- **$N$, $n$, $h$** Points along one side, total grid points $N^3$, and grid spacing $1/N$.
- **Fourier cutoff** Largest retained frequency in each direction. Dealiasing removes frequencies whose products could wrap into the solution.
- **CN/AB and RK4** Crank–Nicolson diffusion with Adams–Bashforth advection, and fourth-order Runge–Kutta. FOM denotes the full grid solver.
- **Span and width** The solution is a linear combination of a prefix of the learned functions. Its width counts the functions.
- **Tests and retained rows** Smooth divergence-free fields measure the equation error. Compression keeps a smaller set of combinations of those measurements.
- **Step, anchor and level** A step advances time by $\Delta t$. The anchors are the two finest step sizes. Prod, tight and control denote increasingly strict solver tolerances.
- **Stationarity and contamination** Stationarity checks the normalized gradient of the residual objective. Contamination is the change after a tighter solve at the same step.
- **Distance and solver share** Maximum relative field difference over aligned evolved times. Solver share divides the tight-to-control distance by the finest error.
- **Median, worst and interval** Middle and largest observed values. Brackets give the middle 95% of estimates obtained by resampling cases with replacement.
- **Order and slope** Change in log error, distance or time per unit change in the log of the stated variable. A pair order uses consecutive distances.
- **Timing stages** Evolution advances coefficients and shifts. Decode forms output fields. A warm call uses compiled code and prepared operators.
- **Quadrature and tensor** A weighted sum over shifted points integrates advection. Its quadratic coefficients form the stored tensor.
- **Replay and Jacobian gaps** Largest score discrepancy on reconstruction and relative derivative discrepancy against finite differences. Swap and time shift are deliberate mismatches.
- **Qualified and descriptive** A qualified estimate passes the stated checks. A descriptive fit is shown with its limitation and cannot support a performance claim.
- **Provenance** The attempt identifies a job directory, source identifies its git revision, and seconds measure allocated GPU time. A dash means no estimate.
