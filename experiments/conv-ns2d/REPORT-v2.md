# Two-dimensional Navier–Stokes at paper scale

This report gives the v2 convergence, cost and accuracy-matched results for the periodic vortex pair. Estimates are final for the registered cohort except where marked descriptive or provisional.

## Findings

- In the post-data floor check at widths 32, 64, 96, 128, GAL medians are 0.07804%, 0.01472%, 0.01051%, 0.01055%. The converged width slope is -1.499 [-2.312, -0.613]. LSPG medians are 0.0827%, 0.01308%, 0.01046%, 0.0104%. The converged width slope is -1.539 [-2.419, -0.574].
- At width 64, dense-time speedups are 0.08524× [0.07267, 0.09265] for median matching, 0.07284× [0.06978, 0.07586] for worst-case matching and 0.08524× [0.07267, 0.09265] for both. A ratio below unity means the classical query is cheaper.
- Spectral spatial error decays from 8.62e-03 to 1.18e-12. Time orders by self-convergence are 2.005 [2.002, 2.008] for CN/AB and 2.001 [2.000, 2.001] for FD. The FD space order is 1.993 [1.987, 2.001].
- 8 of 8 output-mesh fits are flat. 64 of 64 tested halving pairs qualify. At width 64, tight orders are 2.000 [2.000, 2.001] for GAL and 1.899 [1.779, 1.997] for LSPG.
- The throughput-qualified exponents against grid points are 0.979 [0.976, 0.980] for the spectral solver, 0.823 [0.794, 0.828] for the full model and 0.909 [0.895, 0.915] for decoding.
- Descriptive slopes against quadrature point count in width order are -8.763 [-8.918, -8.557], -9.168 [-9.349, -9.024], -9.503 [-9.636, -9.317], -9.580 [-9.780, -9.274].

**Pilot only.** The [v1 report](REPORT-v1.md) and [entry](LAB-LOG-ENTRY-v1.md) remain archived. Its widths 8, 16, 32 gave GAL medians 2.54%, 1.72%, 1.73%. The small-grid spectral exponent 0.2572 [0.2570, 0.2577] includes launch latency. Neither pilot cohort nor timing data enter the new fits.

![Error, cost, and matching by bank width and mesh](v2/checks/study.png)

## Experiment and intervals

Two smooth co-rotating vortices evolve on a periodic unit square through $T=0.2$. The viscosity is log-uniform on $[0.002, 0.01]$. The bank uses 512 training cases and the study uses 16 separate evaluation cases. Training, network and evaluation seeds are 2026121801, 2026121802 and 2026121803. Outside matching, each score is the largest velocity error over 5 evolved outputs, divided by the initial reference norm.

$$ e=\max_{j>0}\frac{\lVert u(t_j)-u_{\rm ref}(t_j)\rVert_2}{\lVert u_{\rm ref}(0)\rVert_2}. $$

Brackets give paired 95% percentile intervals from 2000 case resamples, seed 20261211. Slopes use log medians against the log of the stated variable. Outliers exceed 3 times their cell median and remain included. Each fit uses cases valid across its full comparison. Lists follow the stated order of levels. The [design](DESIGN-v2.md) and [numerical settings](v2/study.json) identify all registered rules.

## Q1. How quickly do the full-order solvers converge?

At 1600 steps the Fourier solver uses the strict two-thirds rule and a reference with 128 nodes per side. The spatial decay is spectral and has no fixed power-law order. The coarse solver restricts that grid's input to 32 nodes per side, evolves it and pads the output back.

| Grid side | Mode cutoff per axis | Median error [95% CI] | Maximum | Outliers | Reference flags |
|---|---|---|---|---|---|
| 16 | 5 | 8.62e-03 [5.94e-03, 1.50e-02] | 1.77e-02 | 0 | 0 |
| 24 | 7 | 1.54e-03 [7.87e-04, 3.49e-03] | 4.85e-03 | 1 | 0 |
| 32 | 10 | 1.11e-04 [4.20e-05, 3.70e-04] | 7.21e-04 | 5 | 0 |
| 48 | 15 | 1.87e-06 [4.66e-07, 1.25e-05] | 4.27e-05 | 7 | 0 |
| 64 | 21 | 9.32e-09 [1.33e-09, 1.83e-07] | 1.05e-06 | 7 | 0 |
| 96 | 31 | 1.18e-12 [5.10e-14, 1.98e-10] | 1.86e-09 | 7 | 5 |
| coarse 32 | 10 | 1.11e-04 [4.20e-05, 3.70e-04] | 7.21e-04 | 5 | 0 |

Refining the reference grid to 192 changes the velocity by 6.41e-16 [5.13e-16, 8.59e-14] in the median (maximum 1.66e-12). Doubling the step count gives 1.14e-07 [9.52e-08, 1.58e-07] (maximum 1.79e-07). The absolute warning threshold is 1.00e-05.

The finite-difference comparator uses the September Arakawa scheme and implicit midpoint, solved with Newton–BiCGStab. The largest relative nonlinear residual was 9.95e-12. The spatial fit uses the finest 3 grids at 640 steps. Time fits use the 128 grid and each solver's own fine solution (1600 and 640 steps respectively).

| Registered fit | Steps or grid sides | Median errors | Outliers | Adjacent orders in fit | Order [95% CI] |
|---|---|---|---|---|---|
| CN/AB time | 80, 160, 320, 640 | 6.11e-05, 1.51e-05, 3.66e-06, 7.99e-07 | 0, 0, 0, 0 | 2.02, 2.05, 2.19 | 2.082 [2.080, 2.084] |
| FD space | 16, 32, 64, 128 | 6.19e-02, 1.65e-02, 4.16e-03, 1.04e-03 | 0, 0, 0, 0 | 1.99, 2.00 | 1.993 [1.987, 2.001] |
| FD time | 20, 40, 80, 160 | 1.79e-04, 4.45e-05, 1.10e-05, 2.62e-06 | 0, 0, 0, 0 | 2.00, 2.02, 2.07 | 2.0295 [2.0291, 2.0298] |

Reference flags by level count cases where refinement exceeds the smaller of 1.00e-05 and 1% of the observed error. Spectral time has 0, 0, 16, 16 and FD space has 0, 0, 0, 0. The FD time comparison has no separate finer reference check.

**Registered sensitivity.** At step counts 320, 640 the reference time difference exceeds 1% of the median CN/AB error. A finite comparison step can steepen the apparent order. For a separate check, the following fits compare adjacent trajectories directly, using their coarser time step.

| Solver | Median self-distances | Adjacent orders | Time order [95% CI] |
|---|---|---|---|
| CN/AB | 4.60e-05, 1.15e-05, 2.86e-06 | 2.01, 2.00 | 2.005 [2.002, 2.008] |
| FD midpoint | 1.34e-04, 3.35e-05, 8.38e-06 | 2.00, 2.00 | 2.001 [2.000, 2.001] |

### How the bank was trained

Each of 512 trajectories contributes 21 snapshots including the initial condition. We center by kinetic energy and normalize by initial velocity norm, then keep the leading 512 singular components. Fixed Fourier features through frequency 4 feed 4 SiLU layers of width 512. The scalar-potential curls are projected to divergence-free modes through 15 per axis. This combines the original paper architecture with the later dense sampling. The periodic product initialization is specific to this port.

Adam ran for 1000 updates at learning rate 1.00e-09. The two L-BFGS phases stopped on relative objective reduction after 4, 1 iterations. The initialization already accounts for much of the fit. The table separates squared projection loss, energy above frequency 10 and squared orthogonality error. The latter enters the final objective with weight 0.01.

| Training stage | Projection loss | High energy | Orthogonality error |
|---|---|---|---|
| initial | 3.54e-08 | 9.06e-10 | 2.45e-25 |
| Adam | 3.51e-08 | 4.23e-10 | 1.09e-05 |
| LBFGS-0 | 3.51e-08 | 4.23e-10 | 1.09e-05 |
| QR | 3.51e-08 | 4.23e-10 | 1.02e-24 |
| LBFGS-1 | 3.51e-08 | 4.23e-10 | 4.55e-15 |

After QR, a singular value decomposition orders normalized projected training snapshots. POD gives a training-only lower bound at the same retained band. The following errors are relative root-sum-squares over training snapshots. Each prefix uses the first multiple of four covering 98% of the energy of every column. The full tested tensor uses 9216 off-mesh Gauss points by default.

| Width | POD error | Neural error | Tests | Minimum coverage | Finest tensor discrepancy |
|---|---|---|---|---|---|
| 32 | 0.05657% | 0.05905% | 392 | 98.009% | 1.29e-13 |
| 64 | 0.006511% | 0.01962% | 516 | 98.2391% | 1.30e-13 |
| 96 | 0.001382% | 0.01877% | 628 | 100% | 1.24e-13 |
| 128 | 0.000371% | 0.01874% | 628 | 100% | 1.16e-13 |

## Q2. Does a finer output grid improve the model?

On grid sides 64, 128, 256, 512, we reprojected the input and decoded the same bank. Each grid has its own spectral reference. Step-halving differences have medians 1.14e-07, 1.14e-07, 1.14e-07, 1.14e-07 and maxima 1.79e-07, 1.79e-07, 1.79e-07, 1.79e-07. The model takes 40 production steps. Flat requires the entire interval in $[-0.1,0.1]$ for the slope in $h=1/N$. Reference flags count cases over the smaller of 1.00e-05 and 1% of model error.

| Width / form | Cases | Median error | Outliers | Reference flags | Adjacent slopes | Slope [95% CI] | Flat |
|---|---|---|---|---|---|---|---|
| 32/GAL | 16 | 0.0782%, 0.0782%, 0.0782%, 0.0782% | 0, 0, 0, 0 | 0, 0, 0, 0 | 3.08e-11, -7.34e-14, 6.45e-14 | 9.24e-12 [-2.99e-12, 4.79e-09] | yes |
| 32/LSPG | 16 | 0.077948%, 0.077948%, 0.077948%, 0.077948% | 0, 0, 0, 0 | 0, 0, 0, 0 | 3.01e-11, 1.01e-14, 2.29e-14 | 9.04e-12 [-8.37e-12, 4.83e-09] | yes |
| 64/GAL | 16 | 0.0155%, 0.0155%, 0.0155%, 0.0155% | 2, 2, 2, 2 | 0, 0, 0, 0 | -7.29e-10, 5.62e-14, 3.33e-14 | -2.19e-10 [-4.56e-10, 2.12e-08] | yes |
| 64/LSPG | 16 | 0.015443%, 0.015443%, 0.015443%, 0.015443% | 2, 2, 2, 2 | 0, 0, 0, 0 | -7.27e-10, 9.61e-16, 1.80e-13 | -2.18e-10 [-4.56e-10, 2.14e-08] | yes |
| 96/GAL | 16 | 0.011505%, 0.011505%, 0.011505%, 0.011505% | 4, 4, 4, 4 | 0, 0, 0, 0 | 2.16e-09, 9.19e-14, -1.88e-13 | 6.49e-10 [-1.41e-09, 2.47e-08] | yes |
| 96/LSPG | 16 | 0.011272%, 0.011272%, 0.011272%, 0.011272% | 4, 4, 4, 4 | 0, 0, 0, 0 | 2.26e-09, 1.52e-13, -1.18e-13 | 6.77e-10 [-1.44e-09, 2.50e-08] | yes |
| 128/GAL | 16 | 0.011531%, 0.011531%, 0.011531%, 0.011531% | 4, 4, 4, 4 | 0, 0, 0, 0 | 1.04e-10, -1.41e-13, 3.22e-14 | 3.11e-11 [-1.98e-09, 2.31e-08] | yes |
| 128/LSPG | 16 | 0.011286%, 0.011286%, 0.011286%, 0.011286% | 5, 5, 5, 5 | 0, 0, 0, 0 | 4.50e-10, 7.03e-14, -1.05e-13 | 1.35e-10 [-1.94e-09, 2.33e-08] | yes |

Every output grid resolves the retained bank frequencies. Refining the grid changes the sampled input and reference, while the space of candidate velocity fields stays fixed.

## Q3. What time order survives the tolerance check?

Midpoint step counts are 20, 40, 80, 160, 320. Production, tight and audit tolerances are 1.00e-07, 1.00e-09 and 1.00e-11. LSPG tests the column-normalized residual gradient. GAL solves the tangent equations with root residual scaled by column norms, time step and preceding state norm. The formal second-order expectation applies to Galerkin. LSPG orders are empirical.

Distance $d$ compares consecutive steps in physical coordinates. Contamination $s$ compares a solve with the next tighter solve. The threshold is 10 times the larger endpoint median of $s$. Each bootstrap draw repeats the comparison. Only passing distances enter the fit. The interval conditions on draws with at least two qualifying distances.

| Width / form / level | Cases | Median $d$ | Threshold | Qualified | Adjacent orders | Order [95% CI] | Short draws |
|---|---|---|---|---|---|---|---|
| 32/GAL/prod | 16 | 1.38e-04, 3.44e-05, 8.59e-06, 2.15e-06 | 2.52e-08, 4.81e-08, 9.76e-08, 9.76e-08 | YYYY | 2.00, 2.00, 2.00 | 2.0003 [1.9998, 2.0006] | 0% |
| 32/GAL/tight | 16 | 1.38e-04, 3.44e-05, 8.59e-06, 2.15e-06 | 2.78e-10, 1.98e-10, 3.27e-12, 2.04e-10 | YYYY | 2.00, 2.00, 2.00 | 2.0003 [1.9998, 2.0005] | 0% |
| 32/LSPG/prod | 16 | 1.39e-04, 3.68e-05, 1.31e-05, 4.25e-06 | 3.66e-09, 6.67e-09, 6.67e-09, 6.16e-09 | YYYY | 1.94, 1.78, 1.45 | 1.657 [1.503, 1.857] | 0% |
| 32/LSPG/tight | 16 | 1.39e-04, 3.68e-05, 1.31e-05, 4.26e-06 | 1.26e-11, 3.14e-11, 3.54e-11, 5.50e-11 | YYYY | 1.94, 1.78, 1.45 | 1.657 [1.503, 1.857] | 0% |
| 64/GAL/prod | 16 | 1.37e-04, 3.41e-05, 8.53e-06, 2.13e-06 | 3.17e-08, 2.62e-07, 2.86e-07, 2.86e-07 | YYYY | 2.00, 2.00, 2.00 | 2.0003 [1.9998, 2.0008] | 0% |
| 64/GAL/tight | 16 | 1.37e-04, 3.41e-05, 8.53e-06, 2.13e-06 | 3.64e-10, 2.70e-10, 1.12e-10, 1.66e-10 | YYYY | 2.00, 2.00, 2.00 | 2.000 [2.000, 2.001] | 0% |
| 64/LSPG/prod | 16 | 1.37e-04, 3.50e-05, 9.40e-06, 2.64e-06 | 4.30e-09, 3.39e-09, 4.65e-09, 5.17e-09 | YYYY | 2.00, 1.99, 1.94 | 1.899 [1.779, 1.997] | 0% |
| 64/LSPG/tight | 16 | 1.37e-04, 3.50e-05, 9.40e-06, 2.64e-06 | 2.27e-11, 2.37e-11, 3.22e-11, 3.34e-11 | YYYY | 2.00, 1.99, 1.94 | 1.899 [1.779, 1.997] | 0% |
| 96/GAL/prod | 16 | 1.37e-04, 3.41e-05, 8.53e-06, 2.13e-06 | 5.69e-08, 3.92e-07, 5.86e-07, 5.86e-07 | YYYY | 2.00, 2.00, 2.00 | 2.000 [1.998, 2.001] | 0% |
| 96/GAL/tight | 16 | 1.37e-04, 3.41e-05, 8.53e-06, 2.13e-06 | 1.22e-09, 1.22e-09, 2.23e-10, 1.09e-09 | YYYY | 2.00, 2.00, 2.00 | 2.000 [2.000, 2.001] | 0% |
| 96/LSPG/prod | 16 | 1.38e-04, 3.58e-05, 1.00e-05, 2.66e-06 | 8.27e-09, 8.27e-09, 8.19e-09, 1.02e-08 | YYYY | 2.00, 1.99, 1.95 | 1.892 [1.738, 1.998] | 0% |
| 96/LSPG/tight | 16 | 1.38e-04, 3.58e-05, 1.00e-05, 2.66e-06 | 3.76e-11, 4.70e-11, 6.34e-11, 6.36e-11 | YYYY | 2.00, 1.99, 1.95 | 1.892 [1.738, 1.998] | 0% |
| 128/GAL/prod | 16 | 1.37e-04, 3.41e-05, 8.53e-06, 2.13e-06 | 1.17e-06, 1.20e-06, 1.29e-06, 1.29e-06 | YYYY | 2.00, 2.00, 2.00 | 2.000 [1.995, 2.001] | 0% |
| 128/GAL/tight | 16 | 1.37e-04, 3.41e-05, 8.53e-06, 2.13e-06 | 2.17e-09, 2.17e-09, 7.90e-10, 1.65e-09 | YYYY | 2.00, 2.00, 2.00 | 2.000 [2.000, 2.001] | 0% |
| 128/LSPG/prod | 16 | 1.38e-04, 3.57e-05, 1.00e-05, 2.66e-06 | 1.45e-08, 2.30e-08, 3.23e-08, 4.16e-08 | YYYY | 2.00, 1.99, 1.95 | 1.892 [1.726, 1.998] | 0% |
| 128/LSPG/tight | 16 | 1.38e-04, 3.57e-05, 1.00e-05, 2.66e-06 | 3.14e-11, 4.79e-11, 1.07e-10, 1.85e-10 | YYYY | 2.00, 1.99, 1.95 | 1.892 [1.726, 1.998] | 0% |

Adjacent orders are medians of case orders. An asterisk identifies an unqualified endpoint. The [fit archive](v2/checks/fits.json) includes all contamination medians and eligible cases.

## Q4. What error remains at each width?

**Registered comparison, descriptive.** At 320 tight steps the median errors changed little, but some trajectory distances from 160 steps exceeded 1% of the fine error. The original fits cannot establish the converged width rate.

| Form | Median errors by width | Distance / floor by width | Descriptive rate [95% CI] |
|---|---|---|---|
| GAL | 0.07804%, 0.01472%, 0.01051%, 0.01055% | 0.275%, 1.45%, 2.03%, 2.02% | -1.499 [-2.312, -0.613] |
| LSPG | 0.078%, 0.01471%, 0.01047%, 0.01051% | 0.546%, 1.8%, 2.54%, 2.53% | -1.501 [-2.313, -0.615] |

**Post-data extension V2-A1.** Compare 1280 against 640 steps at the original tolerances. The change in median error, trajectory distance and tight-to-audit contamination must each be below 1% of the fine median. The width rate includes changing test counts. A failed check makes the corresponding rate descriptive.

| Form | Width | Cases | Median error [95% CI] | Maximum | Outliers | Change / floor | Distance / floor | Solver / floor | Converged |
|---|---|---|---|---|---|---|---|---|---|
| GAL | 32 | 16 | 7.80e-04 [5.62e-04, 1.05e-03] | 0.14% | 0 | 9.78e-05% | 0.0172% | 4.41e-06% | yes |
| GAL | 64 | 16 | 1.47e-04 [8.98e-05, 3.43e-04] | 0.0659% | 2 | 0.00101% | 0.0905% | 0.000106% | yes |
| GAL | 96 | 16 | 1.05e-04 [4.32e-05, 3.47e-04] | 0.0689% | 5 | 0.000253% | 0.127% | 0.000258% | yes |
| GAL | 128 | 16 | 1.05e-04 [3.96e-05, 3.59e-04] | 0.0705% | 5 | 1.28e-05% | 0.126% | 0.000602% | yes |
| LSPG | 32 | 15 | 8.27e-04 [5.71e-04, 1.05e-03] | 0.14% | 0 | 0.022% | 0.0983% | 8.29e-07% | yes |
| LSPG | 64 | 15 | 1.31e-04 [8.98e-05, 3.99e-04] | 0.0659% | 4 | 0.0304% | 0.155% | 6.83e-06% | yes |
| LSPG | 96 | 15 | 1.05e-04 [4.32e-05, 4.08e-04] | 0.0688% | 5 | 0.102% | 0.226% | 7.24e-06% | yes |
| LSPG | 128 | 15 | 1.04e-04 [3.96e-05, 4.22e-04] | 0.0704% | 5 | 0.0956% | 0.216% | 3.14e-05% | yes |

| Form | All-width rate [95% CI] | Adjacent rates | Interpretation |
|---|---|---|---|
| GAL | -1.499 [-2.312, -0.613] | -2.4062, -0.8324, 0.0138 | converged |
| LSPG | -1.539 [-2.419, -0.574] | -2.6608, -0.5504, -0.0193 | converged |

**Exclusion.** At width 128, case 8 in LSPG missed the 1.00e-11 audit threshold at 1 of 1280 steps (peak normalized gradient 1.21e-11). We excluded that case from all LSPG width comparisons in the extension. The two methods therefore use different cohorts.

**Descriptive sensitivity.** On the same 15 cases, median errors by width are 0.08272%, 0.01308%, 0.01047%, 0.01041% for GAL and 0.0827%, 0.01308%, 0.01046%, 0.0104% for LSPG. The small difference at the widest bank gives little evidence that either method is more accurate.

The smallest median in this extension is 0.010404% at width 128 with LSPG, below the requested 0.1% target. The first-to-last reduction factors are 7.40×, 7.95× for GAL and LSPG. From width 96 to 128, the changes are 0.399%, -0.553%. The training projection errors also flatten at high width while the POD tail keeps shrinking. The measured rate describes this width range. The plateau makes extrapolation unreliable.

### Total error as the step count increases

| Width / form / level | Median error | Maximum | Outliers |
|---|---|---|---|
| 32/GAL/prod | 0.08236%, 0.0782%, 0.07806%, 0.07804%, 0.07804% | 0.14%, 0.14%, 0.14%, 0.14%, 0.14% | 0, 0, 0, 0, 0 |
| 32/GAL/tight | 0.08236%, 0.0782%, 0.07806%, 0.07804%, 0.07804% | 0.14%, 0.14%, 0.14%, 0.14%, 0.14% | 0, 0, 0, 0, 0 |
| 32/LSPG/prod | 0.08222%, 0.07795%, 0.07791%, 0.07797%, 0.078% | 0.14%, 0.14%, 0.14%, 0.14%, 0.14% | 0, 0, 0, 0, 0 |
| 32/LSPG/tight | 0.08222%, 0.07795%, 0.07791%, 0.07797%, 0.078% | 0.14%, 0.14%, 0.14%, 0.14%, 0.14% | 0, 0, 0, 0, 0 |
| 64/GAL/prod | 0.02362%, 0.0155%, 0.01478%, 0.01473%, 0.01472% | 0.0695%, 0.0659%, 0.0659%, 0.0659%, 0.0659% | 0, 2, 2, 2, 2 |
| 64/GAL/tight | 0.02362%, 0.0155%, 0.01478%, 0.01473%, 0.01472% | 0.0695%, 0.0659%, 0.0659%, 0.0659%, 0.0659% | 0, 2, 2, 2, 2 |
| 64/LSPG/prod | 0.02357%, 0.01544%, 0.01475%, 0.01471%, 0.01471% | 0.0677%, 0.0647%, 0.0652%, 0.0656%, 0.0657% | 0, 2, 2, 2, 2 |
| 64/LSPG/tight | 0.02357%, 0.01544%, 0.01475%, 0.01471%, 0.01471% | 0.0677%, 0.0647%, 0.0652%, 0.0656%, 0.0657% | 0, 2, 2, 2, 2 |
| 96/GAL/prod | 0.02344%, 0.01151%, 0.01057%, 0.01051%, 0.01051% | 0.072%, 0.0688%, 0.0688%, 0.0689%, 0.0689% | 1, 4, 5, 5, 5 |
| 96/GAL/tight | 0.02344%, 0.01151%, 0.01057%, 0.01051%, 0.01051% | 0.072%, 0.0688%, 0.0688%, 0.0689%, 0.0689% | 1, 4, 5, 5, 5 |
| 96/LSPG/prod | 0.02337%, 0.01127%, 0.01044%, 0.01044%, 0.01047% | 0.0687%, 0.0666%, 0.0676%, 0.0682%, 0.0686% | 0, 4, 5, 5, 5 |
| 96/LSPG/tight | 0.02337%, 0.01127%, 0.01044%, 0.01044%, 0.01047% | 0.0687%, 0.0666%, 0.0676%, 0.0682%, 0.0686% | 0, 4, 5, 5, 5 |
| 128/GAL/prod | 0.02345%, 0.01153%, 0.01061%, 0.01055%, 0.01055% | 0.0734%, 0.0703%, 0.0704%, 0.0704%, 0.0705% | 1, 4, 5, 5, 5 |
| 128/GAL/tight | 0.02345%, 0.01153%, 0.01061%, 0.01055%, 0.01055% | 0.0734%, 0.0703%, 0.0704%, 0.0704%, 0.0705% | 1, 4, 5, 5, 5 |
| 128/LSPG/prod | 0.02337%, 0.01129%, 0.01047%, 0.01048%, 0.01051% | 0.0698%, 0.068%, 0.0691%, 0.0698%, 0.0701% | 0, 5, 5, 5, 5 |
| 128/LSPG/tight | 0.02337%, 0.01129%, 0.01047%, 0.01048%, 0.01051% | 0.0698%, 0.068%, 0.0691%, 0.0698%, 0.0701% | 0, 5, 5, 5, 5 |

## Q5. When does grid size drive query cost?

Job 8411779 used one NVIDIA H200 and 4 cases. Each candidate had 3 timed repetitions per case. A block used at least 0.2 seconds of GPU burn-in after compilation. Block order used seed 2026121804. We take medians over repetitions, then cases. The full spectral solver uses 640 steps. LSPG uses width 64 at 40 production steps. Host-to-host timing includes input transfer and physical output transfer. Stage medians need not add up to the total median.

| Side | Spectral ms | Model ms | Project ms | Evolve ms | Decode ms | Spectral error | Model error | Outliers PS / model |
|---|---|---|---|---|---|---|---|---|
| 512 | 59.7 | 51.2 | 1.47 | 36.8 | 12.5 | 7.23e-05% | 0.0117% | 0 / 0 |
| 1024 | 211 | 71.5 | 2.64 | 36.7 | 32.4 | 7.23e-05% | 0.0117% | 0 / 0 |
| 1536 | 516 | 108 | 4.88 | 36.9 | 66 | 7.23e-05% | 0.0117% | 0 / 0 |
| 2048 | 828 | 157 | 8.82 | 36.9 | 111 | 7.23e-05% | 0.0117% | 0 / 0 |
| 2560 | 1.36e+03 | 218 | 15.6 | 37 | 166 | 7.23e-05% | 0.0117% | 0 / 0 |
| 3072 | 2.06e+03 | 295 | 21.1 | 36.7 | 237 | 7.23e-05% | 0.0117% | 0 / 0 |
| 3584 | 2.69e+03 | 410 | 67.9 | 36.7 | 309 | 7.23e-05% | 0.0117% | 0 / 0 |
| 4096 | 3.23e+03 | 473 | 28.2 | 36.7 | 404 | 7.23e-05% | 0.0117% | 0 / 0 |

Fit only the high-end contiguous range sustaining at least 70% of each path's peak observed grid throughput, with at least three levels. This is a throughput criterion for a complete path including transfers. It cannot measure occupancy of individual kernels. Evolution has fixed dimension and no mesh exponent.

| Path | Throughput by side (million grid points/s) | Qualifying sides | Exponent in $n=N^2$ [95% CI] |
|---|---|---|---|
| Spectral | 4.389, 4.966, 4.572, 5.063, 4.824, 4.577, 4.774, 5.201 | 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096 | 0.979 [0.976, 0.980] |
| Model | 5.125, 14.660, 21.877, 26.697, 30.086, 32.012, 31.352, 35.458 | 2048, 2560, 3072, 3584, 4096 | 0.823 [0.794, 0.828] |
| Project | 178.537, 397.165, 483.759, 475.564, 420.622, 447.330, 189.264, 594.670 | 4096 | insufficient saturated levels |
| Decode | 20.902, 32.410, 35.730, 37.621, 39.363, 39.901, 41.584, 41.537 | 1024, 1536, 2048, 2560, 3072, 3584, 4096 | 0.909 [0.895, 0.915] |

Across these sizes the evolution median ranges from 36.66 to 37.02 ms. Projection alone did not sustain the qualifying throughput for enough levels. At side 4096, decoding accounts for about 85.4% of the median query time. The main cost at that size is returning the velocity fields.

The separate step ladder holds the grid side at 128. Each fit uses the full registered step ladder. The step counts differ across methods.

| Path | Steps | Median ms | Outliers | Exponent in steps [95% CI] |
|---|---|---|---|---|
| PS total | 160, 320, 640, 1280 | 7.1, 13.1, 25.4, 50 | 0, 0, 0, 0 | 0.941 [0.934, 0.943] |
| model decode | 20, 40, 80, 160, 320 | 9.21, 9.12, 9.19, 9.13, 9.29 | 0, 0, 0, 0, 0 | 0.002 [0.001, 0.007] |
| model evolve | 20, 40, 80, 160, 320 | 19.3, 36.6, 66, 125, 240 | 0, 0, 0, 0, 0 | 0.905 [0.894, 0.911] |
| model project | 20, 40, 80, 160, 320 | 0.299, 0.342, 0.305, 0.359, 0.286 | 0, 0, 0, 0, 0 | -0.006 [-0.093, 0.076] |
| model total | 20, 40, 80, 160, 320 | 29, 46.2, 75.4, 135, 250 | 0, 0, 0, 0, 0 | 0.777 [0.751, 0.786] |

### Which classical query matches the model most cheaply?

Job 8411785 used one NVIDIA H100 PCIe. All 16 cases return 21 frames at side 128. The classical ladder crosses spectral sides 16, 20, 24, 28, 32, 40, 48, 64, 96, 128 with 20, 40, 60, 80, 120, 160, 240, 320 steps and FD sides 32, 64, 128 with 20, 40, 80 steps. Each configuration gets two warm calls and each timed block starts with GPU burn-in. Times use 5 repetitions per case. Each score uses the timed trajectory.

Largest error over evolved frames is computed first for each case. Eligible classical queries must match the median, the maximum, or both across cases. We discard solver failures, nonfinite results and any candidate with worst error greater than unity. Speedup equals the cheapest eligible classical median time divided by model median time. Case resampling repeats the selection with stability fixed and holds each case's repetition median fixed. Intervals condition on a match. Maxima describe this sample only.

#### Scoring at 20 evolved times

Of 89 classical candidates, 89 passed stability. All model queries use 40 production LSPG steps. The time to return all frames is the same for both scoring windows.

| Width | Model median | Model maximum | Outliers | Model ms | Failed cases |
|---|---|---|---|---|---|
| 32 | 0.07795% | 0.1398% | 0 | 32.3 | 0 |
| 64 | 0.01544% | 0.06468% | 2 | 55.3 | 0 |
| 96 | 0.01127% | 0.06659% | 4 | 83.2 | 0 |
| 128 | 0.01129% | 0.06798% | 5 | 127 | 0 |

| Width | Match | Cheapest | Median | Maximum | ms | Speedup [95% CI] | Unmatched draws | Best FD | FD speedup [95% CI] | Best PS |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | median | PS/128/40 | 0.02784% | 0.03897% | 4.03 | 0.1248× [0.1195, 0.1312] | 0 | none | no match | PS/128/40 |
| 32 | worst | PS/128/40 | 0.02784% | 0.03897% | 4.03 | 0.1248× [0.1196, 0.1312] | 0 | none | no match | PS/128/40 |
| 32 | joint | PS/128/40 | 0.02784% | 0.03897% | 4.03 | 0.1248× [0.1196, 0.1312] | 0 | none | no match | PS/128/40 |
| 64 | median | PS/128/60 | 0.01214% | 0.01721% | 4.71 | 0.08524× [0.07267, 0.09265] | 0 | none | no match | PS/128/60 |
| 64 | worst | PS/128/40 | 0.02784% | 0.03897% | 4.03 | 0.07284× [0.06978, 0.07586] | 0 | none | no match | PS/128/40 |
| 64 | joint | PS/128/60 | 0.01214% | 0.01721% | 4.71 | 0.08524× [0.07267, 0.09265] | 0 | none | no match | PS/128/60 |
| 96 | median | PS/128/80 | 0.006776% | 0.009653% | 5.04 | 0.06053× [0.04807, 0.08973] | 0 | none | no match | PS/128/80 |
| 96 | worst | PS/128/40 | 0.02784% | 0.03897% | 4.03 | 0.04838× [0.04693, 0.04973] | 0 | none | no match | PS/128/40 |
| 96 | joint | PS/128/80 | 0.006776% | 0.009653% | 5.04 | 0.06053× [0.04807, 0.08973] | 0 | none | no match | PS/128/80 |
| 128 | median | PS/128/80 | 0.006776% | 0.009653% | 5.04 | 0.03973× [0.03098, 0.05999] | 0 | none | no match | PS/128/80 |
| 128 | worst | PS/128/40 | 0.02784% | 0.03897% | 4.03 | 0.03176× [0.03077, 0.03331] | 0 | none | no match | PS/128/40 |
| 128 | joint | PS/128/80 | 0.006776% | 0.009653% | 5.04 | 0.03973× [0.03098, 0.05999] | 0 | none | no match | PS/128/80 |

#### Scoring at 5 evolved times

Of 89 classical candidates, 89 passed stability. All model queries use 40 production LSPG steps. The time to return all frames is the same for both scoring windows.

| Width | Model median | Model maximum | Outliers | Model ms | Failed cases |
|---|---|---|---|---|---|
| 32 | 0.07795% | 0.1398% | 0 | 32.3 | 0 |
| 64 | 0.01544% | 0.06468% | 2 | 55.3 | 0 |
| 96 | 0.01127% | 0.06659% | 4 | 83.2 | 0 |
| 128 | 0.01129% | 0.06798% | 5 | 127 | 0 |

| Width | Match | Cheapest | Median | Maximum | ms | Speedup [95% CI] | Unmatched draws | Best FD | FD speedup [95% CI] | Best PS |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | median | PS/128/40 | 0.0248% | 0.03872% | 4.03 | 0.1248× [0.06798, 0.1312] | 0 | none | no match | PS/128/40 |
| 32 | worst | PS/128/40 | 0.0248% | 0.03872% | 4.03 | 0.1248× [0.1196, 0.1312] | 0 | none | no match | PS/128/40 |
| 32 | joint | PS/128/40 | 0.0248% | 0.03872% | 4.03 | 0.1248× [0.1196, 0.1312] | 0 | none | no match | PS/128/40 |
| 64 | median | PS/128/60 | 0.01092% | 0.0171% | 4.71 | 0.08524× [0.07194, 0.09099] | 0 | none | no match | PS/128/60 |
| 64 | worst | PS/128/40 | 0.0248% | 0.03872% | 4.03 | 0.07284× [0.06978, 0.07586] | 0 | none | no match | PS/128/40 |
| 64 | joint | PS/128/60 | 0.01092% | 0.0171% | 4.71 | 0.08524× [0.07194, 0.09099] | 0 | none | no match | PS/128/60 |
| 96 | median | PS/128/60 | 0.01092% | 0.0171% | 4.71 | 0.05661× [0.04796, 0.08851] | 0 | none | no match | PS/128/60 |
| 96 | worst | PS/128/40 | 0.0248% | 0.03872% | 4.03 | 0.04838× [0.04693, 0.04973] | 0 | none | no match | PS/128/40 |
| 96 | joint | PS/128/60 | 0.01092% | 0.0171% | 4.71 | 0.05661× [0.04796, 0.08851] | 0 | none | no match | PS/128/60 |
| 128 | median | PS/128/60 | 0.01092% | 0.0171% | 4.71 | 0.03716× [0.03097, 0.0592] | 0 | none | no match | PS/128/60 |
| 128 | worst | PS/128/40 | 0.0248% | 0.03872% | 4.03 | 0.03176× [0.03077, 0.03331] | 0 | none | no match | PS/128/40 |
| 128 | joint | PS/128/60 | 0.01092% | 0.0171% | 4.71 | 0.03716× [0.03097, 0.0592] | 0 | none | no match | PS/128/60 |

At the dense times, the fastest solver meeting both thresholds was 8.0–25.2 times faster than LSPG across the widths. Every dense-time joint winner used the full output grid. A smaller spectral solve also has to restrict the input and interpolate the outputs. The ladder measures the combined cost and cannot separate the effect of those operations from differences in transform efficiency.

The smallest dense-time FD median is 0.1046% (FD/128/80). Its smallest worst-case error is 0.1739% (FD/128/80). A missing FD match means none of the tested FD configurations met that threshold. The large-grid fixed-step timings answer a different question and do not imply an accuracy-matched speedup at those sizes.

Every candidate, case-level timing repetition and resampled winner frequency is available in the [timed results](v2/runs/vmatch/archive/output/result.json) and [fit archive](v2/checks/fits.json).

## Q6. How many quadrature points are needed?

Compare each product Gauss order 24, 28, 32, 36, 40, 48, 64, 96 against 128 per axis. Fit all non-finest levels in $m=q^2$ at 80 tight LSPG steps. An asterisk flags a distance at or below the larger of 1.00e-13 and 10 times the tight-to-audit change. The descriptive fits mix quadrature decay and numerical floors.

| Width | Cases | Median distance to finest | Outliers | Descriptive slope [95% CI] |
|---|---|---|---|---|
| 32 | 16 | 5.96e-05, 5.32e-06, 4.14e-07, 2.20e-08, 1.99e-09, 2.11e-11*, 2.09e-14*, 2.65e-14* | 0, 0, 1, 2, 0, 3, 0, 0 | -8.763 [-8.918, -8.557] |
| 64 | 16 | 1.76e-04, 1.39e-05, 1.16e-06, 9.78e-08, 9.29e-09, 8.26e-11, 2.46e-14*, 2.97e-14* | 0, 1, 3, 3, 1, 7, 0, 0 | -9.168 [-9.349, -9.024] |
| 96 | 16 | 4.10e-04, 2.95e-05, 2.72e-06, 1.88e-07, 1.37e-08, 2.08e-10, 2.73e-14*, 2.80e-14* | 0, 2, 3, 3, 3, 7, 0, 0 | -9.503 [-9.636, -9.317] |
| 128 | 11 | 6.45e-04, 3.21e-05, 4.37e-06, 2.13e-07, 1.71e-08, 2.79e-10, 4.14e-14*, 2.79e-14* | 1, 4, 3, 3, 4, 4, 0, 0 | -9.580 [-9.780, -9.274] |

## Integrity and limits

Independent scoring reproduced 180,804 frame errors. The largest absolute difference was 7.35e-16. The smallest breaks under case swaps and time shifts were 1.03e+00 and 1.59e-02. Of 11,534 records, 6 failed validity. The v2 allocations consumed 0.9181 GPU-hours.

**Rejected jobs, V2-A2.** The first extension batch produced trajectories but its independent audit tried to open an absent copy of the bank in the output directory. We discarded the entire batch, corrected the checkpoint path and reran the same configurations. Only the reruns enter the post-data analysis. GPU accounting includes the failed allocations.

| Rejected attempt | Job | GPU | Seconds | Source commit |
|---|---|---|---|---|
| vflora | 8411980 | NVIDIA H100 PCIe | 59 | 9b2eacecd20f |
| vflorb | 8411981 | NVIDIA H100 PCIe | 98 | 9b2eacecd20f |
| vflorc | 8411982 | NVIDIA H100 PCIe | 146 | 9b2eacecd20f |
| vflord | 8411983 | NVIDIA H100 PCIe | 213 | 9b2eacecd20f |

The span job recorded 5 failed trajectories. These rows are excluded using the common-case rule. The table identifies every affected width, quadrature order and zero-based case.

| Trajectory | Failed steps |
|---|---|
| quad/128/24/13 | 4 |
| quad/128/24/14 | 5 |
| quad/128/24/15 | 6 |
| quad/128/24/4 | 3 |
| quad/128/24/7 | 2 |

Independent curl reconstruction differed by at most 9.16e-14. The maximum physical versus modal self-distance discrepancy was 5.65e-17. Reference time checks across the classical and span jobs differ by at most 0.00e+00. For large grids the physical score uses a padded spectral reference. The independent check uses retained coefficients plus discarded energy. Every job used one GPU, double precision and highest matrix multiplication precision. Job times include compilation and audit.

| Task | Job | GPU | Seconds | Rows | Invalid | Affinity warnings | Source commit |
|---|---|---|---|---|---|---|---|
| classical | 8411703 | NVIDIA A100-PCIE-40GB | 138 | 336 | 0 | 2 | e6ae905cbdc9 |
| flora | 8412023 | NVIDIA H100 PCIe | 62 | 96 | 0 | 0 | b9a0d4c31501 |
| florb | 8412024 | NVIDIA H100 PCIe | 97 | 96 | 0 | 0 | b9a0d4c31501 |
| florc | 8412025 | NVIDIA H100 PCIe | 146 | 96 | 0 | 0 | b9a0d4c31501 |
| flord | 8412026 | NVIDIA H100 PCIe | 215 | 96 | 1 | 0 | b9a0d4c31501 |
| match | 8411785 | NVIDIA H100 PCIe | 711 | 7440 | 0 | 0 | a50f00363a80 |
| scale | 8411779 | NVIDIA H200 | 707 | 300 | 0 | 0 | a50f00363a80 |
| span | 8411772 | NVIDIA H100 PCIe | 638 | 3072 | 5 | 0 | 340396b3f96a |
| train | 8411728 | NVIDIA H100 PCIe | 75 | 2 | 0 | 0 | 73e4c4ad42b5 |

Processor affinity warnings concern CPU binding. Logs and checksums remain under [runs](v2/runs). The [registered design](DESIGN-v2.md) and [source configuration](v2/study.json) give the complete cohort and method choices. Intervals cover case variation for one bank, horizon and vortex family. Training-seed effects, longer horizons and configurations outside the ladder remain open.

## Glossary

- **Case, side, cutoff, step.** A case fixes the vortex positions, strength and viscosity. A grid of side $N$ contains $N^2$ points. The cutoff is the largest retained integer frequency per coordinate. Steps divide the same time horizon into equal intervals.
- **Spectral or PS, CN/AB, coarse, FD.** PS evolves Fourier coefficients and removes frequencies that would fold back into retained modes. CN/AB pairs Crank–Nicolson diffusion with Adams–Bashforth advection. Coarse means evolving a restricted input and enlarging its output. FD uses nearby grid values, an Arakawa advection stencil and implicit midpoint. Newton and BiCGStab solve its nonlinear and linear systems.
- **Median, maximum, outliers, flags.** Errors are relative velocity distances. Median denotes the middle case and maximum the largest. Outliers count cases beyond the stated multiple of the median. Flags count cases in which the separate reference check was too large. A self-distance compares two computed solutions without assuming either is exact.
- **Bank, width, prefix, frame.** The bank is an ordered list of velocity fields. Its first $R'$ columns form a prefix of width $R'$. A frame is one output time or, in the moving-frame equations, the translating coordinate system.
- **SiLU, Adam, L-BFGS, QR, POD.** SiLU is the smooth neural activation. Adam and L-BFGS are gradient-based training algorithms. QR gives orthonormal columns. Proper orthogonal decomposition (POD) selects the best linear span for the training data in squared error. Projection loss measures the part outside the span. High energy measures fine-scale content. Orthogonality error measures departure from mutually perpendicular unit columns.
- **Tests, coverage, tensor, quadrature.** Tests are Fourier modes used to measure equation errors. Minimum coverage is the least fraction of a bank column's energy visible to the tests. A tensor stores interactions between columns. Its discrepancy compares two independent integration rules. Quadrature approximates an integral with weighted samples away from the output grid. Order $q$ is the number of Gauss points on each axis.
- **Form, level, threshold, qualified, short draws.** LSPG minimizes the squared tested residual. GAL sets its projection on allowed variations to zero. Levels specify solver stopping tolerances. Qualified pairs pass the contamination threshold. Short draws have too few passing distances to fit an order.
- **Floor, change, distance, solver.** The floor estimates the error left at the finest tight time step. The three checks compare the change of median error, the median distance between trajectories and the effect of tightening the solver, each divided by the floor.
- **Order, slope, exponent, rate, CI.** These log–log slopes measure the response to a change in grid spacing, step size, width, cost variable or point count. Adjacent values use successive levels. CI is a case-bootstrap confidence interval. A descriptive fit may include unresolved numerical error.
- **Project, evolve, decode, throughput.** Projection extracts the starting coefficients. Evolution advances them. Decoding produces grid velocities and returns them to the host. Times are in milliseconds (ms). Throughput divides grid points by elapsed seconds.
- **Match, joint, cheapest, speedup.** A match meets or improves an error threshold. Joint requires both median and maximum. Solver labels list scheme, side and steps. Cheapest means the lowest measured median time among eligible configurations. Unmatched draws count resamples in which no eligible solver was found. A speedup above unity favors the model.
- **Job, rows, invalid, warnings, commit.** A job is one scheduler allocation on one graphics processor (GPU). Each row is one saved trajectory including a timed repetition where relevant. Invalid rows fail the numerical gate. Affinity warnings count processor-binding messages. The commit identifies the staged source version.
