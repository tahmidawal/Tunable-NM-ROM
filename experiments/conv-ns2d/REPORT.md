# Convergence and query cost for two-dimensional incompressible Navier–Stokes

The accepted Tufts jobs give final estimates for the registered vortex family and the labelled amendments. The original finest quadrature comparison remains provisional because its tensor check failed.

## Findings

- Spectral spatial error falls from 1.01e-02 to 8.34e-11. The registered CN/AB time order is 2.081 [2.080, 2.083] with measurable sensitivity to the finite reference. The post-data self-convergence check gives 2.004 [2.002, 2.006]. Finite differences give 1.995 [1.984, 2.002] in space and 2.0295 [2.0289, 2.0296] in time.
- Output-mesh error meets the flatness criterion for 6 of 6 settings. At width 32 the LSPG slope is 7.57e-11 [-2.81e-11, 2.19e-09].
- 48 of 48 halving pairs passed the solver check. At width 32, tight midpoint time orders are GAL 1.9998 [1.9995, 2.0001] and LSPG 0.977 [0.922, 0.986].
- At widths 8, 16, 32, the tight Galerkin medians are 2.54%, 1.72%, 1.73%. The all-width rate is -0.279 [-0.366, -0.254]. The median reaches its minimum at width 16.
- Cost exponents against grid points are 0.2572 [0.2570, 0.2577] for the spectral query, 0.050 [0.048, 0.053] for the model query, -0.001 [-0.001, 0.001] for evolution and 0.149 [0.147, 0.153] for decoding. Against step count the complete-query exponents are 0.916 [0.914, 0.916] for the spectral solver and 0.703 [0.694, 0.715] for the model.
- The descriptive quadrature slopes at widths 8, 16, 32 are -7.274 [-7.401, -7.148], -7.023 [-7.080, -6.923], -6.714 [-6.790, -6.624]. The final change in quadrature order strongly affects these slopes.

![Measured convergence and query times with paired case intervals](checks/ladders.png)

## Experiment and intervals

Two smooth co-rotating vortices evolve on a periodic unit square through $T=0.2$. The viscosity is log-uniform on $[0.002, 0.01]$. The bank uses 256 training cases and the study uses 16 separate evaluation cases. Training, network and evaluation seeds are 2026121701, 2026121702 and 2026121703. Each score is the largest velocity error over 5 evolved outputs, divided by the initial reference norm.

$$ e=\max_{j>0}\frac{\lVert u(t_j)-u_{\rm ref}(t_j)\rVert_2}{\lVert u_{\rm ref}(0)\rVert_2}. $$

Brackets give paired 95% percentile intervals from 2000 case resamples, seed 20261211. Slopes use log medians against the log of the stated variable. Outliers exceed 3 times their cell median and remain included. Each fit uses cases valid across its full comparison. Lists follow the stated order of levels. The [design](DESIGN.md) and [numerical settings](study.json) identify all registered rules.

## Q1. How quickly do the full-order solvers converge?

At 1600 steps the Fourier solver uses the strict two-thirds rule and a reference with 128 nodes per side. The spatial decay is spectral and has no fixed power-law order. The coarse solver restricts that grid's input to 32 nodes per side, evolves it and pads the output back.

| Grid side | Mode cutoff per axis | Median error [95% CI] | Maximum | Outliers | Reference flags |
|---|---|---|---|---|---|
| 16 | 5 | 1.01e-02 [8.30e-03, 1.51e-02] | 2.43e-02 | 0 | 0 |
| 24 | 7 | 2.35e-03 [1.52e-03, 3.50e-03] | 7.48e-03 | 1 | 0 |
| 32 | 10 | 2.87e-04 [1.38e-04, 4.18e-04] | 1.36e-03 | 1 | 0 |
| 48 | 15 | 8.71e-06 [2.45e-06, 2.20e-05] | 1.07e-04 | 4 | 0 |
| 64 | 21 | 1.26e-07 [1.81e-08, 4.80e-07] | 3.64e-06 | 5 | 0 |
| 96 | 31 | 8.34e-11 [3.45e-12, 4.12e-10] | 9.87e-09 | 7 | 2 |
| coarse 32 | 10 | 2.87e-04 [1.38e-04, 4.18e-04] | 1.36e-03 | 1 | 0 |

Refining the reference grid to 192 changes the velocity by 1.45e-14 [6.61e-16, 1.90e-13] in the median (maximum 1.61e-11). Doubling the step count gives 1.40e-07 [1.03e-07, 1.78e-07] (maximum 2.31e-07). The absolute warning threshold is 1.00e-05.

The finite-difference comparator uses the September Arakawa scheme and implicit midpoint, solved with Newton–BiCGStab. The largest relative nonlinear residual was 9.95e-12. The spatial fit uses the finest 3 grids at 640 steps. Time fits use the 128 grid and each solver's own fine solution (1600 and 640 steps respectively).

| Registered fit | Steps or grid sides | Median errors | Outliers | Adjacent orders in fit | Order [95% CI] |
|---|---|---|---|---|---|
| CN/AB time | 80, 160, 320, 640 | 7.47e-05, 1.85e-05, 4.47e-06, 9.78e-07 | 0, 0, 0, 0 | 2.02, 2.05, 2.19 | 2.081 [2.080, 2.083] |
| FD space | 16, 32, 64, 128 | 7.03e-02, 1.87e-02, 4.71e-03, 1.18e-03 | 0, 0, 0, 0 | 1.99, 2.00 | 1.995 [1.984, 2.002] |
| FD time | 20, 40, 80, 160 | 2.17e-04, 5.42e-05, 1.34e-05, 3.19e-06 | 0, 0, 0, 0 | 2.00, 2.02, 2.07 | 2.0295 [2.0289, 2.0296] |

Reference flags by level (A2) count cases where refinement exceeds the smaller of 1.00e-05 and 1% of the observed error. Spectral time has 0, 0, 16, 16 and FD space has 0, 0, 0, 0. The FD time comparison has no separate finer reference check.

**Post-data sensitivity, A1.** At step counts 320, 640 the reference time difference exceeds 1% of the median CN/AB error. A finite comparison step can steepen the apparent order. For a separate check, the following fits compare adjacent trajectories directly, using their coarser time step.

| Solver | Median self-distances | Adjacent orders | Time order [95% CI] |
|---|---|---|---|
| CN/AB | 5.62e-05, 1.40e-05, 3.50e-06 | 2.01, 2.00 | 2.004 [2.002, 2.006] |
| FD midpoint | 1.63e-04, 4.08e-05, 1.02e-05 | 2.00, 2.00 | 2.001 [1.999, 2.001] |

## Q2. Does a finer output grid improve the model?

The network takes periodic Fourier features through frequency 4, with SiLU hidden widths 128, 128. A scalar potential produces divergence-free velocity. The training projection loss on the retained band went from 7.09e-01 to 1.85e-04. The ordered bank retains frequencies through 12 per axis. Each prefix uses the first multiple of four with at least four tests per coefficient and at least 98% coverage of each column. The moving-frame solve uses all selected rows and a stored tensor assembled at 2304 off-mesh points.

| Width | Tests | Minimum coverage | Finest tensor discrepancy |
|---|---|---|---|
| 8 | 400 | 98.071% | 6.32e-14 |
| 16 | 464 | 98.04% | 5.22e-14 |
| 32 | 508 | 98.108% | 5.03e-14 |

On grid sides 64, 128, 256, 512, we reprojected the input and decoded the same bank. Each grid has its own spectral reference. Step-halving differences have medians 1.40e-07, 1.40e-07, 1.40e-07, 1.40e-07 and maxima 2.31e-07, 2.31e-07, 2.31e-07, 2.31e-07. The model takes 40 production steps. Flat requires the entire interval in $[-0.1,0.1]$ for the slope in $h=1/N$. Reference flags count cases over the smaller of 1.00e-05 and 1% of model error.

| Width / form | Cases | Median error | Outliers | Reference flags | Adjacent slopes | Slope [95% CI] | Flat |
|---|---|---|---|---|---|---|---|
| 8/GAL | 16 | 2.5406%, 2.5406%, 2.5406%, 2.5406% | 0, 0, 0, 0 | 0, 0, 0, 0 | 5.62e-11, -1.92e-15, -9.61e-16 | 1.69e-11 [-3.06e-11, 8.21e-10] | yes |
| 8/LSPG | 16 | 2.518%, 2.518%, 2.518%, 2.518% | 0, 0, 0, 0 | 0, 0, 0, 0 | 6.28e-11, -3.20e-16, -1.28e-15 | 1.88e-11 [-2.97e-11, 6.74e-10] | yes |
| 16/GAL | 16 | 1.723%, 1.723%, 1.723%, 1.723% | 0, 0, 0, 0 | 0, 0, 0, 0 | 1.41e-10, -6.41e-16, -1.28e-15 | 4.23e-11 [-6.81e-11, 1.76e-09] | yes |
| 16/LSPG | 16 | 1.7187%, 1.7187%, 1.7187%, 1.7187% | 0, 0, 0, 0 | 0, 0, 0, 0 | 1.58e-10, 2.08e-15, -2.24e-15 | 4.75e-11 [-5.73e-11, 1.77e-09] | yes |
| 32/GAL | 16 | 1.7272%, 1.7272%, 1.7272%, 1.7272% | 0, 0, 0, 0 | 0, 0, 0, 0 | 2.34e-10, 2.08e-15, -3.20e-15 | 7.03e-11 [-2.26e-11, 2.14e-09] | yes |
| 32/LSPG | 16 | 1.7203%, 1.7203%, 1.7203%, 1.7203% | 0, 0, 0, 0 | 0, 0, 0, 0 | 2.52e-10, 8.01e-16, -2.56e-15 | 7.57e-11 [-2.81e-11, 2.19e-09] | yes |

Every output grid resolves the retained bank frequencies. Refining the grid changes the sampled input and reference, while the space of candidate velocity fields stays fixed. The tiny fitted slopes should be read as flat within this family.

## Q3. What time order survives the tolerance check?

Midpoint step counts are 20, 40, 80, 160, 320. Production, tight and audit tolerances are 1.00e-07, 1.00e-09 and 1.00e-11. LSPG tests the column-normalized residual gradient. GAL solves the tangent equations with root residual scaled by column norms, time step and preceding state norm. The formal second-order expectation applies to Galerkin. LSPG orders are empirical.

Distance $d$ compares consecutive steps in physical coordinates. Contamination $s$ compares a solve with the next tighter solve. The threshold is 10 times the larger endpoint median of $s$. Each bootstrap draw repeats the comparison. Only passing distances enter the fit. The interval conditions on draws with at least two qualifying distances.

| Width / form / level | Cases | Median $d$ | Threshold | Qualified | Adjacent orders | Order [95% CI] | Short draws |
|---|---|---|---|---|---|---|---|
| 8/GAL/prod | 16 | 1.18e-04, 2.95e-05, 7.38e-06, 1.85e-06 | 1.52e-09, 2.20e-08, 3.30e-08, 3.30e-08 | YYYY | 2.00, 2.00, 2.00 | 1.9999 [1.9996, 2.0000] | 0% |
| 8/GAL/tight | 16 | 1.18e-04, 2.95e-05, 7.38e-06, 1.85e-06 | 0.00e+00, 0.00e+00, 5.17e-12, 8.09e-11 | YYYY | 2.00, 2.00, 2.00 | 1.9999 [1.9996, 2.0000] | 0% |
| 8/LSPG/prod | 16 | 5.52e-04, 2.92e-04, 1.50e-04, 7.65e-05 | 1.14e-08, 1.14e-08, 6.19e-09, 8.56e-10 | YYYY | 0.94, 0.97, 0.98 | 0.951 [0.941, 0.973] | 0% |
| 8/LSPG/tight | 16 | 5.52e-04, 2.92e-04, 1.50e-04, 7.65e-05 | 9.11e-11, 9.11e-11, 1.26e-10, 1.63e-10 | YYYY | 0.94, 0.97, 0.98 | 0.951 [0.941, 0.973] | 0% |
| 16/GAL/prod | 16 | 1.40e-04, 3.50e-05, 8.74e-06, 2.19e-06 | 6.15e-10, 2.87e-09, 5.40e-08, 5.40e-08 | YYYY | 2.00, 2.00, 2.00 | 1.9998 [1.9994, 2.0001] | 0% |
| 16/GAL/tight | 16 | 1.40e-04, 3.50e-05, 8.74e-06, 2.19e-06 | 2.14e-11, 0.00e+00, 1.35e-12, 4.52e-12 | YYYY | 2.00, 2.00, 2.00 | 1.9998 [1.9994, 2.0002] | 0% |
| 16/LSPG/prod | 16 | 5.76e-04, 2.96e-04, 1.51e-04, 7.63e-05 | 1.43e-08, 1.43e-08, 4.60e-09, 7.69e-10 | YYYY | 0.93, 0.96, 0.98 | 0.972 [0.936, 1.000] | 0% |
| 16/LSPG/tight | 16 | 5.76e-04, 2.96e-04, 1.51e-04, 7.63e-05 | 1.09e-10, 9.43e-11, 1.66e-10, 2.33e-10 | YYYY | 0.93, 0.96, 0.98 | 0.972 [0.936, 1.000] | 0% |
| 32/GAL/prod | 16 | 1.44e-04, 3.61e-05, 9.02e-06, 2.26e-06 | 1.97e-10, 2.11e-09, 6.75e-08, 6.75e-08 | YYYY | 2.00, 2.00, 2.00 | 1.9998 [1.9994, 2.0002] | 0% |
| 32/GAL/tight | 16 | 1.44e-04, 3.61e-05, 9.02e-06, 2.26e-06 | 4.35e-11, 0.00e+00, 0.00e+00, 4.30e-12 | YYYY | 2.00, 2.00, 2.00 | 1.9998 [1.9995, 2.0001] | 0% |
| 32/LSPG/prod | 16 | 6.74e-04, 3.43e-04, 1.74e-04, 8.84e-05 | 1.93e-08, 1.93e-08, 5.13e-09, 8.71e-10 | YYYY | 0.91, 0.95, 0.97 | 0.977 [0.922, 0.986] | 0% |
| 32/LSPG/tight | 16 | 6.74e-04, 3.43e-04, 1.74e-04, 8.84e-05 | 1.33e-10, 1.24e-10, 2.00e-10, 2.08e-10 | YYYY | 0.91, 0.95, 0.97 | 0.977 [0.922, 0.986] | 0% |

Galerkin shows second-order decay at every width. LSPG is close to first order even at tight tolerance. Adjacent orders are medians of case orders. An asterisk identifies a comparison with an unqualified distance. A two-distance fit gives a two-point slope. All endpoint contamination medians and eligible case IDs are in `checks/fits.json`.

## Q4. What error remains at each width?

At 320 tight steps, compare with 160 steps. The change in median error, trajectory distance and tight-to-audit contamination must each be below 1% of the fine median. The width rate includes changing test counts. Galerkin is the primary comparison.

| Form | Width | Cases | Median error [95% CI] | Maximum | Outliers | Change / floor | Distance / floor | Solver / floor | Converged |
|---|---|---|---|---|---|---|---|---|---|
| GAL | 8 | 16 | 2.54e-02 [2.19e-02, 3.12e-02] | 5.59% | 0 | 0.00123% | 0.00727% | 3.19e-08% | yes |
| GAL | 16 | 16 | 1.72e-02 [1.44e-02, 1.97e-02] | 3.83% | 0 | 0.00304% | 0.0127% | 2.62e-09% | yes |
| GAL | 32 | 16 | 1.73e-02 [1.49e-02, 1.90e-02] | 3.88% | 0 | 0.0028% | 0.0131% | 2.49e-09% | yes |
| LSPG | 8 | 16 | 2.54e-02 [2.19e-02, 3.12e-02] | 5.59% | 0 | 0.116% | 0.301% | 6.43e-08% | yes |
| LSPG | 16 | 16 | 1.72e-02 [1.44e-02, 1.97e-02] | 3.84% | 0 | 0.0323% | 0.443% | 1.35e-07% | yes |
| LSPG | 32 | 16 | 1.73e-02 [1.49e-02, 1.90e-02] | 3.89% | 0 | 0.0545% | 0.512% | 1.21e-07% | yes |

| Form | All-width rate [95% CI] | Adjacent rates | Interpretation |
|---|---|---|---|
| GAL | -0.279 [-0.366, -0.254] | -0.5608, 0.0036 | converged |
| LSPG | -0.278 [-0.366, -0.253] | -0.5596, 0.0033 | converged |

The improvement is concentrated in the first doubling. The median rises slightly from width 16 to 32 for both forms. The all-width fit therefore gives little guidance about further widening.

### Total error as the step count increases

| Width / form / level | Median error | Maximum | Outliers |
|---|---|---|---|
| 8/GAL/prod | 2.543%, 2.541%, 2.54%, 2.54%, 2.54% | 5.58%, 5.59%, 5.59%, 5.59%, 5.59% | 0, 0, 0, 0, 0 |
| 8/GAL/tight | 2.543%, 2.541%, 2.54%, 2.54%, 2.54% | 5.58%, 5.59%, 5.59%, 5.59%, 5.59% | 0, 0, 0, 0, 0 |
| 8/LSPG/prod | 2.501%, 2.518%, 2.528%, 2.534%, 2.537% | 5.67%, 5.63%, 5.61%, 5.6%, 5.59% | 0, 0, 0, 0, 0 |
| 8/LSPG/tight | 2.501%, 2.518%, 2.528%, 2.534%, 2.537% | 5.67%, 5.63%, 5.61%, 5.6%, 5.59% | 0, 0, 0, 0, 0 |
| 16/GAL/prod | 1.726%, 1.723%, 1.722%, 1.722%, 1.722% | 3.83%, 3.83%, 3.83%, 3.83%, 3.83% | 0, 0, 0, 0, 0 |
| 16/GAL/tight | 1.726%, 1.723%, 1.722%, 1.722%, 1.722% | 3.83%, 3.83%, 3.83%, 3.83%, 3.83% | 0, 0, 0, 0, 0 |
| 16/LSPG/prod | 1.72%, 1.719%, 1.72%, 1.721%, 1.721% | 3.96%, 3.9%, 3.86%, 3.85%, 3.84% | 0, 0, 0, 0, 0 |
| 16/LSPG/tight | 1.72%, 1.719%, 1.72%, 1.721%, 1.721% | 3.96%, 3.9%, 3.86%, 3.85%, 3.84% | 0, 0, 0, 0, 0 |
| 32/GAL/prod | 1.73%, 1.727%, 1.726%, 1.726%, 1.726% | 3.88%, 3.88%, 3.88%, 3.88%, 3.88% | 0, 0, 0, 0, 0 |
| 32/GAL/tight | 1.73%, 1.727%, 1.726%, 1.726%, 1.726% | 3.88%, 3.88%, 3.88%, 3.88%, 3.88% | 0, 0, 0, 0, 0 |
| 32/LSPG/prod | 1.72%, 1.72%, 1.723%, 1.724%, 1.725% | 4.04%, 3.96%, 3.92%, 3.9%, 3.89% | 0, 0, 0, 0, 0 |
| 32/LSPG/tight | 1.72%, 1.72%, 1.723%, 1.724%, 1.725% | 4.04%, 3.96%, 3.92%, 3.9%, 3.89% | 0, 0, 0, 0, 0 |

## Q5. Where does query time go?

All timing measurements came from job 8408839 on NVIDIA A100-PCIE-40GB. The first 8 cases have 5 repetitions each, randomized with seed 2026121704. Each call follows at least 0.2 seconds of GPU warmup. Report the median of per-case medians. Totals measure one host-to-host call with initial projection, evolution, returned fields and transfers. Stages synchronize inside that call. Decode includes the return transfer. Offline assembly, compilation and scoring are excluded. The same calls supply the errors. Timing intervals quantify case variation within this job.

The mesh comparison uses 640 steps for both Fourier paths and 40 steps for production LSPG at width 32. The coarse path includes restriction and prolongation. The step comparison uses grid side 128. The mesh fit is against grid points $n=N^2$. The step fit is against the number of steps. The spectral solver and decoding both grow fastest on the last refinement. The exponents summarize warm GPU latency over these meshes only.

| Method / axis | Stage | Cases | Grid side or steps | Milliseconds | Outliers | Adjacent exponents | Exponent [95% CI] |
|---|---|---|---|---|---|---|---|
| PS/mesh | total | 8 | 64, 128, 256, 512 | 38.4, 43.3, 51.8, 119 | 0, 0, 0, 0 | 0.09, 0.13, 0.60 | 0.2572 [0.2570, 0.2577] |
| PS/steps | total | 8 | 160, 320, 640, 1280 | 12.6, 22.8, 43.3, 84.2 | 0, 0, 0, 0 | 0.86, 0.92, 0.96 | 0.916 [0.914, 0.916] |
| coarse/mesh | total | 8 | 64, 128, 256, 512 | 55.2, 55.4, 57.1, 63.1 | 0, 0, 0, 0 | 0.00, 0.02, 0.07 | 0.031 [0.031, 0.032] |
| model/mesh | decode | 8 | 64, 128, 256, 512 | 7.66, 8.11, 9.29, 14.6 | 0, 0, 0, 0 | 0.04, 0.10, 0.32 | 0.149 [0.147, 0.153] |
| model/mesh | evolve | 8 | 64, 128, 256, 512 | 22.3, 22.2, 22.2, 22.2 | 0, 0, 0, 0 | 0.00, 0.00, 0.00 | -0.001 [-0.001, 0.001] |
| model/mesh | project | 8 | 64, 128, 256, 512 | 1.43, 1.45, 1.61, 2.25 | 0, 0, 0, 0 | 0.01, 0.08, 0.24 | 0.106 [0.103, 0.109] |
| model/mesh | total | 8 | 64, 128, 256, 512 | 31.4, 31.9, 33.2, 39 | 0, 0, 0, 0 | 0.01, 0.03, 0.12 | 0.050 [0.048, 0.053] |
| model/steps | decode | 8 | 20, 40, 80, 160, 320 | 7.95, 8.11, 7.96, 7.94, 7.86 | 0, 0, 0, 0, 0 | 0.03, -0.03, 0.00, -0.02 | -0.006 [-0.015, 0.004] |
| model/steps | evolve | 8 | 20, 40, 80, 160, 320 | 14.4, 22.2, 39.6, 78.4, 156 | 0, 0, 0, 0, 0 | 0.62, 0.83, 0.99, 0.99 | 0.868 [0.853, 0.882] |
| model/steps | project | 8 | 20, 40, 80, 160, 320 | 1.46, 1.45, 1.47, 1.45, 1.45 | 0, 0, 0, 0, 0 | -0.01, 0.02, -0.02, 0.00 | -0.001 [-0.010, 0.005] |
| model/steps | total | 8 | 20, 40, 80, 160, 320 | 23.9, 31.9, 49.1, 87.8, 165 | 0, 0, 0, 0, 0 | 0.42, 0.62, 0.84, 0.91 | 0.703 [0.694, 0.715] |

| Timed method / axis | Median error | Maximum error | Maximum repetition spread |
|---|---|---|---|
| PS/mesh | 0.000121%, 0.000121%, 0.000121%, 0.000121% | 0.000161%, 0.000161%, 0.000161%, 0.000161% | 0.00e+00 |
| PS/steps | 0.00229%, 0.000554%, 0.000121%, 1.3e-05% | 0.00305%, 0.000738%, 0.000161%, 1.73e-05% | 0.00e+00 |
| coarse/mesh | 0.0206%, 0.0206%, 0.0206%, 0.0206% | 0.136%, 0.136%, 0.136%, 0.136% | 0.00e+00 |
| model/mesh | 1.79%, 1.79%, 1.79%, 1.79% | 3.96%, 3.96%, 3.96%, 3.96% | 0.00e+00 |
| model/steps | 1.79%, 1.79%, 1.79%, 1.79%, 1.79% | 4.04%, 3.96%, 3.92%, 3.9%, 3.89% | 0.00e+00 |

## Q6. How does off-mesh quadrature affect the trajectory?

Tight LSPG takes 80 steps. Each product rule has $m$ equal to the square of its order. The order sequence is 20, 24, 28, 32, 36, 48, 64, 96. The original comparison uses 4096 points. A1 uses 9216 points for the reference. Both fits are descriptive. Gauss integration of trigonometric products can give rapidly changing adjacent slopes. These fits do not imply an asymptotic power law.

| Width | Comparison | Cases | Median distances to finest | Outliers | Adjacent slopes | Slope in $m$ [95% CI] |
|---|---|---|---|---|---|---|
| 8 | Original, provisional due to tensor failure | 16 | 9.16e-04, 1.81e-04, 8.81e-05, 2.19e-05, 3.83e-06, 4.64e-07 | 0, 0, 0, 0, 2, 1 | -4.45, -2.33, -5.22, -7.39, -3.67 | -4.417 [-4.573, -4.241] |
| 8 | A1 | 16 | 9.16e-04, 1.81e-04, 8.81e-05, 2.19e-05, 3.83e-06, 4.64e-07, 7.27e-12 | 0, 0, 0, 0, 2, 1, 1 | -4.45, -2.33, -5.22, -7.39, -3.67, -19.23 | -7.274 [-7.401, -7.148] |
| 16 | Original, provisional due to tensor failure | 16 | 3.13e-03, 6.85e-04, 2.53e-04, 1.01e-04, 1.98e-05, 1.49e-06 | 0, 0, 0, 0, 0, 1 | -4.16, -3.23, -3.44, -6.91, -4.50 | -4.362 [-4.409, -4.197] |
| 16 | A1 | 16 | 3.13e-03, 6.85e-04, 2.53e-04, 1.01e-04, 1.98e-05, 1.49e-06, 5.33e-11 | 0, 0, 0, 0, 0, 1, 0 | -4.16, -3.23, -3.44, -6.91, -4.50, -17.79 | -7.023 [-7.080, -6.923] |
| 32 | Original, provisional due to tensor failure | 16 | 4.57e-03, 9.98e-04, 4.18e-04, 1.39e-04, 3.07e-05, 2.42e-06 | 0, 0, 0, 0, 0, 1 | -4.17, -2.82, -4.12, -6.42, -4.42 | -4.311 [-4.381, -4.215] |
| 32 | A1 | 16 | 4.57e-03, 9.98e-04, 4.18e-04, 1.39e-04, 3.07e-05, 2.42e-06, 1.89e-10 | 0, 0, 0, 0, 0, 1, 1 | -4.17, -2.82, -4.12, -6.42, -4.42, -16.44 | -6.714 [-6.790, -6.624] |

| Width | Consecutive median distances | Maximum distances to A1 finest | Base contamination | Small distances at orders |
|---|---|---|---|---|
| 8 | 9.68e-04, 1.78e-04, 9.68e-05, 2.30e-05, 3.84e-06, 4.64e-07, 7.27e-12 | 1.69e-03, 5.16e-04, 1.57e-04, 6.33e-05, 1.28e-05, 2.49e-06, 2.53e-11 | 2.58e-12 | 64 |
| 16 | 3.17e-03, 7.68e-04, 3.18e-04, 1.15e-04, 1.97e-05, 1.49e-06, 5.33e-11 | 6.33e-03, 1.07e-03, 7.02e-04, 2.53e-04, 4.53e-05, 5.78e-06, 1.43e-10 | 6.56e-12 | 64 |
| 32 | 4.67e-03, 1.20e-03, 4.95e-04, 1.61e-04, 3.03e-05, 2.42e-06, 1.89e-10 | 8.52e-03, 2.03e-03, 8.89e-04, 3.64e-04, 8.00e-05, 7.46e-06, 9.15e-10 | 2.74e-12 | — |

At width 32, the median distance to the finest solution was 2.42e-06 at the deployed 2304 points and 1.89e-10 at 4096 points. The last adjacent slope was -16.44, which helps explain the steep all-level fit.

Small marks a distance at or below the larger of 1.00e-13 and 10 times the median tight-to-audit gap for the base rule. This is a diagnostic. The quadrature panel did not re-solve every order at the audit tolerance. The last comparison at the two narrower widths is close enough to this scale to warrant caution.

## Verification, failed attempt and limitations

Job 8408750 stopped before any evaluation trajectory. The 64 × 64 Gauss tensor at width 8 differed from periodic integration by 1.19e-07 relative to its norm. Amendment A1 added 96 nodes per axis as the new finest rule, keeping the gate and base rule fixed. The earlier assumption that order 64 was a verified reference is withdrawn. No scores from the failed job enter a fit.

Independent scoring reproduced 20,208 frame errors. The largest absolute difference was 2.71e-16. The smallest breaks under case swaps and time shifts were 1.46e+00 and 9.18e-02. Of 3,368 records, 0 failed solver validity. All attempts consumed 0.2300 GPU-hours including the failure.

Direct physical reconstruction of 15 trajectory distances agreed with the modal calculation within 7.48e-17 in absolute terms (A2).

| Attempt | Job | Commit | GPU | GPU-seconds | Decision | Frames | Largest difference | Invalid records | Affinity warnings |
|---|---|---|---|---|---|---|---|---|---|
| classical | 8408749 | 9f9a82cfa6 | NVIDIA A100 80GB PCIe | 139 | pass | 2016 | 1.99e-16 | 0 | 0 |
| span | 8408750 | 9f9a82cfa6 | NVIDIA A100-PCIE-40GB | 70 | rejected | — | — | — | 2 |
| span2 | 8408839 | 4eb5ad6a16 | NVIDIA A100-PCIE-40GB | 619 | pass | 18192 | 2.71e-16 | 0 | 0 |

| Attempt group | Control trajectory | Case swap | Time shift |
|---|---|---|---|
| classical | coarse | 1.47e+00 | 1.03e-01 |
| classical | fdSpace/128 | 1.47e+00 | 1.02e-01 |
| span2 | cost/PS/128/640/0 | 1.47e+00 | 1.03e-01 |
| span2 | quad/16/32 | 1.46e+00 | 9.18e-02 |
| span2 | run/32/GAL/40/tight | 1.46e+00 | 9.18e-02 |
| span2 | run/32/LSPG/40/prod | 1.46e+00 | 9.20e-02 |

All controls must break agreement by more than 1.00e-06. The frame gate allows 1.00e-12 plus 1.00e-10 times the error. The independent analytic network reconstruction differs by at most 4.16e-16 in modal entries. The largest cross-job difference in reference refinement scores is 0.00e+00. Local Taylor–Green checks had maximum discrepancy 4.32e-16.

The accepted jobs passed GPU preflight, double precision, highest matmul precision, code and output checksums, Slurm accounting and cleanup. The JSON source is [checks/fits.json](checks/fits.json). Individual coefficients, diagnostics and repetitions are under `runs/`. The [large-file manifest](LARGE_FILES.sha256) identifies the local Fourier archives.

These intervals describe case variation for this trained bank, vortex family and horizon. Training-seed variation, longer horizons and accuracy-matched speedups remain open. The cost panel fixes different step counts for spectral and reduced queries. Quadrature slopes summarize the sampled rules and can include integration or solver floors.

## Glossary

- **Case, reference, output** — One parameter draw, its high-resolution solution and a saved velocity field at one sampling time.
- **Grid side, mode cutoff, coarse** — Nodes along one axis, largest retained integer frequency along it, and a solver running on a smaller grid then returning the requested size.
- **PS, CN/AB** — Fourier pseudo-spectral solver with high modes removed to prevent aliasing, Crank–Nicolson diffusion and two-step Adams–Bashforth advection.
- **FD, Newton–BiCGStab** — Finite differences in space with an iterative nonlinear solve and a stabilized bi-conjugate gradient linear solver.
- **Bank, SiLU, width** — A learned set of spatial velocity functions, the smooth activation in its coordinate network, and the count of leading functions used.
- **Coverage, tests, tensor** — Fraction of squared bank energy measured, Fourier functions used to measure it, and coefficients of tested quadratic advection. Tensor discrepancy is relative to exact periodic integration.
- **GAL, LSPG, frame** — Galerkin sets residual components along the trial and shift directions to zero. Least-squares Petrov–Galerkin minimizes squared tested residuals. The frame follows the translating field.
- **Production, tight, audit** — Progressively stricter stopping tolerances. The level called prod in tables is production.
- **Median, maximum, CI** — Middle and largest case values. A confidence interval gives the middle 95% of bootstrap estimates obtained by resampling cases together across levels.
- **Order, rate, exponent** — Slope on logarithmic axes. Adjacent uses neighboring levels only. A positive order indicates decay with smaller spacing or step. A negative width or quadrature rate indicates decay with increasing count.
- **Contamination, qualified, short** — Distance after tightening the solver, a distance clearing both endpoint thresholds (Y), and the share of resamples with too few qualifying distances. A dash means missing or unqualified.
- **Floor, change, distance, solver** — Fine-step error, change in median from the preceding step size, distance between those two solutions, and distance to a stricter solve. Ratios divide by the floor.
- **Quadrature, order, finest** — Numerical integration using weighted samples outside the output grid. Order counts nodes per axis. Finest denotes the largest comparison rule.
- **Project, evolve, decode** — Map input to coefficients, advance those coefficients and shifts, then reconstruct the output velocity fields. Repetition spread is the largest within-case error range.
- **Attempt, invalid, control** — A job directory, a record missing solver convergence, and a deliberate mismatch that scoring must detect. Frame counts include initial states. Affinity warnings concern binding a process to a CPU.
- **Registered, A1, A2, provisional** — Fixed before production, added by the quadrature amendment, added by the verification amendment, or subject to an unresolved verification issue.
