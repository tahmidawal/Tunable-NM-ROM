# Four-dimensional Vlasov–Poisson study

Registered on 2026-12-17 before any production run or evaluation of test cases. Append dated amendments below for changes. The branch is `exp/2026-12-17-vlasov4d` from `4dd136b97`. The study asks whether evolving a continuous bank saves time as the requested phase-space grid grows, including what it costs to materialize that grid.

## Problem and cohorts

Use the dimensionless electron equations with a uniform fixed ion background,

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\quad
-\Delta_x\phi=1-\int f\,dv,\quad E=-\nabla_x\phi .
$$

Set $z=kx\in[0,2\pi)^2$, so each physical period is $2\pi/k$. This varies wavelength continuously while keeping the perturbation periodic. Use $v\in[-6,6)^2$, periodic for translations, and

$$
f_0=(1+a\cos z_1+a\cos z_2)\exp(-|v|^2/2)/(2\pi).
$$

Discard the mean charge in the Poisson inversion to handle the truncated Maxwellian. No two-stream family. Draw independent $a\sim U[0.025,0.075)$ and $k\sim U[0.45,0.55)$, so that dropping the wave is measurable even with the full distribution as denominator. Fix exactly eight training cases (seed 2026121701) and eight held-out cases (2026121702), each the rows in order of NumPy PCG64 `default_rng(seed).uniform([.025,.45],[.075,.55],(8,2))`. No tuning on held-out cases. The separate validation case has $a=10^{-4}, k=0.5$.

Use $T=3.2$ and four equally spaced evolved outputs. At the coarsest production resolution $N=16$, $kT\Delta v\le1.32<\pi/2$ (four samples per free-streaming wavelength of the excited mode). This criterion concerns the primary wave. Report spectral tails to check harmonics. The separate linear validation uses $N=48$ to $t=16$ with $\Delta t=0.025$, well before the primary recurrence $2\pi/(k\Delta v)$. Fit the signed first mode in $x$ for $4\le t\le16$ by least squares to $e^{\gamma t}(A\cos\omega t+B\sin\omega t)$. Require both values within 1% of $(-0.1533,1.4156)$, and peak relative mass drift below $10^{-11}$. Report energy (kinetic plus field) and $L^2$ drift, also on $16^4,32^4,64^4$ over the study horizon at 32 steps. Check Strang order on $32^4$ by successive halving (16, 32, 64, 128 steps, target 1.8–2.2).

## Solvers and model

Use $N$ nodes per coordinate, left endpoints, $n=N^4$. The named solver is explicit in the split flows. There is no separate iterative full-order solver. Strang composes half a spatial drift, a full velocity kick using the drifted density, then a half drift. Use Fourier phases for both and a spectral Poisson solve. Set the real derivative at the unpaired Nyquist mode to zero. A second-order space comparator exponentiates the centred first difference (replace each advection frequency $\xi$ by $\sin(h\xi)/h$), retaining the same time integrator and Poisson solve. The coarse spectral comparator also includes explicit interpolation to the largest requested output. Check memory by actual runs. One real $64^4$ field occupies 128 MiB. Use 64 for reference with refinement and tail checks, avoiding a larger output contract.

Train a separable coordinate network on $32^4$ spectral trajectories (128 steps, 17 frames including initial per training case). Use fixed sinusoidal spatial units through total wave number two, Gaussian times Hermite velocity units through total degree eleven and a product layer. Learn the linear output weights by a rank-constrained least-squares fit (snapshot projection and SVD, ordered by captured energy). This is a physics-informed feature choice, with no gradient-trained hidden layers. Share one learned bank across all settings and cases. Use $R'\in\{4,8,12,16\}$, $M=4R'$ smooth Fourier–Hermite tests selected for bank coverage by pivoted QR and remaining row energy at each prefix. Follow the GAL thin-QR rule of `jcp-combined/t2core.py`. Integrate by parts against the tests. Build the electric field from each trial function's velocity integral, summing the quadratic coupling exactly within the selected quadrature. Precontract offline. Project the initial condition with the same rule. No output-grid data enter evolution. Check exact feature recovery, field sign and a manufactured reduced evolution locally.

Use a shifted seven-by-seven periodic lattice in space and tensor Gauss–Legendre velocity orders $b=14,18,22,26,30,36$ ($m=49b^2$). The spatial rule integrates the triple products exactly and the velocity rule resolves localized tails. The large ratio to $M$ is the cost of this deterministic tensor rule. Main order 36. Use Crank–Nicolson with a converged iterative solve, step residual relative to coefficient norm at most $10^{-10}$ and $10^{-13}$ for the tight check. Step counts $S=16,32,64,128,256,512$. Main width 16. Report a negative result and stop per brief if the main median error on the common lattice at 512 tight steps exceeds 1%.

## Evidence and fits

Use the maximum over the four evolved frames of the discrete $L^2$ distance divided by the sampled initial norm. Common lattice $8^2\times16^2$ in space and velocity respectively, by exact restriction. Also give error relative to the initial perturbation for the main model. Require finite, converged trajectories at every needed point for a case to enter a ladder. Report exclusions, medians, worst values, counts above 1% for reference errors, and adjacent slopes. Fit log–log OLS on case medians, paired case bootstrap with 2000 draws (seed 20261211), percentile 95% intervals. No slope for fewer than two eligible points. Label two-point, descriptive and post-data fits. Fit ranges below are registered.

- **Q1.** Space at 128 steps on $N=16,32,48$ against spectral 64 at the same step, common lattice. Fit all three points against $1/N$ as finite-range orders (spectral has no assumed power law). Also report 48–64 discrepancy, relative Fourier tail in the upper quarter of frequencies of each coordinate on 64 and 128–256 time gap divided by three. For time isolate splitting at fixed $N=32$ per solver using 16, 32, 64, 128 steps against that spatial operator's 256-step result, reporting successive differences too. Reference for model errors is the spectral 64 result at 256 steps. Flag reference sensitivity where errors approach the estimated time uncertainty or spatial discrepancy.
- **Q2.** Decode the same main model at 512 tight steps on native $16^4,32^4,64^4$ against the restricted fine reference. Flat iff the entire interval for the slope in $1/N$ lies within $[-0.1,0.1]$.
- **Q3.** For every width fit the main-tolerance self-distances against $T/S$. A pair qualifies when the median distance is at least ten times the larger median main-to-tight distance at its two ends. Resample cases jointly, requalify on every draw and report the fraction with fewer than two eligible pairs. Report median case orders for adjacent distances.
- **Q4.** Fit the tight 512-step errors against width. Require both the relative change of medians from 256 and the main-to-tight median distance relative to the floor below 1%. Show the conditional remaining time error (anchor distance divided by three). Give the all-width slope as descriptive if any width fails, plus the qualified slope where possible.
- **Q5.** In one job on one GPU, measure synchronous warm device-resident final-field queries (including initialization) for both solvers and the main model at 32 steps over $N=16,32,48,64$, and at $N=32$ over 16, 32, 64, 128 steps. Fit on all points. Include separate model evolution (including initial projection), decode, and complete latency. Include coarse spectral 16 with Fourier interpolation to 64 at 32 steps. Use all test cases, at least three repetitions each with GPU burn-in before each block, saving every repetition, median per case. Check accuracy of the timed outputs themselves on the common lattice at final time. Offline construction and compilation excluded. No extrapolated crossover or across-job wall-clock comparisons.
- **Q6.** At width 16 and 128 tight steps report consecutive distances and fit median distance to the finest rule against all smaller $m$. Interpret as a descriptive finite-range slope.

## Integrity and resources

Archive per-case data, saved coefficients, bank, provenance, logs and checksums. Require independent re-decode and re-score of all model coefficients (absolute discrepancy at most $10^{-10}$ per relative score), re-score solver fields and validation diagnostics from saved samples or sufficient statistics. For native grids a projection onto all spatial decoder harmonics plus the orthogonal residual norm is lossless for scoring. Cyclically permute cases and shift output frames against fixed references. Both corruptions must break score agreement on real data. Check the validation trace with a shifted time index. Bind gates to artifact hashes and refuse missing or duplicate records. Use only JAX GPU float64 with highest precision for simulations, CPU for independent checks and summaries.

One GPU per job in `/cluster/tufts/paralab/tawal01/vlasov4d/`, prefix `v4_`, partition `gpu`, at most eight active. Budget 40 allocated GPU-hours total, reserving up to 2 for validation, 12 for reference and comparator ladders, 8 for training and model ladders, 10 for same-job timings and 8 for recovery. Allow combined jobs within the total. Keep local tests sub-minute under one jaxrun. Do not open the held-out cohort until registration is committed and mirrored. The coordinating session handles external communication and the main lab log.

## Amendments

### A1 · 2026-12-17 · post-data sensitivity for the coarse comparator

The registered Q5 times and errors stand. The coarse spectral route was faster than the model on the largest output. Every point of the common lattice coincides with a coarse node, so its error there cannot measure the effect of interpolation between those nodes. To check the physical interpretation, run a separate paired panel after seeing Q1–Q6 raw data. Use the same eight test cases, final time, 32 steps, width 16, main tolerance and quadrature, and spectral $64^4$ reference with 256 steps. Compare the full $64^4$ outputs of the $16^4$ spectral solver with Fourier interpolation and the span model. Include three timed repetitions of both methods per case in one new job with the same timing boundaries. Score every timed field on all nodes. Report separate case medians, worst errors, counts over 1% and paired timing and error wins. Do not pool jobs or change a registered fit.

Keep the source coarse nodes of each timed interpolant, model coefficients, and sufficient statistics for an independent check. For interpolation matrix $P$ and $D=P^{\otimes4}$, save $D^T f_{\rm ref}$ and $\|f_{\rm ref}\|^2$. Rebuild $P$ independently for the check and use $D^T D=(P^T P)^{\otimes4}$. For the model use the registered spatial projection check. Corrupt case order on both methods and time on the model. This uses the recovery allocation within the original cap. No retraining choices, tolerance or cohort changes.
