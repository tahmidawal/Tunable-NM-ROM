# Maximum output resolution at a stated trajectory error

Registered on 2026-12-19 before production. [plan.json](plan.json) is part of the design. It gives every grid, schedule, family seed, width, reference and resource limit. The experiment asks how expensive it is to return the **whole requested trajectory**. A native-grid solve, a coarse solve plus interpolation and a previously timed discretization answer different questions.

## Cases and outputs

Use cost-split's generators and frozen checkpoints from the fork at `50230fd84f`. Draw five new cases at each plan seed in the parent draw order, with no rejection. Use indices 0 and 1 for development, 2 through 4 for evaluation. Never use evaluation results to select a width, grid or time step. This small sample trades precision for resolution. One H200 job covers a family. Never compare absolute times across jobs. The overview compares within-job outcomes only.

| Family | Initial state and generator | End time | Reference side / steps | Sample side |
|---|---|---:|---:|---:|
| Burgers square | one Gaussian, engines.params_draw | 0.25 | 2048 / 200 | 128 |
| Burgers cube | one to three masked blobs, 257-node peak normalization | 0.25 | 256 / 100 | 64 |
| Periodic vortex pair | conv-ns2d v2 draw | 0.2 | 128 / 1600 | 128 |
| Thin double shear, secondary | conv-ns2d v3 draw | 0.04 | 2048 / 1600 | 256 |
| Periodic interacting vortices | hard_fom family B | 0.2 | 256 / 800 | 32 |
| Landau and two-stream | physics.KINDS uniform amplitude and wave number, separately | 16 | 64 / 1024 | 32 |

Return six equally spaced fields including the initial state, except for Vlasov where the cost-split contract returns just times 8 and 16. Score every positive time by the sampled Euclidean norm
$$e=\max_{j>0}\frac{\|y_j-r_j\|_2}{D_j},\quad D_j=\|r_0\|_2\text{ for fluids},\quad D_j=\|r_j-F\|_2\text{ for Vlasov}.$$
Here $F$ is the analytic equilibrium. Regenerate CC with nonlinear tolerance $10^{-10}$, spectral CN/AB2 (strip for shear) or spectral Strang references in each job. Take every $n/s$-th node in each coordinate, with $s$ the sample side, including the walls on Burgers. Count $N=n^d$ spatial points or intervals, excluding components and frames. Every timed output is scored directly. Mark all errors provisional for finite sampling and flag $n\ge n_{ref}$ explicitly. No extrapolation to a finer truth or other times. The Vlasov score lattice is denser than cost-split's to reduce aliasing.

## Frozen models

Each menu entry is [width, quadrature or test rule, steps]. Choose the lowest median complete query time among valid entries with median development error $\le0.01$ on the anchor mesh, breaking ties by list order. Reuse the choice on the entire ladder so the solve stays fixed. If none passes, keep the lowest-error valid entry as a diagnostic only. Make the two family B choices separately. Always show the fixed cost-split head. Use the original learned bank on shear. No fitting on test data or retraining.

- Burgers uses the dn256b rotated and W1024 banks, LSPG CN with the same off-mesh weak operators, complete test shells at $4R$ in the cube and $4R$ in the square. Fibonacci, Gauss or rank-one lattice rules are pinned in the plan. Keep the 48-by-48 cold projection in 2D and 65-node projection in 3D. Keep the parent 2D production and 3D tight stopping rules. **Charge feature evaluation to decode** on every size. Fold the final linear layer into the solution coefficients and evaluate tiles with a bounded working set. Never cache a dense output basis.
- Planar velocity uses the 98% energy test prefix, Gauss side 96 or the shifted 64 by 1024 strip, midpoint LSPG with stationarity tolerance $10^{-7}$ and cap 250. Preserve the output mode mask and label underresolved shear grids. Use a frame at a time on large grids.
- Family B uses the 128-grid seed-zero rank-96 head, eight latent variables, 584 tests, 12 initial sweeps and three damped Gauss–Newton sweeps per step. The second model is the bank-only `hard_span` energy rule on the existing seed-zero 64-grid rank-96 prefix. Select the first complete test group capturing 98% of each column, relative to the complete test cube if absolute coverage fails. Build alias-free padded operators and compress at $10^{-6}$ offline. Use three sweeps and no learned coefficient map. Charge spectral transfers, centers and shifts to each query. Fixed sweeps imply no stationarity claim.
- The kinetic banks use the v2 analytic perturbation start, 98% rule with at least $4R$ tests, shifted $7^2\times96^2$ quadrature, CN fixed-point tolerance $10^{-10}$ and cap 60. Use separable factors with tiled spatial evaluation.

## Standard methods

Test each method separately. In order of increasing step count take the **first** valid configuration meeting the development median threshold. This is the largest step on the registered menu only. Require all cases finite with valid solver diagnostics and peak error at most unity. A failed search is explicit. Keep the held-out median, maximum, count over target and count above three times median, including failures. Report comparisons only where both independent evaluation medians also qualify.

1. **Native** uses the output side and the above search. MG-PCG and CG use the FD-FFT step menu, Strip uses the CNAB2 menu. Each runs its own development checks.
2. **Coarse plus interpolation** searches sides in ascending order, then steps as above. Interpolate to the sample lattice for development when a source is smaller. Otherwise take the nested sample. These coincide with sampling the refined answers. Require source no larger than the requested grid. Re-run the selected solver every query. Include a separately synchronized interpolation within the same complete call, with identity recorded at equal size. Prestage the analytic initial state on the solver grid, as on the model output grid. Use separable four-point cubic interpolation with exact walls for Burgers, periodic Fourier interpolation with real Nyquist splitting otherwise. Reuse geometry only. Vlasov starts from parameters for both methods. Compare to the fastest qualifying coarse query for the size, and list each method separately. This is a common error ceiling, never exact error equality.
3. **Continuity** reruns the cost-split standard methods with its step count on the new cases and grids, including known unstable settings. Reuse a measurement if all inputs and outputs coincide. No inference of speed at equal accuracy from this or the native series.

CC replaces its first two CN steps with four half backward Euler steps. UB uses sign upwind and backward Euler. Both require nonlinear residual $\le10^{-8}$ and BiCGStab success at $10^{-7}$. For periodic velocities use dealiased spectral CN/AB2, including Strip on shear, and centered rotational finite differences with FFT, multigrid-preconditioned CG or plain CG. Keep the true residual gate $10^{-7}$, iteration tolerance $10^{-8}$ and cap 4000. Keep cost-split's manufactured-solution and trajectory checks. Kinetic baselines are spectral and centered-symbol Strang with FFT Poisson. These are uniform grids.

## Timing and verification

Use x64 and highest matmul precision, device-resident inputs, full outputs on device. Exclude compilation, reusable setup, scoring and host transfers. Warm, burn with synchronized f64 multiplication for 0.2 s before each timing, then synchronize the returned fields and diagnostics. Save three evaluation repetitions, in permuted case order. Alternate segmented and independent whole model calls in randomized order. Development model selection uses repeated whole calls. Classical search needs only one scored development run per case. Every measured error belongs to that invocation. Require segmented outputs to agree with the independent totals. Suppress stacks where the sum of stage medians differs from the independent median by over 20%. Keep the total. Report actual case-average iterations per step including startup and fixed sweeps.

Save coefficients, shifts, diagnostics, samples and references, deduplicating identical returns only. Reopen each evidence file. Independently reconstruct model samples by host feature evaluation or different Fourier contractions. Repeat scoring with NumPy and require normalized field and absolute error agreement below $10^{-8}$. Deliberately rotate case references and shift positive output times by one. Each must change a frame score by more than $10^{-7}$ in each case. Invalid or nonfinite controls disqualify the cell. Recheck pulled samples independently during reporting. Save rejected configurations and failures. Check input and output hashes, backend, GPU identity, precision, log completeness, accounting and directory removal.

Aggregate times by median over repetitions then cases. Fit $\log t=a+\alpha\log N$ on all valid measured sides of each family and series with at least three distinct sides. Use 2000 paired whole-case bootstrap draws with seed 20261219 and percentile 95% intervals, conditional on development selection. Show the first measured side where median decode exceeds solve. Describe changing-step slopes as schedule-dependent. No interpolation through failed cells.

## Pre-production scope and budget

Use seven H200 allocations of at most eight hours each, leaving four hours plus unused time for retries under a 60 GPU-hour hard cap. Reserve outstanding wall limits and charge terminal elapsed seconds. Use only `gpu`, prefix `mr_`, one unique directory per attempt, eight outstanding maximum. The 2D doubling ladder continues to the first clearly impossible output, 3D through 1024 and 4D in increments of 32 to the first impossible output. Probe memory before allocating. Record exact output bytes and any separately estimated live buffers and refusal reason. A projected memory stop is not an observed OOM. Do not claim the last successful size is a hardware maximum.

Prioritize model and interpolated ladders. Limit native and continuity work by the explicit method caps in the plan, most importantly iterative methods because of their observed runtime. Limit coarse search to registered grids at or below the method cap. Do not mark these omissions as memory failures. Stop initiating cells when the allocation has less than 15 minutes left or a measured warm-up projects that the complete cell would exceed the remaining reserve. Record any such truncation. Do not pool partial measurements. The result is conditional on the finite menus and timing budget.

### Pre-production implementation details

[footprint.py](footprint.py) fixes the per-cell reservation model before the first submission. Use a 133 GB decimal working ceiling within the 93% XLA pool. For large kinetic direct solves additionally inspect compiler memory accounting before executing and reserve 8 GB for FFT plans and runtime work. These are conservative implementation limits. Do not induce an out-of-memory failure just to determine the device limit. A full output shape is an exact lower bound. Predicted supplementary workspace is labelled separately.

Coarse selection uses the very same solver as native selection on a given source. Share its development evidence. If a held-out role repeats an identical call, assign multiple roles to that row. Identity interpolation costs zero. Store whole dev timings for model choice and flag all single-shot standard development timings as screening only. The cost claim uses repeated held-out calls alone. Select the primary family B model as the energy-rule span and report the head separately. For each individual timing comparison, require both development eligibility and a held-out median within target. Zero qualifying methods means no comparison.
