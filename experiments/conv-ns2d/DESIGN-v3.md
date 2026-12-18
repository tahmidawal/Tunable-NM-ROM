# Harder NS2D study, registered in stages

## Stage P — classical qualification, before pilot or training

The [previous study](REPORT-v2.md) used a smooth co-rotating pair. Here two thin opposing shear layers interact with transverse perturbations. We will keep this family fixed. No training or evaluation cohort may enter the pilot. No training starts until the qualification evidence is committed here. Stage S will fix the model, entire classical timing menu and analysis before any training or model timing. The v3 ceiling is 40 GPU-hours including failures and this pilot. All runs use the same namespace, gpu partition and n2_ prefix as v2 with separate w-prefixed attempts and an independent budget ledger.

On the unforced unit torus, with $X=x-c_x$, $Y=y-c_y$, use

$$u_0=\tanh\left[\sin(2\pi Y)/(2\pi\delta)\right],\qquad v_0=a\sin(16\pi X)+b\sin(32\pi X).$$

Fix $\delta=0.00225$, $T=0.04$. The short horizon spans about eighteen initial layer thicknesses at unit speed. The shear gradients, unstable transverse disturbances and viscosity two orders below the smooth family create small physical scales. Draw uniform translations on one streamwise period and the full transverse period, $a$ uniform on $[0.06,0.10]$, $b$ uniform on $[-0.035,0.035]$ and $\nu$ log-uniform on $[1.6,3.2]\,10^{-5}$ in this order with NumPy default_rng. Use six classical qualification cases, seed 2026121900. The field has exact streamwise period $1/8$. Solving on a fundamental strip with unchanged physical wave numbers and grid spacing is equivalent to a full Fourier solve, because convolution preserves multiples of eight. Verify against a full-grid rollout. The full unit square is the requested output. Include symmetry-aware classical competitors when timing.

Use the v2 Fourier vorticity CN/AB2 solver with strict two-thirds dealiasing. Restrict a common high-resolution input spectrally. Score the maximum relative velocity distance at the twenty equally spaced evolved frames, normalized by initial reference norm. Reference side 2048, 1600 steps. Check independently at 3072 with equal steps and at 2048 with twice as many steps. Both refinement changes must be below $10^{-5}$ on every case. If refinement fails, retain the original checks and repeat on the same cases and equation with side 3072 checked against 4096 and 3200 steps checked against 6400. If that fails, stop for review.

Measure sides 128, 256, 384, 448, 504, 512, 640, 768, 896 and 1024 at 1600 steps. Compare against full reference spectra including unrepresented frequencies. Require median error at most $10^{-3}$ for some tested side at most half the reference side. Independently compute the median maximum relative velocity norm outside the entire square of modes $|k_i|\le170$. Require this lower bound to exceed $10^{-3}$ plus the maximum space and time check changes combined. This rules out every grid below 512 for the specified solver regardless of time error. Report the first passing tested grid without assuming all intervening sizes were sampled.

Use physical versus spectral checks from persisted Fourier coefficients, a second score implementation, absolute tolerance $10^{-12}+10^{-10}|e|$ and real swapped-case and shifted-time discrepancies above $10^{-6}$. Verify identical strip and full-square solutions at 512 to $10^{-10}$. Include every score, logs, SHA256 digests and negative controls. Reserve up to two hours for each pilot attempt.

### Amendment P1 — control input, after first classical pilot

The square-versus-strip control in wpilot failed already at the initial time. The full-grid arm sampled the thin profile directly at side 512 while the strip arm used the registered spectral restriction of a 4096-sample profile. Sampling aliases unresolved harmonics into retained modes. Retain the complete original pilot as the unequal-input comparison. Rerun as wpilot2 changing only the full-grid control to start from the very same projected velocity as the strip. Require that the matched-input comparison passes the original tolerance. All grids, seeds, flow parameters, reference checks and qualification criteria stay fixed. No network has been trained. The first job's pending GPU request was changed from H200 to A100 and its wall limit reduced to 25 minutes to use available resources.
### Classical evidence from pilot job 8421301

Source 692ad7f65edbe218d9b97367a764e5bf4420e1ac. The reference used side 2048 and 1600 steps. Maximum changes under refinement to side 3072 and step doubling were 1.6386e-07 and 2.92e-07. Full-square versus strip maximum discrepancy was 6.5821e-05.

| Grid side | Median relative error |
|---|---|
| 128 | 0.0595333 |
| 256 | 0.0197347 |
| 384 | 0.00755478 |
| 448 | 0.00457571 |
| 504 | 0.00303386 |
| 512 | 0.00289833 |
| 640 | 0.00105701 |
| 768 | 0.000401233 |
| 896 | 0.000151421 |
| 1024 | 5.4208e-05 |

The median missing-energy lower bound for every side below 512 is 0.0028983. First passing sampled side is 768. Qualification failed. The held-out cohort remains sealed. The [evidence](v3/checks/pilot.json) and [reconstruction gate](v3/checks/accept-wpilot.json) come from classical data alone.

### Classical evidence from pilot2 job 8421623

Source 6a74336615d3af192c3b17fd235758cd2a992b4f. The reference used side 2048 and 1600 steps. Maximum changes under refinement to side 3072 and step doubling were 1.6386e-07 and 2.92e-07. Full-square versus strip maximum discrepancy was 4.6333e-16.

| Grid side | Median relative error |
|---|---|
| 128 | 0.0595333 |
| 256 | 0.0197347 |
| 384 | 0.00755478 |
| 448 | 0.00457571 |
| 504 | 0.00303386 |
| 512 | 0.00289833 |
| 640 | 0.00105701 |
| 768 | 0.000401233 |
| 896 | 0.000151421 |
| 1024 | 5.4208e-05 |

The median missing-energy lower bound for every side below 512 is 0.0028983. First passing sampled side is 768. Qualification passed. The held-out cohort remains sealed. The [evidence](v3/checks/pilot2.json) and [reconstruction gate](v3/checks/accept-wpilot2.json) come from classical data alone.


## Stage S — frozen study protocol

Proceed only if P1 passes. The only outcomes seen at registration are the classical qualification results. The menu below includes the fastest symmetry-aware implementation we can use for this periodic problem. Do not draw the held-out cohort until the trained checkpoint is archived and frozen by hash. The study is conditional on one trained bank. All numeric settings and seeds are in [study.json](v3/study.json).

* Use disjoint training, network, evaluation and timing seeds 2026121901 through 2026121904 in order. Train on 512 cases at side 1024 and 320 steps with 21 equally spaced frames. Evaluate 12 fresh cases. Report initial-norm relative velocity error maximized over the twenty evolved times. Also give the five evolved output times for matching. The two windows use the same dense trajectory. Normalize distances by the initial reference on the scoring grid.
* Port the v2 ordered coordinate bank and the dense protocol to the symmetries and frequency content of the shear layer. Recover translations from the fundamental velocity phases on each axis (the kinetic energy centroid is ambiguous here). The centered velocity is odd under joint inversion. Keep a scalar even streamfunction and analytic curl. Use $k_x=8j$, $|j|\le12$, $|k_y|\le320$ and one representative per sign pair. The first bound includes twelve streamwise harmonics. The second exceeds the cutoff at the first passing pilot level. Remove duplicate signs and the zero mode. Weight training snapshots by inverse initial RMS velocity. Use randomized leading 512-component compression, with the first 256 components as a fixed linear mixing of cosine features for a data-informed initialization. This avoids a fully dense first layer over thousands of frequencies. Four 512-unit SiLU layers with perturbed paired initialization and a trained linear readout produce 128 potentials. Sample on a 40 by 960 strip grid. Differentiate the Fourier interpolant of the network outputs. Use relative projection loss plus unit relative high-frequency energy above 304 and final orthogonality penalty 0.01 as in v2, Adam then L-BFGS, QR readout conditioning and final L-BFGS. Report the training-only POD comparison. No model selection. Order by SVD of normalized projected training snapshots.
* Use widths 32, 64, 96, 128 and the smallest admissible multiple of four real tests covering 98% of each column by energy, ordered by increasing wave number. Paired cosine rows and translation directions decouple by parity, so solve the odd part and keep the input translation fixed. Retain the unweighted tested midpoint residual. For LSPG compress the test rows offline by QR of the full linear and diffusion blocks plus the 256 most important symmetric quadratic interactions by product of training singular values. Report the discarded training-weighted tensor fraction. GAL projects exactly onto the tested span. Assemble interactions by shifted uniform product quadrature on the strip, off the mesh in both axes. For $q$ transverse points take $q/16$ streamwise points. The finest 64 by 1024 rule integrates all triple products exactly. Compare with an independently shifted or refined exact rule (relative discrepancy below $10^{-9}$). Do not change compression or rule after seeing data.
* Q1 repeats the pilot spatial ladder on the held-out cases, including coarse side 128. Check reference at sides 2048 and 3072 and 1600 and 3200 steps. Give error versus mode cutoff without fitting a power. Time self-comparisons at side 1024, 160, 320, 640 and 1280 steps. For second-order centered Arakawa FD with CN/AB use sides 128, 256, 512, 1024 and 1280 steps, time refinement at 512 with 80, 160, 320, 640 steps. Include the original iterative Newton–BiCGStab midpoint FD comparator at 128 with 80 steps. Restrict initial continuous vorticity and interpolate back using Fourier series. Fit the finest three FD spatial levels and the successive time differences. Compare FD to the physical reference including missed frequencies.
* Q2 uses sides 512 through 4096 by doubling with 80 production steps. Fourier interpolate or truncate the verified 2048 reference and ordered model to each output Nyquist box (open at Nyquist). This tests sampling at fixed evolution. Fit in grid spacing, flat only for an interval inside $[-0.1,0.1]$. Q3 uses 20 through 640 steps by doubling at side 1024 and thresholds $10^{-7},10^{-9},10^{-11}$ with at most 250 iterations. Recompute the ten-times-both-endpoint-median test for production and tight on every resample. Require two qualifying halving distances. Q4 uses tight 640 steps if median change, median distance from 320 and median tightening effect are each below 1% of the fine error at every width. Otherwise report a descriptive slope. Q6 uses tight LSPG at 80 steps with $q=384,448,512,576,640,768,896,1024$. Fit distance to finest against point count on all non-finest levels descriptively. Flag numerical floors below ten times solver change or $10^{-13}$.
* Q5 uses one GPU, the first four evaluation cases, 800 steps for full-square spectral and 80 production LSPG steps at width 64. Grid sides 512, 1024, 1536, 2048, 2560, 3072, 3584 and 4096. Return six frames for this large-grid study. Include synchronized input projection, evolution and physical decode. Fit only the contiguous upper range with throughput at least 70% of the best observed points per second on that path, at least three levels. This is end-to-end saturation, not a kernel occupancy measurement. Evolution is fixed in grid size. Step fits at side 1024 use 160 through 1280 spectral steps and the full model ladder.
* Matching is fixed at output side 1024. Cross steps 80, 160, 320, 640 with strip PS sides 128, 256, 384, 512, 640, 768, 896, 1024, strip FD sides 128, 256, 512, 768, 1024 and full PS sides 256, 512, 768, 1024. Include all four 80-step production LSPG widths. All receive the same physical field and must return the full physical square trajectory, including restriction, interpolation, replication and transfers. Use every evaluation case. Exclude any configuration failing a solve, nonfinite or with any error above unity. For each window separately, require median, worst or both no larger than the model. Select least median time, divide by model median time. Hold stability fixed and reselect on each paired resample, reporting unmatched draws. No tuning of problem, step menu, model or cohorts.
* In each timing job shuffle configurations with the timing seed, compile outside timing, use at least two warm calls and 0.2 seconds burn-in per timed block, three repetitions, medians over repetitions then cases. Use the actual timed physical outputs for scoring. Keep every repetition. No cross-job time comparisons. Pair all bootstrap analyses by case, 2000 resamples, seed 20261211, percentile 95% intervals and log-log OLS on medians. Count outliers above three times the median, keep them. Limit each joint fit to common valid cases and give exclusions.
* Apply the Stage P gates to all jobs. Reconstruct every saved state, independently re-score each frame, retain sufficient Fourier data for regression and controls. Exact repetitions may share a stored field. Audit large physical outputs against Parseval and retain hashes or compact spectra and residual energies. A score above unity is excluded even if finite. Before acceptance verify commit contents, highest precision and double precision GPU logs, terminal accounting, checksums and cleanup. The reservation ledger includes both pilots (four hours), training (four), classical (three), span (seven), matching and scaling (six each), leaving ten hours for retries within the ceiling. All timing and training run on Tufts.

## Amendment S1 — finer LSPG check and matching implementation, after span data

The registered span job passed independent reconstruction. GAL passed the width-floor check, with increasing error as width increases. LSPG failed the distance check above the smallest width. Retain the registered slopes and status. In a separate post-data sensitivity, repeat only LSPG at 1280 tight and at 2560 tight and audit steps, all widths, same cases, operator construction, tolerances and 1% rule. Do not replace the registered fits. Also report the held-out orthogonal projection error at fixed alignment to distinguish representability from rollout error. No training changes. Reserve two hours.

The original matching job was shortened to a 50-minute limit while pending for backfill. The scheduler rejected an increase after it started. Its first three configurations and one repetition block of the fourth required more than six minutes. The fourth configuration's square Fourier interpolation uses a two-axis indexed scatter for every component of every frame. There are 72 configurations. No timing arrays or matched outcomes were inspected. To guard against a timeout, repeat the identical menu in a single allocation with an equivalent contiguous FFT copy for restriction and zero padding on both square and strip. Test bit equality of the copied spectra. No change to resolutions, steps, cases, query boundaries, repetition counts, order, stability, error thresholds or selection. Report both if both pass. If the original times out, explicitly retain its accounting, log and incomplete status and infer nothing from it. If both pass, original remains primary and the contiguous version is a labelled sensitivity. Reserve four hours for this implementation. The total reservation reaches 36 GPU-hours.

The pilot, training, classical and timed jobs can use shorter scheduler limits than the original ledger reservations while pending. The ledger always charges the full reservation. An initial local training smoke could not initialize CUDA for lack of free memory. A new isolated wrapper invocation passed, with no accepted CPU fallback.
