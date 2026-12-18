# Long-horizon Vlasov–Poisson study

Registered 2026-12-17 before v2 production, after the short pilot. Append changes below. The [pilot](pilot/REPORT.md) motivated the questions. Its fixed-feature accuracy and unmatched timings do not establish an accuracy-matched speedup.

## Problem, populations and horizon

Retain the validated electron equation, sign, periodic spatial box and periodic Fourier translations in velocity from [the pilot design](DESIGN.md). Write $z=kx$ with both periods $2\pi$ in $z$, $v_i\in[-6,6)$ and

$$f_0=F(v)(1+a\cos z_1+a\cos z_2),\quad F(v)=H(v_1)H(v_2).$$

Let $G_\sigma$ be a normalized centred Gaussian density. Draw $a,k$ independently, ordered as written with NumPy PCG64 `default_rng(seed).uniform(lo,hi,(count,2))`. One bank per family. No overlap with pilot, among splits or after rounding to twelve decimals.

| Family | $H(v)$ | $a$ | $k$ | Training seed and size | Held-out seed and size |
|---|---|---|---|---|---|
| Landau | $G_1(v)$ | $[0.0008,0.0012)$ | $[0.48,0.52)$ | 2026121801, 10 | 2026121802, 6 |
| Two-stream | $(G_{0.65}(v-1.9)+G_{0.65}(v+1.9))/2$ | $[0.0003,0.0006)$ | $[0.30,0.33)$ | 2026121811, 10 | 2026121812, 6 |

Two-stream means counterpropagating beams along each axis, a product equilibrium with four velocity peaks. Both spatial waves evolve self-consistently. Report growth of the perturbation and electric field to verify instability. This tests the growing stage, without assuming nonlinear saturation. Horizon $T=16$ (about 3.6 pilot linear plasma periods). At 64 velocity nodes $kT\Delta v\le1.56<\pi/2$ for the excited wave. At 32 nodes this approaches Nyquist. Coarser solvers are deliberate under-resolution controls. Higher harmonics require independent checks.

Use the peak over $t=4,8,12,16$ of $\|f-f_{\rm ref}\|_2/\|f_{\rm ref}-F\|_2$ on the **whole** output grid. Also report the peak normalized by $\|f_{\rm ref}\|_2$. Step, solver and rule distances use the same time-dependent perturbation denominator. Timed requests return one final field and use its final-time error only. Use the end-to-end timed deployment on $64^4$ for accuracy matching. Grid-cost scaling is a separate experiment.

## Reference and Q1

Use the pilot spectral Strang solver generalized to rectangular meshes. The reference uses $64^4$ and 1024 steps. Compare against $32^2\times128^2$ at 1024 steps on every common node (double velocity resolution), check the high spatial tail on 64 (frequencies at or above 16), and compare with 512 steps at 64. Compute the conditional remaining time error as one third of the last gap. Require each case's maximum velocity-check difference and estimated time error below 0.2% of the perturbation and high spatial tail below 0.1%. Flag model errors close to this uncertainty. Report failures, with any necessary refinement by amendment. Check mass, electric energy and wave norms.

For both the spectral and centred-difference Strang solvers vary $N=16,32,48$ at 512 steps against spectral 64 at 512 on the common $16^4$ lattice. For time, vary 32, 64, 128, 256, 512 steps against the same operator at 1024 steps on $32^4$. Include consecutive halving slopes. Use $1/N$ and $\Delta t$ respectively. Spectral fits are finite-range descriptions. This equation has explicit split flows.

## Learning and evolution

The primary arm learns a continuous separable coordinate network for $g=f-F$. A shared Fourier-input MLP with two SiLU hidden layers (128 units) learns velocity features in both coordinates. A product layer combines the two evaluations with real spatial Fourier features of total degree at most two. Its dense output map mixes all four coordinates. This factorization lets us train with full snapshot information without a full-grid MLP tensor. Train all MLP layers on leading directions of the velocity unfoldings of normalized perturbation snapshots. Use Adam with a cosine schedule, 8000 steps, orthogonality regularization and seed 20261218. Use 40 learned velocity outputs, then fit the joint output layer to the projected snapshots. Refine the neural weights directly on the normalized four-dimensional reconstruction objective with fixed snapshot codes. Finish with a least-squares output refit. Use thin QR and the SVD of normalized projected training coordinates as in the paper's ordering rule. Save weights, loss history and ordered map. Training uses $16^2\times64^2$ spectral trajectories at 512 steps with 33 frames including initialization. The spatial truncation is a modelling choice, tested on full fields.

Use widths $R'=8,16,24,32,40$ from one training per family. Order smooth product Fourier tests by summed prefix energy, with admissible multiples of four from $4R'$ upward. Choose the first covering 98% of **each** column's energy at the training resolution, as in the paper's bank rule. Use this selection for all quadratures. Apply thin-QR Galerkin projection and the weak form as in `jcp-combined`, including the equilibrium forcing from the self-consistent field. Use a shifted seven by seven spatial lattice and a shifted periodic velocity lattice of order $b$ in each velocity, $m=49b^2$. Main $b=96$, sweep $b=24,32,40,48,64,80,96$. The input projection and nonlinear contractions use this off-mesh rule. Retain the pilot Fourier–Hermite architecture as a baseline, refit at width 16 on the same long training data for the full distribution using its original tests and order-36 Gauss rule. No hidden-layer training in that baseline.

Use Crank–Nicolson, relative residual $10^{-10}$ and $10^{-13}$ (main and tight), $S=64,128,256,512,1024,2048$ steps. Cap fixed-point iterations and flag invalid rollouts, count any excluded cases. No held-out tuning. Judge the 1% usefulness target at the widest, finest, tight primary setting on each family. Complete the registered evidence even for a negative result and follow the stopping rule for failure.

## Model fits

- Q2. Same widest, finest tight solution decoded on $16^4,32^4,64^4$, reference restricted exactly. Flat if the entire slope interval in $1/N$ lies inside $[-0.1,0.1]$.
- Q3. Fit main step-halving distances against $\Delta t$ on all qualifying pairs. Require median distance at least ten times the larger endpoint median main-to-tight difference. Requalify on every joint draw. Report insufficient draws, adjacent median case orders and all endpoint measurements.
- Q4. Use each width at the two finest tight steps. Require the absolute change of medians and median tolerance gap each below 1% of the finer median. Report the qualified width slope, also the all-width description and conditional one-third anchor gap.
- Q6. At width 40 and 512 tight steps, consecutive distances, distance to the finest rule and descriptive slope against all smaller $m$.

## Q5 and accuracy matching

For each family time every width on the same GPU as all its classical competitors. Use 256 steps at main tolerance, plus the fixed baseline. Classical candidates use both spectral and centred symbols on uniform sides 16, 24, 32, 40, 48, 64 and rectangular $(N_x,N_v)=(8,32),(12,48),(16,64)$ at 32, 64, 128 and 256 steps. Include Fourier interpolation in every coarse time to $64^4$. Include initialisation and final output. Timings exclude compilation, training, reusable geometry and transfers. Use three warm synchronized repeats per case, burn in before each block. Save repetitions and score their actual outputs. Compare speed as classical median time divided by model median time. For each width select the fastest eligible classical configuration separately for median error, worst error, and both, with ties by identifier. Repeat selection within every paired case resample. Give intervals conditional on a match, and count draws without a match. No eligible configuration means no measured ratio. A speedup requires the lower endpoint above one. No extrapolation beyond this menu. Time versus steps uses the width-40 model and same-grid solvers at 64, 128 and 256 steps.

A dedicated Landau scaling job uses the first held-out case at 64 steps and $N=32,48,64,80,96,112,128$ on an 80 GB or larger GPU. Each real $128^4$ array costs 2 GiB. Record only the final full field in memory. Use whole-grid timed outputs, checking the common samples for numerical consistency. Measure both solvers, and width 40 split into evolution and decode and timed end-to-end. For each path separately, a throughput plateau requires at least three contiguous largest sizes at or above 64 where time per point is within a factor 1.5 of that path's minimum from 64 upward. Fit only that suffix. This is an empirical saturation proxy. Evolution has no grid work and no grid saturation fit. Give measured times even where no fit is justified. Report scaling separately from accuracy matching. Do not compare clocks across jobs.

## Acceptance and budget

Use log–log least squares of case medians, paired bootstrap of complete cases with 2000 draws, seed 20261211, percentile 95% intervals. Require two distinct eligible points for fits and report two-point slopes. The one-case grid scaling is descriptive with repetition ranges. Record worst values and counts above target. Keep costs and accuracy paired. Independently reconstruct all scored model outputs with NumPy from saved neural parameters and coefficients, using orthogonal reference statistics for full-grid norms. Re-score classical fields using independent reductions, keeping sufficient statistics. Require score agreement within $10^{-8}$ absolute or relative, with real swapped-case and shifted-time controls failing for trajectory panels. Scaling has only one case, so check its coefficients and sample consistency and use the multi-case panels for corruption controls. Require GPU preflight, x64, highest precision, revision and source hashes, logs, checksums and isolated directories.

Use `gpu` via `tufts-login` only, `v4_` jobs in `/cluster/tufts/paralab/tawal01/vlasov4d/`. At most eight active, 40 additional GPU-hours total. Reserve up to 6 hours for reference panels, 8 for training and accuracy, 14 for timing, 4 for scaling and 8 for recovery. Archive pilot outputs and preserve its code and data. No writes to main.

## Amendments

### A1 · 2026-12-17 · after the first training panels

The Landau job `n2l` failed at strict JSON serialization. The smallest velocity rule produced diverging coefficients on every case. Preserve the failed attempt, weights and checksums. Accept no accuracy or cost value from it. Repeat all settings in `n2lb` with identical seeds, recording a null score and an explicit invalid flag for a nonfinite or nonconverged trajectory. Verify divergence independently from the archived coefficients. The all-rules registered slope is unavailable if a rule fails on the entire cohort. Also give a post-data descriptive slope over all remaining complete rules, with no imputation. Timing jobs may use the frozen checkpoint from the original training provided that its weights are verified against the independently regenerated accepted repeat before analysis. The accuracy and timing populations and all other settings stay unchanged.

### A2 · 2026-12-17 · post-data checks for Q4 and Q6

Only one Landau width qualified at the registered anchors. On two-stream the most accurate width failed the anchor check. The change from velocity rule 80 to 96 is material on both families. Before extending those axes, freeze the following sensitivity panel. Use the accepted learned checkpoints, same cases and regenerated references. At all widths and the original rule 96 use 8192 and 16384 tight steps, plus the main tolerance at 16384, to repeat exactly the width qualification, conditional residual estimate and slope. At width 40 and 512 tight steps use $b=96,128,160,192,224$ and fit the four distances to 224, reporting adjacent distances. No change of the deployed models or original tests, cost comparisons, or inferences about the registered anchors. No subsequent extension planned.

### A3 · 2026-12-17 · post-data sensitivity to the classical menu

The registered timings show apparent two-stream wins. The least expensive eligible solver there jumps from 128 to 256 steps at the higher accuracies. The rectangular menu ties spatial and velocity refinement together. To test dependence on these choices, challenge the registered comparisons with a separate menu, retaining the original comparison intact. A2 closed the width and quadrature extension. This check only concerns classical competitors.

Time the frozen learned widths and fixed baseline again at 256 steps on the same device as all challengers for each family. Keep all timing, reference, dense interpolation, scoring and bootstrap rules. Repeat all classical winners from the original point estimates, including single-criterion winners from both families. Use the union of spectral $(12,48,32),(12,48,64),(16,64,64),(8,32,64),(12,48,256)$ and centred $(12,48,32),(16,16,32),(8,32,32)$ with the following spectral menu. Cross spatial sides 4, 6, 8 with velocity sides 40 and 48. At each such grid try 32, 48, 64, 68, 72, 80, 128, 144, 152, 160, 168, 176, 192, 224, 232, 240, 256 steps. Very small spatial grids need only resolve the weak fundamental to be candidates. The dense reference penalizes dropped harmonics. This is a challenge on a different finite menu, not a continuous optimum. Keep the selections within a job, never pool clocks, and use no follow-up timing menu.

### A3 erratum · 2026-12-17 · after the menu cross-check

The jobs used the exact enumerated A3 menu. The description “all classical winners” was too broad. The enumeration included all point winners of the trained widths but omitted the spectral $(16,16,32)$ winner for the refitted fixed-feature two-stream baseline. The centred configuration with those dimensions was included. Report the baseline challenge only for the enumerated menu and retain its original registered comparison separately. No change to any job, selection or fit. The trained widths are unaffected.
