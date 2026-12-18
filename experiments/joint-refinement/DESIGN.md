# Joint refinement and the price of halving trajectory error

Registered 2026-12-18 before any production jobs or generation of the new cases. The machine-readable [plan](plan.json) fixes the menus, seeds and budget. Append dated amendments here. No training, no model selection from the new test cases and no pooling of clocks across jobs.

## Population and coupling

Estimate a finite-range law for a frozen solver as its internal resolution increases. The requested output grid stays fixed. Use the families, sampling procedures and trained assets of the four merged studies at `c8b164125c62`. For each row use a distinct PCG64 development seed for two cases and another for eight fresh cases. This smaller cohort and a bounded spectral or finite-difference comparator menu replace the earlier exhaustive matching studies to keep all panels within budget. Use both long-horizon Vlasov families. These small cohorts measure case sensitivity, with limited tail precision.

| ID | Family and generator | Development | Sealed | Output mesh | $T$ | Evolved frames |
|---|---|---|---|---|---|---|
| b2 | Dirichlet Gaussian, E0 rowwise family | 20261218101 | 20261218201 | $256^2$ intervals | 0.25 | 5 |
| b3 | Dirichlet blobs with fixed peak normalization, E0 table | 20261218102 | 20261218202 | $64^3$ intervals | 0.25 | 5 |
| n2 | Periodic co-rotating vortex pair, v2 draw | 20261218103 | 20261218203 | $128^2$ | 0.2 | 20 |
| sh | Periodic thin double shear, v3 draw, descriptive throughout | 20261218104 | 20261218204 | $1024^2$ | 0.04 | 20 |
| n3 | Harder periodic vortex pair, hard_fom family B | 20261218105 | 20261218205 | $64^3$ | 0.2 | 20 |
| vl | Landau, v2 uniform amplitude and wave number | 20261218106 | 20261218206 | $64^4$ | 16 | 4 |
| vt | Product two-stream, v2 uniform amplitude and wave number | 20261218107 | 20261218207 | $64^4$ | 16 | 4 |

The levels are the **columns in order** of each row's three lists, indexed from zero. At each width keep the frozen ordering, test rule and quadrature below. Consider only a common multiplier $d=1,2$ of the base steps $S_k$ for an entire panel, so $\Delta t_k=T/(dS_k)$. Measure both on development only. Choose the doubled schedule if it has fewer invalid development trajectories, or in a tie if it reduces the geometric mean of the positive case errors over common valid level-case pairs by at least 5%. Default to the base in every other tie. Archive that decision before generating the sealed cases, even if both schedules have failures. No tuning from cost or old test errors.

| ID | $R'$ | Rule in order | Base $S$ | Model |
|---|---|---|---|---|
| b2 | 128,256,384,512 | Fibonacci 4181 then Gauss sides 96,128,192 | 25,50,100,200 | dn256b rotated span, weak Galerkin BDF2, BE start |
| b3 | 256,512,768,1024 | Gauss side 24, lattice 32768, Gauss side 40, lattice 65536 | 15,30,60,120 | W1024 prefix, weak LSPG CN |
| n2 | 32,64,96,128 | Gauss sides 48,64,80,96 | 20,40,80,160 | vtrain moving span, LSPG midpoint |
| sh | 32,64,96,128 | shifted sides 640,768,896,1024 | 20,40,80,160 | wtrain parity-reduced LSPG midpoint |
| n3 | 64,96,128,192 | shifted sides 32,40,56,72 | 20,40,80,160 | v2 seed-zero accurate E1 heads, midpoint |
| vl, vt | 8,16,24,32,40 | velocity sides 48,64,80,96,128 | 64,128,256,512,1024 | n2lb and n2t neural perturbation spans, Galerkin CN |

Use the actual point count $m$ of each rule. Tensor products give $q^2$ in n2, $q^2/16$ in sh, $q^3$ in n3 and $49q^2$ in Vlasov. In b3 the third rule has 64000 points so the final increment is small and changes rule family. Burgers follows the merged lanes' off-mesh tested continuum advection and discrete linear operators, with $4R'$ tests (complete shells in 3D), the original initialization and production stopping tests (b2 relative residual $10^{-10}$, b3 stationarity $10^{-3}$ or scaled residual $10^{-9}$). There is no pointwise residual objective. NS 2D retains 98% test coverage and gradient tolerance $10^{-7}$, budget 250. NS 3D varies entire frozen rank packages with their original test counts and seed-zero shifts. The latent code stays eight-dimensional. Count three damped Gauss–Newton sweeps per step, with 12 initial fit iterations timed and separate. These are fixed updates without a stationarity claim. Vlasov retains the 98% test rule, minimum $4R'$, and fixed-point residual $10^{-10}$. The three NS and two kinetic panels precontract nonlinear terms offline. Quadrature refinement there changes accuracy and setup cost, with no direct online loop over points.

## Truth and measured comparisons

Use equally spaced evolved frames, scoring every returned evolved field against a freshly regenerated reference on the common output mesh. Include initial fields in the decode where the parent returns them but exclude them from the peak. For velocity or scalar states use $e=\max_{i>0}\|u_i-u^*_i\|_2/\|u^*_0\|_2$. For Vlasov use $e=\max_i\|f_i-f^*_i\|_2/\|f^*_i-F\|_2$ for the four perturbation outputs. Here $F$ is the equilibrium. Use the full spatial grid.

* Burgers uses the E0 central CN with Rannacher startup at the three nested mesh and step pairs in the plan. Require every reference Newton residual at most $10^{-11}$. Use the finest trajectory and estimate its conditional error by one third of the last peak gap. Check the ratio of successive peak gaps for observed order in $[1.7,2.3]$. These are smaller triples than E0. Time the Cartesian product of mesh and step lists in `full` using the same CN-R code at Newton $10^{-8}$, BiCGStab $10^{-7}$, cap 20 Newton steps per stage. Supply exact samples of the family initial condition on each solver mesh, pre-staged like the model input. Include nested restriction or tensor cubic interpolation with zero boundary to the common output lattice.
* NS uses dealiased spectral CN/AB2. The first reference tuple in the plan is primary, checked by the other mesh and time resolution separately on the output mesh. Project spectrally without Nyquist planes. Require both peak checks below $10^{-5}$. In 3D this tests the projected reference, without certifying the full unprojected high-frequency tail. Retain the maximum check as uncertainty. Time the spectral Cartesian menus, using the symmetry strip in sh and adding spectral RK4 in n3 at the same step counts up to 120. Include physical input conversion, spectral transfers and all requested velocity outputs.
* Vlasov uses the v2 spectral Strang reference at $64^4$ and 1024 steps. Check against double velocity resolution on common nodes, half steps in count (gap divided by three), and the spatial tail from mode 16. Thresholds are 0.002, 0.002 and 0.001 respectively. Use the maximum as uncertainty. Time the spectral Strang solver on the listed rectangular spatial and velocity pairs crossed with all listed step counts, including initialization and Fourier interpolation of every frame.

All menus are restricted to the indicated full-order methods and grids. A measured front can change with the menu. Compare only within a panel. Record nonlinear update counts including rejected trials for adaptive reduced methods and Newton steps for Burgers full solves. Spectral and splitting methods have zero nonlinear solves. Also fit the cost law in steps for explicit methods. Never convert a zero count into a positive fitted series.

## Timing, verification and floors

Use a single GPU per panel, x64, highest matmul precision, with device-resident inputs and synchronized outputs. Include projection, evolution and full decode or interpolation. Exclude reusable setup, compilation, transfers to the host, scoring and verification. Warm each configuration, burn the GPU for at least 0.15 s before each timed block and retain three synchronized repetitions per held-out case and configuration, with randomized configuration order within case. Score each actual invocation and retain per-frame errors. Take the median within case, then across cases. Report counts above three times the median error and timings above twice their case median.

Reload saved coefficients from disk, independently reconstruct every scored model field, and use an independent norm reduction for all scores, including the full solver. Require maximum absolute score disagreement at most $10^{-8}$. Compare fields for model replay at the same normalized tolerance. Swapping real cases and cyclically shifting evolved times must both cause score disagreement above $10^{-8}$ on the same panel. Save the discrepancies. Identical repeated coefficients may share a witness after equality checks. Failed nonfinite trajectories have no score. Preserve finite failures and exclude configurations with any invalid solve, nonfinite output or peak above one from fronts and qualified fits. Do not drop cases.

Mark results provisional inline for failed reference checks or errors within ten times estimated reference uncertainty on any contributing case. Report every adjacent width reversal or less than 5% improvement as a possible plateau. At the final width run an untimed step doubling with unchanged rule and an untimed finer rule with unchanged steps (Gauss 224, lattice 131072, Gauss 128, shifted 1152, shifted 80, velocity 160 respectively), with the same verification. Report paired trajectory differences relative to the final error. Values below 10% indicate little sensitivity to that change. Residual limitations may include representation, projection, model form, solver tolerance and input resolution. No causal attribution to width alone. Do not add sensitivities to the fitted front.

## Registered statistics and budget

Fit $\log e=a-p\log R'$ on all valid model levels. For each solver separately order complete points by increasing median seconds, breaking ties by smaller error then identifier. Retain new strict minima of median error. Fit $\log t=b-s\log e$ on this nondominated front. Report $2^s$ for halving error, plus observed cost and error ranges, adjacent changes and the count of front points. Repeat with iterations and steps as costs on their own fronts. Two-point slopes are descriptive. Fewer than two points gives no fit. A range under a factor of two does not support a halving prediction. Also compare the two measured time fronts on a shared interval, giving the discrete cost ratio from the looser shared endpoint to half that error if both span it, without extrapolating. No extrapolation of a fitted slope across a floor.

Use 2000 paired case bootstrap draws, seed 20261211, resampling entire trajectories and repetitions together. Recompute medians, fronts, slopes, overlap and eligible halving factors on each draw, keeping the original all-case validity filter. Give percentile 95% intervals conditional on availability and counts of unavailable draws. Treat sh as descriptive regardless of success. Separate any post-data fits.

Use only `jr_` jobs under `/cluster/tufts/paralab/tawal01/joint-refinement/`, one fresh directory per attempt, cap eight. Initial reservations in plan order are 4, 6, 2, 4, 7, 4, 4 GPU-hours, leaving nine for recovery. Account terminal elapsed allocation including failed attempts and reserve full limits for outstanding submissions. Stop before 40 GPU-hours. Check job identity, provenance, exact inputs and outputs, control failures, logs, transfer hashes and cleanup receipts before admitting results. Local tests are tiny and use the lane guard. No production until registration is committed and mirrored and local tests pass.

## Coordinator correction to local admission, 2026-12-18

The coordinator withdrew the raw process count because it matches the briefs themselves. Follow the [brief addendum](BRIEF.md#addendum) for every local invocation. After sourcing the memory profile, use highest precision and the consolidated worktree's `local-slot.sh` with its shared `/tmp/jaxrun-local-slot.lock` and three active scope limit. Retain this lane's exclusive lock for one process. This resolves [the launch question](QUESTION.md) without changing the study design.

## Amendment A1 · post-data time-front sensitivity · 2026-12-18

Both NS 2D archives have been inspected. Other jobs are still running. On the vortex panel, two slower configurations follow the first finest-time point with essentially identical median errors. Strict minima retain them because the computed errors differ beyond the digits supported by the reference. They can change the log–log fit even though neither could deliver a meaningful accuracy gain. Retain the registered front, slope, intervals and shared-target comparison unchanged. Add a **descriptive** fit for every time front to quantify this sensitivity.

In increasing cost order, retain the first eligible configuration. Subsequently retain a point only when the drop in median error from the last retained point exceeds both 1% of that point's error and twice the draw's median estimated reference uncertainty. Reapply this screen after each paired case resample, reporting conditional intervals and missing draws. This is a practical separation test, not a confidence bound. No change to runs, timing, exclusion criteria, measured target matching or stopping rules. Do not substitute the sensitivity for the registered estimate.

## Amendment A2 · post-data comparison at the accurate end · 2026-12-18

The NS 2D and Landau results have been inspected. The remaining analyses are pending. At the loose end of the shared range, one setting can meet both targets. For example, a large drop between consecutive Landau widths leaves no intermediate model errors. A single cost multiplier can conceal the cost of improving the best settings. Keep the registered estimate and loose-end comparison. Show the adjacent observed changes in time as well as error in each model table.

Also give a **descriptive** shared-target calculation at the opposite end of the same registered fronts, using no new runs or settings. Let $L$ be the larger of the two best median errors and $H$ the smaller of the two worst errors on the time fronts. Where $2L\le H$, compare the cheapest costs meeting $2L$ and $L$ for each method. Recompute both endpoints and both ratios using the same paired draws. Include median times at the chosen targets to distinguish a low cost ratio from a fast solver. No comparisons across jobs. This addition does not change the original scope or conclusions about unsupported halvings.
