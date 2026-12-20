# Can a trained Vlasov bank deliver the entire distribution within one percent?

Registered 2026-12-19 before any production submission. Follow [the lane brief](BRIEF.md). The diagnostic and held-out experiments answer different questions. Old cases are open for diagnosis. No draw from the new test seeds until the deployment settings and weights are committed and mirrored.

## Families and target

In periodic angles $z=Kx$ and velocities $v_i\in[-6,6)$ at left endpoints, solve
$$
f_t+Kv\cdot\nabla_z f-E\cdot\nabla_v f=0,\quad
\widehat E_j=\frac{ij}{K|j|^2}\widehat{\int f\,dv}_j,\quad \widehat E_0=0.
$$
Use $F=\prod H(v_i)$ and $f(0)=F(1+a\sum_q\cos(q\cdot z))$. Let $G_s$ be a normalized Gaussian with standard deviation $s$ and let $B_{s,c}$ denote the equal mixture centered at $\pm c$. L and T use $K=k$ and the coordinate unit vectors. N uses $K=k/13$ and $(12,1),(1,12),(13,-2),(-2,13)$. These are the previous [long-horizon](../vlasov4d/SETUP-FOR-HARI.md) and [cold-beam](../vlasov4d-large/DESIGN-v2.md) families. The latter covers only an early nonlinear transient.

|Family|$H$|$a$|$k$|Final time / equally spaced positive frames|Train seed, count|New seed, count|
|---|---|---|---|---|---|---|
|L Landau|$G_1$|[0.0008,0.0012)|[0.48,0.52)|16 / 4|2026121801, 10|2026121971, 4|
|T two-stream|$B_{0.65,1.9}$|[0.0003,0.0006)|[0.30,0.33)|16 / 4|2026121811, 10|2026121972, 4|
|N cold beams|$B_{0.128,3}$|[0.030,0.034)|[0.49,0.51)|0.3 / 8|2026121851, 8|2026121973, 4|

Use NumPy default_rng PCG64, uniform two-column arrays in $(a,k)$ order. Check disjointness. Use four paired cases like cost-split to limit native runs. This is a small sample. For each query on each requested grid take
$$
e=\max_t\frac{\|f(t)-f_{\rm ref}(t)\|_2}{\|f_{\rm ref}(t)-F\|_2}.
$$
Score every node. Require both median and maximum $e\le0.01$ over cases at **each** $n=32,48,64,80,96,112,128,144,160$ per axis. Include 160 on H200 if memory permits. A full eight-frame double array at that size needs about 42 GB. Return every frame. Also give peak error divided by $\|f_{\rm ref}(t)\|_2$, and maximum absolute error of $\langle|E|^2\rangle/2$ divided by the largest sampled reference value including initialization. Compute both energies on identical grids. At small N grids the cold beams are under-resolved, so agreement on sampled values alone cannot certify plasma moments.

Use nonlinear spectral Strang with zero Nyquist derivative, periodic translations and mean-free Poisson. L/T use $(N_x,N_v)=(16,96)$ per coordinate pair with 1024 steps, N uses $(112,128)$ with 48. Check against $(32,128)$ or $(128,144)$ at identical step count and half the steps at reference resolution. Require the peak fine-grid gap below 0.25% and the half-step-count gap divided by three below 0.10%. Evaluate the complete periodic interpolant of $f_{\rm ref}-F$ with split Nyquist and add analytic $F$ at the destination even for downsampling. These are discrete reference checks, without a continuum guarantee.

Compare signed density amplitude of the first wave. For L/T record additional untimed, equally spaced histories at a spacing of at most 0.125. Fit a damped cosine with free phase and frequency for L on $[2,16]$ and log absolute amplitude for T on $[10,16]$. Compute per-case linear theory by solving
$$1+\sum_b\frac{p_b}{k^2 s_b^2}(1+\zeta_b Z(\zeta_b))=0,\quad
\zeta_b=(\omega/k-c_b)/(\sqrt 2 s_b),\quad Z(z)=i\sqrt\pi\,w(z)$$
with the Faddeeva function $w$, beam weights $p_b$, initial roots $1.4-0.15i$ and $0.28i$. Compare $\operatorname{Im}\omega$ and the simulated rates. For N report the log slope at the eight positive times against the nonlinear reference and a linear initial-value prediction. An asymptotic exponential is inappropriate for this transient.

## A. Cause and frozen deployment

Rebuild cost-split for the first four previously opened cases of seeds 2026121802 and 2026121812. Run width 40, rule 96, 64 steps and direct neural evaluation. Reproduce the job's *sampled* median to its rounding precision on $16^4$ every ninth node of $144^4$, at times 8 and 16, against $64^4$ with 1024 steps. Check independently against the old archives. Also measure four frames and all $144^4$ points. Control one change at a time. Try 128, 256, 512 steps and compare direct and interpolated decode at 64 and 512 steps. At 512 interpolated compare widths 16, 32, 40, shifted rule orders 64, 96, 128, and retraining on 96 instead of 64 velocity points using the original ten training trajectories, 16 spatial points, 512 steps and 33 snapshots. Retain 40 neural outputs, same Fourier inputs, seed 20261218, 8000 direction and 512 joint Adam updates. Retain 64 Fourier tests per velocity axis for the training-resolution control and report test coverage. Use the original checkpoint for the 64 control. The rerun controls are diagnostic only.

Freeze the inherited L/T weights from s2l and m2t, width 40, 512 Crank–Nicolson steps, order 96 with 7 spatial nodes per axis, original neural weak tensors, new cardinal interpolation of the 64 native velocity values during decode. N uses the v2t checkpoint (network seeds 2026121853 and 2026121854), width 16, 48 steps and order 192 on all axes, learned spatial and velocity factors interpolated during decode. Use the original shifted trapezoid rules (offset 0.375), ordered product test rows covering 98% of each column with at least four times the width, thin QR weak Galerkin tensors and analytic initial-condition projection. Require relative residual at most $10^{-10}$ with at most 60 corrections. Preserve the original weak dynamics to isolate the decoder change. Enter B only after A qualifies. If a primary configuration fails, preserve the failure and preregister any revision with new cases.

## B. Comparisons at the same target

Use real FFT nonlinear Strang and uniform centered finite differences in position and velocity, propagated by Strang using exact exponential subflows of the circulant stencils. Use the finite-difference Poisson symbol on that arm. Include a perturbation FFT with analytic background and a linearized mode solver (second and fourth order) for the weak-wave cases. Keep failed candidates visible. Validate FD convergence by joint refinement on smooth initial data against a finer spectral reference and check its space symbols separately. Freeze the detailed stencil, step ladder, interpolation and per-family finite search grid in a registration supplement **before** comparator measurements. Time the native grid and schemes on smaller grids including timed interpolation. Include the coarsest joint pass by total points and the fastest qualifying measured configuration. Give no ratio for an unmatched comparator. All bank and competitor timings entering a ratio must be freshly paired in the same allocation.

## C and D. Conditional extensions

After successful A and B, use the same Landau family at one, two and if feasible three position–velocity pairs. Use common per-axis sides including 16, 24 and 32 where memory allows. Test width and quadrature prefixes for eligibility. Time on the same GPU within a dimension plot, with stage breakdown and every comparator. Count the full tensor quadrature nodes separately from preassembled online work. Test whether the fastest matched ratio grows monotonically with dimension at each common size and whether the measured node count grows linearly with side. Fit slopes only with at least three eligible sizes. Freeze the dimension-specific reference and grid menu before C. After committing A through C, use remaining budget for an extended cold-beam transient with target relative to the full distribution. Freeze this extension before its first job.

## Timing, replay and resources

Use synchronized stage boundaries with the entire latency measured from input projection to completed device fields on the same invocation. Inputs, fixed geometry, trained native factors and offline operators may be resident. Include interpolation and background addition. Exclude compilation, transfer and diagnostics. Warm once, burn GPU for at least 0.2 s before each of three measurements per case. Save repetition arrays. Take medians over repeats, then cases, and count errors above threshold and times above three times the within-case median. Use 2000 paired whole-case bootstrap draws, seed 20261211, reselect the cheapest eligible comparator in each resample with lexical tie break. Report 95% percentile intervals conditional on eligibility, misses, and comparator time divided by model time. Claim a win only if the interval lies wholly above unity. No pooling clocks across allocations. Use a single GPU type within a figure.

Re-decode saved coefficients from checkpoint factors independently in NumPy. Use orthogonal reference projections with residual norms or a second complete reconstruction and block reductions. Independently recompute reported errors from block sums. Require agreement within $10^{-8}\max(1,|x|)$ and require cyclic swaps of cases and shifts by one time on real outputs to fail that check. Check signatures of output samples or moments where errors alone can be small. Reject nonfinite, unconverged, incomplete or contaminated timings. Verify job, source, checksums, logs, GPU preflight, x64, highest matmul and terminal accounting before acceptance. Archive failed attempts and report amendments.

Use only Tufts gpu partition with private v1_ jobs, namespace vlasov4d-onepct, at most eight concurrent. Reserve 10 GPU-hours for A, 32 for B, 12 for C and 6 for recovery or D, reallocatable within 60 total including failures. Use A100/H100 for diagnostics and H200 for large arrays. Stop before exceeding the budget.
