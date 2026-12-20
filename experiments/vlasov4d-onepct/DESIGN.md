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

## Registration B1 · Comparator details fixed before comparator measurements

The first A trajectories were visible at registration. A's thresholds and cases remain unchanged. The diagnostic requests initially specified H100. While pending they were updated to one available A100 each, with the same IDs and inputs recorded in checks/queue.txt. No timings are taken from those jobs.

Compare on the complete A ladder, retiming the frozen bank on the same H200 in the same job as its competitors. Use the same four paired cases. Use real FFTs for nonlinear Strang (FFT), real FFTs for the perturbation with the analytic translated background source (Delta), and an eighth-order centered finite-difference stencil (FD8) in both position and velocity. FD8 uses the same split time stepper. The exponential of the periodic stencil is applied by diagonalization, so this is a finite-difference spatial discretization with an FFT implementation. The positive-offset weights of the first derivative are $(4/5,-1/5,4/105,-1/280)$ divided by the spacing. For Poisson use the centered second derivative with positive-offset weights $(8/5,-1/5,8/315,-1/560)$ divided by squared spacing, zero row sum, and the centered first derivative for the field. Remove mean charge in every case. Use the unmodified Fourier symbols for FFT and Delta. Apply complete cardinal interpolation in the query for a change of grid, including the sampled background for FFT and FD8, with analytic background for Delta. For downsampling evaluate all source modes. Equal grids skip interpolation.

Validate the second-order joint limit with sides 32, 64, 128 and 16, 32, 64 time steps on the first two open Landau cases over $T=2$ with four outputs against $(16,96)$ spectral with 2048 steps. Compare at all output nodes. Require the final observed median order in [1.7,2.3]. Check first and second stencil symbols separately on a unit sinusoid at sides 8, 16, 32 for order in [7.4,8.6] on the final pair.

The finite menu below restricts expensive native tests while including intermediate time steps near the previous accuracy thresholds. No continuous optimum is inferred. Grids give the number of position and velocity nodes per axis. At every output size test all listed grids, including transfer from a finer source for coarse output. Distinguish this last operation from genuine coarse interpolation. Keep only one copy of identical configurations.

|Family|Method|Native steps|Other grids and steps|
|---|---|---|---|
|L|FFT, Delta|48, 64|$(4,32),(6,40),(8,48)$ each at 48, 64|
|T|FFT, Delta|72, 88|$(4,32),(6,40),(8,48)$ each at 72, 88|
|L, T|FD8|same as FFT|$(10,32),(12,48),(16,64)$ at the larger native step count and 112|
|N|FFT, Delta|8, 16|$(56,112),(64,120),(64,128),(80,128)$ at 8|
|N|FD8|8, 16|$(80,128),(96,144),(112,160)$ at 8|
|L, T|linear Strang|48, 88|velocity sides 32, 48 at 48, 88|
|L, T|linear fourth order|12, 24|velocity sides 32, 48 at 12, 24|

The linear mode solver uses the separable initial condition. Evolve a single complex amplitude on one velocity axis, integrate density by periodic trapezoids, recover the partner wave by symmetry and add $F$. Use spectral differentiation of the marginal equilibrium. The fourth-order step composes three second-order steps with weights $w,1-2w,w$ where $w=1/(2-2^{1/3})$. Time interpolation of the amplitude, assembly of the velocity factors and reconstruction. Its native label means native velocity side. There is no spatial evolution grid. The linear prediction for N is limited to the A physics diagnostic given the previous linearization failure.

Report the least-time joint pass for each method by native, strict coarse (both sides at most destination and at least one smaller), and all sources. Also report the smallest passing strict coarse source by point count then time. Include every timed configuration and accuracy in the report or its generated supplement. Store synchronized repetitions with per-case block scores and physical signatures. Repeat eligibility and selection in every paired resample. No speed claim for a nonqualifying method or a ratio interval containing one. Defer C until A and B are committed and audited.

## Registration C1 · Same physics across dimensions

The comparison panels are in progress. This design is conditional on A and B and uses no B timing to select the bank. Run the dimension panel only after the B commit. Use the Landau box and horizon, fresh PCG64 seed 2026121975 with four paired cases. Keep the four output times. Set the number of position–velocity pairs $p=1,2,3$ with common $n=12,16,24$ on one H200. At $n=24$ the largest field has about 191 million points. At $n=32$ a single field would have over a billion entries and full trajectory FFT storage and verification workspaces could exceed the device. Restrict this comparison to the common smaller sides, including under-resolved native comparators. Sampling a solution there does not certify resolution of fast velocity oscillations.

Use full nonlinear reference trajectories on $(6,48)$ at 1024 steps, with $(8,64)$ at the same steps and $(6,48)$ at 512 for checks. Apply the A reference thresholds. Assess transfer to the requested sides with the same perturbation convention. FFT and Delta use $(4,48)$ and $(6,48)$ at 64 steps. FD8 uses $(10,48)$ at 64 steps. Also test FFT, Delta and FD8 native at 64 steps. Use linear Strang on 48 and 64 velocity nodes with 64 steps and fourth order on 48 nodes with 32 steps. Include transfer, and use the same repetition, burn, score, replay and bootstrap rules. Report the fastest eligible competitor overall and by method. If either native resolution or the approximation fails, still report errors. Exponents are ordinary least squares against log side, conditional on passing at all three sizes. Use identical side and dimension sets for pooled comparisons.

**Architecture scope.** To avoid changing the architecture between dimensions use a symmetry-reduced trained bank for all three. This is a separate test from A. Write
$$
f=F+\sum_{i=1}^p h(z_i,v_i)\prod_{j\ne i} H(v_j).
$$
This exactly represents the initial condition and the linearized evolution. It omits nonlinear cross-axis modes. Full nonlinear references measure the omission. The marginal weak equations retain self-interaction. By symmetry there is one independent coefficient solve. A favorable comparison here would be limited to sparse, exchangeable initial waves.

Reuse the trained Landau velocity network of A at its native nodes. Fit an ordered joint linear readout on the same ten training parameters from 1D1V spectral snapshots at $(16,64)$, 512 steps, 33 frames including initialization. Use spatial frequencies zero through two, the same QR projection and normalized snapshot SVD. Compare widths 8, 16, 24, 32 crossed with 40, 64, 96 shifted velocity points and seven shifted spatial points, including the native network interpolation in the weak assembly. Use at least four times the width in ordered tests covering 98% of each column. Evaluate the full marginal rule once by symmetry. Record both the actual offline node count and the implied tensor count without symmetry. Use 512 Crank–Nicolson steps, the A residual gate, and time width 24 at order 96 at every dimension. Draw cases only after fitting and freezing. Record the minimum passing width and order among tested pairs, prioritizing width. Re-evaluate the full-grid errors from reference inner products with the additive space. Compare the timed arm with independent full-grid block sums and corrupt the case/time alignment. Assert no trend where sensitivity would be a property of symmetry or a handful of timings.

## Amendment B2 · Post-data memory recovery

The cold-beam timing attempt bN, job 8490482, logged failed allocations of a complete eight-frame output at the largest size during case zero. Reject the whole allocation, including completed earlier timings. Preserve logs, hashes, accounting and any returned outputs. No score, clock or selection from that attempt enters the results.

Repeat the complete B1 cold-beam menu on one H200 under bNr. Leave every case, time, source, ordering, repetition and metric unchanged. Keep the reference on the host between scoring calls, transferring individual frames only after the timer. For native Delta include the final analytic background addition directly in the frame write of the final drift to avoid a second whole output allocation. Keep transfer and addition charged to the request. No other solver changes. If audit evidence or allocation gates fail again, register any further change before measuring.

## Verification amendment B3 · Floating-point metadata

The first offline replay of bL required exact dictionary equality for all test metadata. The recomputed condition estimates differed in the last floating-point digits. Keep exact checks on all configuration values and integer counts. Compare numerical condition estimates and measured coverage to $10^{-12}$ absolute or relative. Retain the original $10^{-8}$ replay tolerance, block, negative-control and log gates without change. No new measurements or selection changes.

## Registration D1 · Longer cold-beam transient after the A–C commits

Extend N from $T=0.3$ to $0.9$ and score all 24 equally spaced positive frames, also giving nested windows through $0.3$ and $0.6$. This stretch target is the peak relative to the **full** distribution, at most 1% in both median and worst case. Retain the perturbation scores explicitly. This is an accuracy challenge only. No saturation or timed claim.

Hold the original v2t checkpoint as a frozen extrapolation control. Train a second bank on the original eight N training cases with unchanged angular and velocity grids $(112,128)$, 144 steps, 25 snapshots per case, same two coordinate networks, seeds 2026121853 and 2026121854, 4000 Adam updates, exact least-squares readouts and normalized snapshot SVD. Keep 48 spatial and 32 velocity factors, 96 joint spatial directions and the first 24 ordered columns. Check the codes, reconstruction errors, ordering and orthogonality separately before committing the trained checkpoint. Use width 16 on both, the same 192-point-per-axis shifted weak assembly and relative residual threshold as A, and 144 coefficient steps. No tuning or extensions using test data.

Draw four held-out cases from the unchanged box at seed 2026121976 after checkpoint verification. Use nonlinear spectral Strang reference on $(128,144)$ at 144 steps, a $(144,160)$ refinement and 72-step time check. Apply the A refinement thresholds to the full distribution for the full target and report the perturbation-normalized gaps separately. Decode on the whole reference grid. Save coefficients, projections, complement norms, case parameters, block sums and field samples. Reconstruct and rescore independently and repeat case and time corruption gates. Report the best possible in-span error by orthogonal projection for each bank as a diagnostic. This separates limited representation from inaccurate evolution. Stop after the registered challenge, including a negative result. Reserve up to six GPU-hours within the existing total.
