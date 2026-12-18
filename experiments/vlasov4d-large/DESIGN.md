# A high-resolution test of the ordered bank for electron Vlasov–Poisson

## Registration P · 2026-12-18 · before classical qualification

The single family is long-time Landau damping of an oblique wave packet. The aim is to test the cost of recovering the *whole* distribution after phase mixing. The previous long-horizon study needed few spatial nodes. Here four non-collinear waves have comparable physical wave numbers, with distinct integer wave vectors in a larger box. Both spatial axes oscillate rapidly. The fundamental cell cannot be shortened by a common period (the determinants of the first and last wave pairs are coprime). Small perturbations allow a strong linearized classical comparator. Any conclusion must distinguish exploiting the sparse spectrum from beating uniform full-order discretizations.

Write $z=\kappa x$ on the square of period $2\pi$, $v\in[-6,6)^2$, $\kappa=k/\sqrt{977}$ and $F=\exp(-|v|^2/2)/(2\pi)$. Evolve the full nonlinear problem

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
E=-\nabla_x\phi,\qquad -\Delta_x\phi=1-\int f\,dv,
$$

$$
f(0)=F\left(1+a\sum_{q\in Q}\cos(q\cdot z)\right),\quad
Q=\{(31,4),(4,31),(30,-4),(-4,30)\}.
$$

Use the v2 periodic spectral translations, mean-free Poisson and symmetric drift–kick–drift splitting, combining adjacent half drifts. All fields use left endpoints. Draw $(a,k)$ independently with NumPy PCG64 uniform on $[0.000012,0.000020)\times[0.49,0.51)$ as a two-column matrix. Seeds and counts for pilot, training and sealed evaluation are 2026121840 (2), 2026121841 (8) and 2026121842 (6). Neither training nor held-out cases enter the pilot. No model training or timing until the classical check is archived and its evidence added here. Freeze weights before opening evaluation.

Use $T=36$. Score all 24 evolved frames every 1.5, with every fourth frame the output subset. For a grid written $(X,V)$ there are $X^2 V^2$ values. Use the maximum over the requested times of

$$
e(t)=\frac{\|f(t)-f_{\rm ref}(t)\|_2}{\|f_{\rm ref}(t)-F\|_2}.
$$

Evaluate on every reference point after periodic trigonometric interpolation with split Nyquist. Target 1% on the perturbation. Reference $(80,96)$, 1152 steps. Check each pilot and later each evaluation case at $(128,112)$ with equal steps by interpolating the reference up to the fine grid, and at $(80,96)$ with 576 steps. Require the fine-grid discrepancy and one third of the step-halving gap (conditional second-order estimate) each below 0.2% on every case. This checks discretization on the stated velocity box, without bounding the continuum error. Repeat the full solver at $(48,64),(64,64),(64,72),(64,80),(64,88),(64,96),(72,96)$ at 1152 steps. Require a sampled grid smaller than the reference passing the target on both cases.

Also measure the relative Fourier norm of $f_{\rm ref}-F$ in indices $|j|\ge31$ on the first spatial axis and $|j|\ge34$ on the first velocity axis, separately at the final time. For a uniform tensor Fourier representation with $X<62$ or $V<68$, at least one such band is absent. Since $62\cdot68>64^2$, this covers every such grid below $64^4$ points, including rectangles. Require **both** bands on **each** case to exceed 1% plus the sum of the two reference diagnostics. This bound is relative to the discrete reference and does not apply to sparse mode solvers. Failure of the pilot criteria stops the study for review. No search over families.

Keep independent block reductions of squared errors and denominators, spectra, and samples. Reconstruct scores and missing-mode norms independently with a tolerance of $10^{-8}\max(1,|e|)$. Demand a failed comparison for each corrupted trajectory with cyclic case substitution and one-frame time shift. Validate full solver sign, reversal or step composition, conservation and interpolation on a tiny local GPU test. Persist full version, checkpoint and seed provenance, precision, per-job checksums, logs and accounting. Require double precision, highest matmul, GPU preflight and clean logs. Restrict local execution to one smoke at a time. Reserve 3 GPU-hours for qualification, 4 for training, 6 for refinement, 16 for matching, 4 for scaling and 7 for recovery including failures. Ceiling 40 allocated GPU-hours. Prefer H200 for the largest grids. Stream refinement in short blocks to fit 80 GB devices if no H200 is available. Use only Tufts gpu jobs under vlasov4d-large with prefix vl_.

## Planned production, to be finalized before training

Use one extended v2 trained velocity network with spatial Fourier products, ordered by SVD, prefix-energy Fourier tests and weak Galerkin dynamics. Compare widths 32, 48 and 64 on a shifted lattice with a finer integration check. Include interpolation, solve and decode for all dense fields. Give separate median, worst and joint matches for both time windows, with reselection on each of 2000 paired case resamples (seed 20261211). Time a nonlinear spectral and centred menu and a classical linearized mode method. Fit log cost against log points for the whole query and stages. Final meshes, schedules, gates and exclusions follow the classical evidence. No model results will enter that decision.

## Coordinator correction · 2026-12-18 · local scheduling only

The coordinator withdrew the raw process count because it included all four prompts. After sourcing `/etc/profile.d/jax-mem.sh` and setting highest matmul precision, use only the [shared launcher named in the addendum](BRIEF.md#addendum). It serializes admission and waits for capacity below three memory-limited scopes. The lane holds its own lock for the entire call. No direct local invocation of `jaxrun` is allowed. This resolves [the earlier question](QUESTION.md) without changing the scientific design.

## Registration S · 2026-12-18 · production conditional on qualification

Only the pilot may inform whether to proceed. Its archived evidence must follow below before training. Limit scope to one Landau packet, one trained network, one complete time trajectory per timed request, and three large-grid scaling cases. No searching over seeds, tolerances or deployment steps.

### Network and dynamics

- Use the nonlinear reference method on $(80,96)$ with 1152 steps for eight training cases. Include initialization and 48 equally spaced evolved states per case. Normalize each $f-F$ by its own norm. Retain the mean and sine and cosine functions of the four input waves and the two differences $q_1-q_3,q_2-q_4$. The encoder and decoder both use the given parametric input, with no learned initial-condition predictor.
- Following v2, train a shared velocity MLP on the leading 64 velocity directions from both unfoldings. Use 36 Fourier pairs, two 192-unit SiLU layers, 64 outputs, seed 2026121843, Adam with cosine schedules. Start with 8000 updates at initial rate 0.003, using Fourier-resampled targets on 192 nodes and orthogonality penalty 0.01. Apply thin QR and SVD to all projected snapshots. Refine shared layers for 512 updates at initial rate $10^{-5}$ on the joint reconstruction objective with snapshot codes fixed. Refit the dense product readout by QR and SVD in descending energy order. Archive weights, snapshot codes and normalized spatial projections. Require the independent readout check and commit the checkpoint before drawing evaluation cases.
- Take prefixes $r=32,48,64$ of this one bank. Order real product Fourier test rows by summed prefix energy on the training mesh. Take the smallest multiple of four covering 98% of every column with $M\ge4r$. Use thin QR of the tested basis and the v2 weak Galerkin projection. With $g=f-F$ the coefficient equation is $\dot c=\kappa Lc+(Jc+H(c,c))/\kappa$. Both $F$ and $g$ contribute to acceleration. Project the analytic initial wave once per unit amplitude by the same quadrature. The online encoder applies this map to the query amplitude.
- Assemble drift, field and nonlinear tensors by shifted periodic product integration on $101^2 b^2$ nodes offset by 0.375 cell per axis. Use $b=256$ for deployment. Check $b=320$ at width 64 with unchanged tests and steps, reporting the peak relative difference normalized by the reference perturbation. This is a factorized tensor integration rule with preassembled contractions. Report actual node and test counts. Use Crank–Nicolson at 1152 steps with relative residual tolerance $10^{-10}$, at most 60 corrections per step. Any nonfinite or unconverged trajectory invalidates that configuration for speed claims.

### Frozen classical menu

The full nonlinear methods use the same equation, Poisson solve and Strang schedule as the pilot. The alternative centred symbol substitutes the second-order centred derivative frequency for transport. Include deliberately under-resolved controls. Never discard a finite competitor just because a smaller grid is expected to fail.

| Solver | Spatial side | Velocity side | Steps |
|---|---|---|---|
| Spectral | 48, 64 | 64 | 192 |
| Spectral | 64 | 72 | 192, 384 |
| Spectral | 64 | 80 | 96, 144, 192, 240, 288, 384, 576 |
| Spectral | 64 | 88 | 192, 288, 384 |
| Spectral | 64 | 96 | 144, 192, 240, 288, 384, 576 |
| Spectral | 72 | 96 | 192, 384 |
| Spectral | 80 | 96 | 192, 384, 576 |
| Centred | 64 | 80 | 192 |
| Centred | 80 | 96 | 192 |
| Linearized Strang | active waves | 96 | 96, 144, 192, 240, 288, 384, 576, 1152 |
| Linearized fourth order | active waves | 96 | 48, 72, 96, 144, 192, 288 |

The exhaustive primary menu includes a classical approximation that exploits weak amplitudes and bypasses uniform spatial grids. Also show the nonlinear-only subset explicitly. For each active complex amplitude $h_q$ solve
$$
\dot h_q=-i\kappa(q\cdot v)h_q+
\frac{i(q\cdot\nabla_v F)}{\kappa |q|^2}\int h_q\,dv .
$$
Use exact drift, periodic spectral differentiation of $F$, trapezoidal moments, and explicit field kick. Interchanging both axes supplies two partner waves from the other two. Use Strang or its symmetric composition with fractions $w,1-2w,w$ where $w=(2-2^{1/3})^{-1}$. Evaluate all four waves at every requested grid point. Both methods omit nonlinear wave coupling and face the identical nonlinear reference. A local reversal smoke found a nonzero mean from sampling the analytic derivative at the unpaired endpoint. Periodic differentiation fixed it before any timing.

### Timings, matching and fits

- On one GPU, use all six cases, all 24 evolved frames returned on $(80,96)$ for **every** configuration. Score both time windows from that one request. Include phase and initial state assembly or amplitude projection, evolution including frame extraction, and full interpolation or decode. No interpolation is charged to a native full-order solve. Parameters and static tables are resident. Exclude compilation, offline work, host transfers and scoring. Synchronize at stage boundaries. Shuffle by PCG64 seed 2026121844, compile and warm once per block, burn the GPU for at least 0.2 seconds before each of three repetitions. Persist all stages, residuals, iterations and actual output scores. Require identical measured statistics and coefficients across repeats. Retain outliers, counting total-query repetitions above three times their case median.
- Use medians over repetitions then cases. For each width, time window and menu select the least median time satisfying the median, maximum or both error thresholds set by that width, ties by configuration label. Report classical time divided by model time. Every resample repeats the selection, with conditional intervals and unmatched counts. No point match means no measured speed ratio. Require a lower interval endpoint above unity for a speedup, separately flagging any failures of the 1% target or physics checks. Primary inference uses the joint dense comparison on the inclusive menu at width 64. Other comparisons are registered secondary results. Do not infer an advantage from an unmatched same-grid ratio.
- For scaling use a separate allocation, the first three held-out cases and $N=64,72,80,96,112$. Time spectral Strang and linearized Strang at 192 steps, and width 64 at deployment settings. Return six evolved output frames on every $N^4$ point, score there against the reference trigonometric series evaluated at those nodes. The model still computes all 24 coefficient vectors. Fit $\log t$ against $\log n$, $n=N^4$, by ordinary least squares over all five grid sizes per stage with nonzero cost and per complete path. Give a second descriptive throughput fit for the contiguous largest suffix within a factor 1.5 of the smallest observed time per point, at least three sizes. No cross-allocation comparison. These are fixed-step cost measurements.
- Use paired case bootstrap throughout, 2000 draws with NumPy PCG64 seed 20261211, percentile 95% intervals. Hold the trained weights fixed. Report measured maxima and counts above target. Report when comparison margins are within the sum of observed refinement diagnostics. No multiple-comparison adjustment.

### Physics and verification

On the common output mesh, compute the signed density cosine amplitude of the first wave, mean mass, total kinetic plus electric energy, distribution norm and electric energy. Fit a damped sinusoid $e^{\gamma t}(A\cos(\omega t)+B\sin(\omega t))$ to the signed amplitude divided by its analytic initial amplitude at all dense times from $t=4.5$ onward. Initialize $(-0.15,1.415,0.8,0.15)$ in order $\gamma,\omega,A,B$. Report empirical rates against each nonlinear reference. Flag absolute rate or frequency discrepancy above 0.02, non-damping, or peak relative mass, energy or norm drift above $10^{-6}$ against the sampled initial state. These flags assess physical usefulness independently of matching.

Independently rebuild network outputs, readout, selected tests, linearized fields and coefficients with NumPy. Use reference projections and orthogonal remainder norms for exact whole-grid re-scoring, plus direct witness samples. Retain separate spatial block sums for every timed method and independently check the physical diagnostics against moments and Fourier energy. Require the registration P tolerance and rejection of cyclic case swaps and frame shifts for each scored trajectory, grouping cases within the relevant cohort. Bind the numerical checks to the original code, log, accounting and checksums. No training or speed claims from incomplete attempts.

## Classical pilot evidence

Job 8471467 at `36f86261b485c4b092b9ec2bab4685f70e20a5c7` on NVIDIA A100 80GB PCIe. Qualification **passed**. Values below are percentages of the perturbation norm.

| Diagnostic | Pilot A | Pilot B |
|---|---:|---:|
| spatial band | 50.06865% | 50.07103% |
| velocity band | 64.89587% | 63.1612% |
| time estimate | 0.012744% | 0.01281924% |
| fine | 0.007151026% | 0.008426084% |
| half | 0.03823201% | 0.03845772% |
| g48v64 | 187.0132% | 188.4883% |
| g64v64 | 138.7254% | 138.203% |
| g64v72 | 43.55938% | 37.8645% |
| g64v80 | 0.3702871% | 0.2618079% |
| g64v88 | 0.007607374% | 0.009115183% |
| g64v96 | 0.007135165% | 0.00885014% |
| g72v96 | 0.007796516% | 0.009707431% |

Grids passing on both cases include g64v80, g64v88, g64v96, g72v96.
Grid labels give spatial side after g and velocity side after v. Fine and half are the full spatial and time refinement gaps. See [the independent checks](checks/pilot.json).

## Amendment A1 · 2026-12-18 · post-data diagnostic only

The first scaling log shows larger bank errors away from the training velocity nodes than on them. The scaling job already stores its coefficients and sufficient reference statistics. With no new solves, test whether the learned velocity functions between those nodes account for the discrepancy. Keep every registered result intact. This diagnostic creates no timing or matching candidates and cannot change any selection, cohort, grid or threshold.

For all registered scaling cases, sides and output times, retain the original direct decode and evaluate an alternative diagnostic field. Use the identical saved width-64 coefficients and spatial modes. Evaluate the bank at the 96 training velocities in each axis, include the equilibrium, then evaluate that field's periodic trigonometric interpolant, with split Nyquist, at the requested velocities. Compare each decode against the same sampled reference, and report their relative distance with the same denominator. Require the two paths to agree at the training resolution. Verify the interpolation independently with complex and real Fourier formulas and rerun case and time corruption controls. Check equality of the saved coefficient sequences across grids before attributing a difference to the decoder. Report medians and maxima as descriptions, without extrapolating a speed for this alternative.
