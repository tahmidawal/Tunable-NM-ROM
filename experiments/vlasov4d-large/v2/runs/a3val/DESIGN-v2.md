# V2 · Nonlinear beam interactions on a four-dimensional grid

## Registration A · Before the classical development run

This is a new experiment in response to the coordinator's nonlinear follow-up. V1 remains available under its original design. No model training, tuning or timing enters selection here. Registration B will append the qualification evidence and freeze implementation choices before the first V2 bank fit or timing and before opening held-out cases.

### One candidate and two necessary gates

Use the same periodic, electrostatic 2D2V splitting convention as V1. Let $z=(x,y)$ be periodic angles, $w=(u,v)\in[-6,6)^2$, $K=k/13$, $\sigma=0.128$, and $H$ be the equal mixture of normal densities centered at $\pm3$ with this standard deviation. Let $F=H(u)H(v)$. The four cold populations stream into one another. With $Q=\{(12,1),(1,12),(13,-2),(-2,13)\}$, solve

$$f(0)=F\left[1+a\sum_{q\in Q}\cos(q\cdot z)\right],\quad
 f_t+Kw\cdot\nabla_z f-E\cdot\nabla_w f=0,\quad
 \widehat E_j=\frac{i j}{K|j|^2}\widehat{\int f\,dw}_j,\quad \widehat E_0=0.$$

Narrow velocity peaks make electric deflection substantial relative to a beam width. Neighboring oblique waves allow nonlinear mixing. The initial spectrum is prescribed, the solution spectrum is unknown. This tests finite-amplitude transport over $T=0.3$, without claiming a long-time instability or saturation. Draw independent uniforms $a\in[0.030,0.034)$ and $k\in[0.49,0.51)$ with NumPy default_rng, two columns per row. Use 2 development cases (seed 2026121850), 8 training cases (2026121851) and 6 sealed test cases (2026121852). Seeds for network, timing permutation and paired case bootstrap are 2026121853, 2026121854, 20261211.

Measure peak $\|f- f_{ref}\|_2/\|f_{ref}-F\|_2$ at all 8 equally spaced evolved frames (dense) and separately at frames 4 and 8 (output). The target is 1%. Qualification requires both development cases to pass every condition.

* Reference is spectral Strang, $(N_x,N_v)=(112,128)$ and 48 steps. Prolong to $(128,144)$ by cardinal trigonometric interpolation for comparison with a fresh finer solve. Require peak gap below 0.25% and estimated time error (gap to 24 steps divided by 3) below 0.1%. Enforce these and the band condition again on each test case.
* At the final time require both relative Fourier tails, $|j_x|\ge24$ and $|j_u|\ge43$, individually above the target plus both refinement allowances. A smaller uniform band-limited grid in either coordinate cannot approximate even that frame. Even allowing Nyquist endpoints this requires $N_xN_v\ge48\cdot86>64^2$ for square spatial and square velocity grids. This argument concerns uniform Fourier output spaces only. Directly screen $(40,96),(48,80),(48,96),(64,64),(64,96),(80,112),(96,120),(112,120)$ at 48 steps with prolongation. Require at least one passing grid and no subthreshold-size pass.
* The best linearized solver must miss by at least **10 times** the target on each case, for both sampling windows. For every input mode evolve the exact split linearized equation about $F$ on the reference velocity grid. Include symmetric second order and the symmetric fourth order triple composition, each with 8, 16, 32 and 48 steps. Reconstruct the whole distribution. These are all linearized menu entries. Qualification is on actual errors, independent of cost.

A miss stops this design. Record any subsequent amendment before using it, retain the original and report both. No post-data menu, cohort, matching or regime optimization.

### Common analysis and resources

Plan a coordinate network trained on reference unfoldings and an ordered span fitted to joint snapshots. Infer all spatial factors from data, use the known initial condition for cold projection only, use a shifted tensor quadrature for the weak solve, and charge Fourier interpolation of the learned factors to every decode. Test widths 8, 12, 16, 24 with 16 primary, 48 coefficient steps. Compare to the entire linear menu, the nonlinear spectral ladder with step refinements including the reference and centered-symbol controls. Compare both median and maximum across cases and their conjunction. Reselect fastest admissible configuration inside 2000 paired resamples. Use fixed workloads within one GPU job, highest matmul precision and float64, clock burn and synchronized stages, storing all repetitions. Fit log time against log grid points only for accurate sizes. Check density rate and conservation on both sides. Save coefficients, reference projections and residual norms for independent re-decoding, direct error block sums, diagnostics and wrong-case and wrong-frame challenges. Agreement tolerance $10^{-8}$ scaled by the larger of one and absolute value. Hold back all timings and training until registration B.

Reserve at most 38 additional GPU-hours, including failed jobs. Initial ceilings in GPU-hours are 2 for pilot, 3 for training, 12 for six refinements, 7 for matching, 5 for scaling and 9 for contingency. Use the Tufts gpu partition and private vl_ attempts on 80 GB or larger GPUs with H200 preferred for peak storage. Checksums precede deletion. As in V1, the coordinator correction supersedes prompt counting. Local smokes use the shared local-slot.sh wrapper under the lane lock after sourcing jax-mem.sh. Pre-pilot smokes checked mass, field sign, split grouping, interpolation, scoring and both linear reversals.

## Classical pilot evidence

Job 8475129 at `31524c599aaa3bc7e1b4e9b13a5f60038d048d1b` on NVIDIA A100 80GB PCIe. Qualification **passed**. Values below are percentages of the perturbation norm.

| Diagnostic | Pilot A | Pilot B |
|---|---:|---:|
| spatial band | 5.792346% | 5.487864% |
| velocity band | 2.005649% | 2.009685% |
| time estimate | 0.001248052% | 0.001244128% |
| fine | 0.1046435% | 0.1107621% |
| half | 0.003744157% | 0.003732385% |
| g40v96 | 11.81556% | 11.24597% |
| g48v80 | 38.91636% | 41.19901% |
| g48v96 | 10.87137% | 10.35732% |
| g64v64 | 164.6544% | 174.3504% |
| g64v96 | 7.084998% | 7.501279% |
| g80v112 | 1.011842% | 1.071187% |
| g96v120 | 0.3635199% | 0.3848192% |
| g112v120 | 0.3635199% | 0.3848191% |
| linear8 | 16.96803% | 16.06575% |
| linear16 | 16.96432% | 16.06224% |
| linear32 | 16.9634% | 16.06138% |
| linear48 | 16.96324% | 16.06122% |
| fourth8 | 16.96309% | 16.06109% |
| fourth16 | 16.9631% | 16.06109% |
| fourth32 | 16.9631% | 16.06109% |
| fourth48 | 16.9631% | 16.06109% |
| best output linear | 16.96309% | 16.06109% |

Grids passing on both cases include g96v120, g112v120.
Grid labels give spatial side after g and velocity side after v. Fine and half are the full spatial and time refinement gaps. See [the independent checks](v2/checks/pilot.json).

## Registration B · Production protocol

The qualification values appended above are the only scientific observations used in this registration. The match is limited to the prescribed family and a single bank. No conclusions about arbitrary beams or late-time behavior are planned. The first test draw follows checkpoint verification and commit.

### Ordered bank and interpolation

Use all eight training cases on the reference mesh and steps, including the initial state and eight evolved frames. Normalize each $g=f-F$ by its own Euclidean norm. Regenerate this stream twice. In the first pass sum the marginal Gramians of the spatial and velocity unfoldings, using exchange symmetry to share the two spatial axes and the two velocity axes. Learn 48 spatial and 32 velocity directions. As in V1, use two 192-wide SiLU layers, Adam at initial rate 0.003, cosine decay, mean squared direction loss with orthogonality penalty 0.01, here for 4000 iterations per network with consecutive seeds starting at the network seed. Give the networks complete real Fourier inputs on their native axis, omitting the constant and Nyquist sine. Fit the last affine map by least squares followed by thin QR. The trained axis values have unit RMS. This is supervised coordinate training followed by a closed-form joint readout. No solution wave numbers are supplied to either.

On the second pass project the normalized distributions into this tensor span. Learn 96 joint spatial directions by the principal axes of the spatial unfolding. Fit the ordered product readout by SVD on these projected snapshots. Archive the projected targets and codes, and separate truncation in the factor space from readout error. Use prefixes 8, 12, 16 and 24. The prescribed perturbation enters the initial-value projection and the diagnostic. It supplies no basis columns.

The decoder applies the complete cardinal trigonometric interpolants of the **native network values** on all axes, including split Nyquist. Carry out interpolation of both sets of axis values and reconstruction of the two-dimensional spatial factors inside the timed decode, even for native sizes. Contract the velocity factors with the ordered coefficient-weighted core, reconstruct the full array, and add $F$. Only native factors and cores, analytic background and parameter-independent interpolation or frequency tables may be resident. The same output nodes and full fields are required of every solver.

### Off-mesh weak equations

Use learned product tests from the tensor span ordered by summed squared loadings over the prefix, evaluated on the training lattice. Take the smallest multiple of four with $M\ge 4r$ covering at least 98% of every column, then thin QR of the tested map. Preassemble weak tensors and unit-amplitude cold projection using a shifted tensor product trapezoid rule, offset 0.375 cell on all axes, 192 nodes per axis. Repeat the primary width with 240 nodes per axis as an untimed quadrature check. Contract factors analytically after sampling the functions and their trigonometric derivatives. The Poisson field has zero mean. This integration is factorized but uses a large tensor rule, with no claim about minimizing the offline node count.

$$\dot c=K Lc+\frac{Jc+H(c,c)}{K}.$$

Here $L$ comes from differentiating spatial tests, $J$ from testing the acceleration of $F$, and $H$ from acceleration of $g$. Use the V1 Crank–Nicolson fixed point solve with 48 steps, relative residual at most $10^{-10}$ and at most 60 corrections per step. Reject nonfinite results or unconverged solves. Compare the refined trajectory against deployment relative to the norm of the reference perturbation.

### Frozen comparison

The nonlinear menu uses the same Strang flows and mean-free Poisson as registration A. Include real-input FFTs as an optimized competitor as well as complex FFTs and a centered second-order symbol control. For the latter, replace transport wave numbers by centered difference symbols. Include the entire linearized menu from registration A. Keep all finite competitors. All nonlinear entries use interpolation to the reference after full evolution if needed.

| Method | Grids | Steps per grid |
|---|---|---|
| Complex FFT | All eight development grids | 48 |
| Complex FFT | (80,112), (96,120), (96,128), (112,128) | 8, 16 |
| Complex FFT | (112,128) | 32, 48 |
| Real FFT | (64,128), (72,128), (80,120), (80,128), (96,120), (96,128), (112,128) | 8 |
| Real FFT | (80,128), (96,128), (112,128) | 16, 32 |
| Real FFT | (112,128) | 48 |
| Centered | (96,120), (112,128) | 16 |
| Linearized Strang and fourth order | (112,128) | 8, 16, 32, 48 |

Use a single allocation for matching. Return all eight evolved frames in every request. Both error windows share the measured dense request cost. Exclude compilation, offline assembly, transfers and scoring. Include initial state, phases, evolution and frame extraction, and interpolation or decoding. Native full-order output has zero additional decode cost. Synchronize each boundary. Randomize configuration order per case, compile and warm up once per block, burn the GPU for at least 0.2 seconds before each of three timed repetitions. Save repetition arrays and require identical coefficients and scores across repetitions. Count and retain timings above three times the within-case median.

Take medians over repetitions and then cases. Compare fastest classical time divided by bank time among solvers meeting the bank's median peak error, maximum peak error, and both, independently for each width and window. Break ties by alphabetical label. Report inclusive and nonlinear-only menus. Reselect in every paired resample, use 95% percentile intervals conditional on finding a match and report misses. Flag accuracy margins no larger than the largest observed sum of refinement diagnostics. No speed claim without a point match and lower endpoint above one. Primary is inclusive joint dense width 16. Flag physics and target failures separately. The identical reference discretization is a menu endpoint, so explicitly identify matches relying on that endpoint and avoid continuum accuracy claims.

On another single allocation time the real FFT at 16 steps and the primary bank at 48 steps for the first three sealed cases. Return frames 4 and 8, computing all coefficient frames. Evaluate the reference Fourier series on each requested grid. Use $(96,120),(100,120),(108,128),(120,128),(128,144)$. Fit ordinary least squares $\log(t)=b+\alpha\log(N_x^2N_v^2)$ for the total and each nonzero stage on **common accurate grids only**. Require every case and both arms to pass 1% there, at least three sizes, and hold that set fixed in resampling. Report all failures, omit any linearized exponent since the linearization fails the development target. No cross-job timing comparisons.

### Checks and interpretation

Compare signed effective decay or growth of density mode $(12,1)$ by a least-squares slope of log absolute amplitude at the eight evolved times against each nonlinear reference. These are short-window rates, with no asymptotic interpretation. Track maximum relative drift from the sampled initial state in mean mass, total energy and distribution norm. Flag a non-decaying rate, absolute rate discrepancy over 0.02 or any drift above $10^{-4}$. Use independent moments and Fourier power to check diagnostics. Checkpoint replay must reproduce objectives, codes, orthogonality and normalized training readout. For timed and fine-quadrature coefficients, separately reconstruct the network at native nodes and interpolate, recompute output samples and score from orthogonal reference projections and complement norms. Also sum squared errors by independent spatial blocks for all measured methods. Challenge every trajectory with cyclic case and time substitutions. For full-order trajectories use signed density moments alongside score to avoid vacuous controls for zero-error reference copies. Enforce registration A tolerance, hash and accounting checks before accepting results. Report even negative findings and disclose any amendment.

## Amendment V2-A1 · Device storage after first match attempt

The first matching allocation, 8475180 on A100 80 GB, logged repeated out-of-memory requests for a full trajectory during early execution. Some timings printed, so the partial version is preserved and excluded in entirety under the log gate. Stop only this invalid allocation by checked numeric ID. For the replacement move the reference to host memory after preparing the verification projections and copy it back only during scoring, outside timing. Request the CUDA asynchronous allocator and 92% memory fraction instead of 80%. Repeat all cases and configurations on one GPU from the beginning with exactly the same checkpoint, equations, order, menu, timing boundaries, matching and diagnostics. The independent scaling job is unchanged.

## Verification amendment V2-A2 · Independent resampling implementation

The first offline replay of 8475181 failed its spatial Gram check at the first smaller grid. Direct downsampling with SciPy resample truncates the spectrum. The registered decode evaluates the entire trigonometric interpolant. Use SciPy upsampling to the least common refinement followed by striding in the independent checker. Retain the original checker in the history of V2-A1. This changes neither the measured code nor the tolerance, cases, costs, errors or fit rules. Both audit outcomes are described in the report.

## V2-A3 · POST-DATA fairness amendment, frozen before its validation and timing

The coordinator identified an asymmetry after independently reproducing the registered analysis. The original full distribution solvers must interpolate their sampled background while the bank adds its analytic value at the requested nodes. Keep the registered result first and unchanged. The following extension is conditional on the known V2 cases and results. It is not a new confirmatory set. Use at most three additional GPU-hours including failures.

### Perturbation evolution

Add a nonlinear real FFT solver for $g=f-F$. Start with the exact initial perturbation. Spatial drift leaves $F$ invariant, and the mean-free Poisson solve needs only the velocity integral of $g$. In the velocity kick, at frozen field and step $h$, use

$$g^+(z,w)=\mathcal{T}_{hE(z)}g^-(z,w)+F(w+hE(z))-F(w).$$

Here the translation samples $g^-$ at $w+hE$ by periodic Fourier shifts, and the two background terms are analytic. Keep the same Nyquist convention, Strang ordering and combined half drifts. Share the last spatial forward transform between the next state and the current frame. Use its half-step phase for the latter. Enlarge real spectra by zero padding, splitting the even-grid Nyquist coefficient on each enlarged axis. Include inverse transforms, spatial and velocity interpolation and final analytic background addition at $(112,128)$ in the timed query. No dense interpolation matrices in the new online path. Old configurations keep their original implementation. Background and frequency tables may be resident as for the bank.

### Pre-timing checks

Require a tiny local GPU check of all Nyquist cases against independent cardinal interpolation. On a separate A100 job test both original pilot cases. Compare all eight evolved frames on $(128,144)$ against the full-distribution nonlinear solution at the same eight steps. Require maximum relative perturbation discrepancy below $0.02\%$, decaying first-mode slopes within 0.02 of full-distribution slopes, and peak mass, total energy and distribution norm drifts below $10^{-4}$ for both. Also check $(80,112)$ to $(112,128)$ FFT prolongation of the perturbation against dense cardinal evaluation for all frames, with relative discrepancy below $10^{-8}$. Independently replay diagnostics and block sums. Challenge case and time assignments with the density signal where the interpolation discrepancy itself is roundoff. Require this gate before submitting timings.

### Expanded menu and inference

Retain every V2 configuration and the unchanged bank weights. Add the perturbation counterpart of **every** real FFT configuration from registration B, including all step counts. Supplement them with eight-step velocity sweeps at spatial side 80 with velocity sides 80, 88, 96, 100, 104, 108, 112, 116, 124, spatial sides 72, 76, 78, 84, 96 with velocity sides 112 and 120, and spatial sides 76, 78 and 84 at velocity side 128. Deduplicate. This includes smaller velocity grids where interpolation of $F$ might previously have masked an otherwise acceptable method. Use the same six test cases. Retime everything on one A100, original shuffle seed over the expanded menu, same three warmed repetitions and A1 host reference. No times imported from other allocations. Enforce the original physics flags, re-decoding, independent block scores, negative controls, median, worst and joint selection for dense frames and the output subset, and paired bootstrap with 2000 draws at seed 20261211. Output scores reuse the timed dense request. Compare the expanded menu with its original subset also within this new allocation to distinguish menu effects from timing variation. Report the fastest eligible perturbation solver even if it does not win. No revision to the registered exponents.
