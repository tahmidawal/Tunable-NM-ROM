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
