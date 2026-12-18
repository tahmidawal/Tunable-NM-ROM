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
