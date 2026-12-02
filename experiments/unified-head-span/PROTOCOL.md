# One unified reduced model for head and span — registered protocol

Registered 2026-12-01 **before any unified-model run**. The machine-readable copy of every
threshold is `configs/criteria.json`; if the two ever disagree, the JSON governs. Changes after
this commit are dated amendments (`AMENDMENT-*.md`) and never alter the success bar.

## Question

The JCP paper solves Navier–Stokes 3D (NS) with the nonlinear head ($k=8$) and Burgers 2D with
the linear span of an ordered bank prefix. Can one model with one tuned knob replace both?

## The model

Bank coefficients are written as
$$a = h(z) + E\,\beta ,$$
with $h$ the frozen trained head, $E$ a fixed embedding of a correction $\delta=E\beta$ into the
bank coefficients, and (NS only) the three frame shifts of the existing solver. All unknowns
$(z,\beta[,s])$ are solved together by the existing Levenberg–Marquardt (LM) reduced solve of the
tested residual $\tfrac12\|W R(a)\|_2^2$, plus a penalty block where stated. Variants, tried in
this order:

- **A, penalty.** $E=I$ (full bank), objective $\tfrac12\|WR(a)\|^2+\tfrac12\mu^2\hat\sigma^2\|L\delta\|^2$.
  $L$ gives the physical $L^2$ norm of the correction field ($\|G\delta\|_{\mathsf M}=\|L\delta\|$).
  $\hat\sigma$ is the largest singular value of the tested Jacobian on a physically orthonormal
  basis of the full span, evaluated once per query at the initial state (computable online).
  So $\mu$ is dimensionless: correction directions with visibility $\sigma_i\ll\mu\hat\sigma$ are
  suppressed, those with $\sigma_i\gg\mu\hat\sigma$ are free. $\mu\to\infty$ is the head,
  $\mu=0$ the span. **A-w (weighted norm):** the same with $L$ replaced by
  $\operatorname{diag}(s_1/s_j)\,\operatorname{diag}(\|G_{:,j}\|_{\mathsf M})$, $s_j$ the singular
  values of the frozen bank ordering (training-coefficient spread along ordered direction $j$):
  a Gaussian prior on $\delta$ whose variance follows the training data.
- **B, restricted.** $E=\Phi_\tau$: the physically orthonormal right singular vectors of the
  tested full-span Jacobian with $\sigma_i\ge\tau\sigma_1$, recomputed at the predictor state of
  every time step and held fixed during that step's LM solve. No penalty. $\tau>1$ is the head,
  $\tau=0$ the span.
- **C, prefix correction (justified here, before running).** $E$ = the first $R'$ ordered bank
  columns, no penalty. Justification from the analysis section: Corollary "fewer directions"
  says a subspace of the span cannot have lower visibility, and Proposition "nested prefixes"
  says the ordered prefix is the best $R'$-dimensional subspace for the training data, so the
  prefix keeps the most energetic correction directions while dropping the trailing ones that
  are, on the evidence of the NS probes, the least visible. Its knob $R'$ is *the same width
  knob the paper already uses on Burgers*, needs no SVD at query time, and has both limits:
  $R'=0$ is the head, $R'=R$ the span.

Knob grids (fixed now): $\mu\in\{0,10^{-4},10^{-3},3\cdot10^{-3},10^{-2},3\cdot10^{-2},10^{-1},3\cdot10^{-1},1,10^{8}\}$
for A and A-w; $\tau\in\{0,10^{-4},10^{-3},3\cdot10^{-3},10^{-2},3\cdot10^{-2},10^{-1},3\cdot10^{-1}\}$ for B;
$R'\in\{0,4,8,16,32,48,64\}$ (NS, $R=64$) and $\{0,16,32,64,128,256,512\}$ (Burgers, $R=512$) for C.

**Initial state.** *Consistent* (the deployable model, primary): $z_0$ = the qualified head fit of
the initial field (NS: the repaired initializer of 2026-11-23; Burgers: multistart LM in the mass
metric), then the correction minimising the same knob-controlled objective with the identity as
operator: A $\delta_0=(a_t-h(z_0))/(1+\mu^2)$ (A-w: per weighted direction), B/C the mass projection of
$a_t-h(z_0)$ onto the allowed correction directions; $a_t$ is the target coefficient vector
(the span's own projection). *Common* (control): $\delta_0=0$, the initial field of both models
is $h(z_0)$, as in the paper's NS matched comparison.

## Problems, cases, controls held fixed

| | NS 3D | Burgers 2D |
|---|---|---|
| bank / head | frozen R=64 coordinate bank, head k=8 (`assets` of `jcp-ns-initializer`) | frozen dn256b bank R=512 with its own frozen head k=16 (`frozen.pkl`), ordering `rotation_R512.npz` |
| tests, step | M=584 rows, $\Delta t=0.01$, T=0.2, free frame | M=8192 sine modes, $\Delta t=0.005$, T=0.25, exact all-node upwind advection |
| solver | existing host LM, gtol $10^{-9}$ primary, $10^{-7}$ tight/tighter pair | existing jitted LM, gtol tight $10^{-7}$ primary, tighter $10^{-8}$ pair |
| reference | CNAB2 $64^3$, $\Delta t=1.25\cdot10^{-4}$, checked at half step | same-grid same-step Newton/BiCGSTAB, two tolerance levels |
| error of a case | max over evolved times $0<t\le T$ of $\|\tilde u-u_{\rm ref}\|/\|u_0\|$ (paper eq. ns-error) | max over all saved times incl. $t=0$ (paper §Burgers) |
| development | 32 exposed cases: seed 202609202 (16) + seed 2026111901 (16) | 6 exposed dev6 cases |
| held-out (once, at the end) | 32 cases seed 2026112301 (paper's held-out; never seen by this lane's tuning) | 8 cases seed 2026111902 (paper's held-out) |

Sealed cohorts are never touched: NS seeds 202609203, 202609211, 202609221 and every Burgers
validation/test seed other than those listed above.

## Controls that must pass on real data before any verdict

At one setting, on development cases, in the same job as the unified arms:

1. **Reproduction.** My head and span arms reproduce the published numbers: NS seed 202609202 dev
   median span/head ratio 7.059 (p03b) and held-out 6.362 (f01, checked when held-out runs) within
   2% of the median and 2% per case; Burgers span R512/M8192 dev worst error 0.391845% within 2%.
   (Cross-job tolerance, because the NS dev reference here uses the finer f01 reference step and
   the repaired initializer.)
2. **Limits, in-job.** A at $\mu=10^8$ reproduces the head arm and A at $\mu=0$ (common start)
   reproduces the span arm: field difference over the trajectory at most $10^{-6}\|u_0\|$ or 1% of
   the case error, whichever is larger. Same for B at $\tau>1$/$\tau=0$ and C at $R'=0$/$R'=R$.
3. Numerical gates of the parent lanes: every step stationary, tight/tighter field gap, reference
   refinement, finite-difference Jacobian action ($10^{-6}$ NS, $10^{-5}$ Burgers).

If a control fails: stop, diagnose, record, and do not interpret the knob sweep.

## Success bar (the user's, operationalised; will not move after results)

On the **held-out** cohorts, with the knob chosen by a rule committed after development and
before held-out:

- Better variant $B^\*$ per problem := head or span (each at its native initial state, identical
  bank/tests/tolerance/solver) with the lower median held-out case error.
- **S1** median over cases of $e_U/e_{B^\*}\le1.10$;
- **S2** worst-case error $\max e_U\le1.10\,\max e_{B^\*}$;
- **S3** median over cases of $t_U/t_{B^\*}\le1.5$, $t$ = warm wall time of the complete rollout
  (the second of two identical runs, same job, same GPU);
- **S4** all numerical gates pass for $U$ and $B^\*$ on every held-out case.

Success requires S1–S4 on **both** problems with one variant family (A, A-w, B or C); the knob
value may differ per problem. Anything else is reported as not meeting the bar.

**Gate to run held-out at all** (user rule: only if experiment 2 or 3 is positive). Positive
means, on development cases: (exp. 2) some setting meets S1–S4 against the better NS variant, or
(exp. 3) some setting meets S1–S4 against the better Burgers variant, or some C setting with
$R'<512$ reaches the R'=512 span's worst-case dev error within 10%. If neither is positive the
held-out cohorts stay unopened by this lane.

## Budget, operations, reporting

300 GPU-hours ceiling; allocated GPU-seconds from `sacct` are tracked in `runs/LEDGER.json`, and
no job is submitted that could cross the ceiling. Tufts `gpu` partition only, `jax_backend=gpu`
preflight, x64 and highest matmul precision, one directory per job under
`/cluster/tufts/paralab/tawal01/unified-head-span-20261201/`. The report is generated from the
run JSONs by `analysis/make_report.py`; losing variants and failed controls are reported. Timing
is a same-implementation relative measure only (both NS solvers are the host-loop diagnostic LM,
both Burgers solvers the jitted dense LM); total LM iterations are reported beside it.

## Glossary

Bank: frozen learned spatial functions. Head: small network mapping $k$ latent numbers to bank
coefficients. Span: all linear combinations of (a prefix of) the bank. Tests: the $M$ fixed
weighting vectors the residual is measured against. Visibility: smallest singular value of the
tested Jacobian on a physically orthonormal basis. Knob: the single parameter ($\mu$, $\tau$ or
$R'$) that moves the model from head to span. Development cases: exposed cases used for tuning.
Held-out cases: not used for any choice in this lane; run once. Common/consistent start: whether
the correction starts at zero or at its knob-controlled fit of the initial field.
