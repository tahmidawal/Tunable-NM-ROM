# The bank, the head and the span: how the JCP paper's reduced model works

A teaching walk-through of the reduced-order model in the JCP paper (lane `exp/2026-11-30-jcp-paper`, sources in
`worktrees/2026-11-30-jcp-paper/paper_jcp/`), written 2026-12-04 to 12-06 from the paper, the unified-model reports and
the solver code. Numbers are quoted from the files named next to them; where code and paper differ, it says so.
Section 11 includes the results of 2026-12-05/06 on the harder Navier–Stokes family.

**Sources.** Paper: `main.tex`, `sections/imp-method.tex`, `02-method-additions.tex`, `03-analysis.tex`,
`04-navier-stokes.tex`, `05-burgers.tex`, `appendices.tex`, generated values in `numbers.tex`. Reports on main:
`reports/2026-12-01-unified-head-span-model.md`, `2026-12-02-unified-span-energy-rule.md`,
`2026-12-03-unified-model-confirmation.md`, `2026-12-04-harder-ns-wide-tests.md`, `2026-12-05-harder-ns-dense-bank.md`.
Code: `worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/ns/{compress,fast_lm,span_r2c}.py`,
`worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/{ns/unified_ns.py,burgers/unified_burgers.py}`
and the vendored `ns/vendor/shift_rom.py`, `head_rom.py`, `bankio.py`, `burgers/core.py`.

**Two Navier–Stokes models.** The paper's *benchmark* model (POD bank, 292 tests, $\Delta t=0.02$, three fixed
solver sweeps; `imp-appendix.tex`) differs from the *controlled-study* model (coordinate-network bank, 584 tests,
$\Delta t=0.01$, solved to stationarity; `appendices.tex`). This document follows the controlled-study model unless
it says otherwise; the code listed above runs that one.

---

## 1. The problem

A **full-order model (FOM)** carries one unknown per mesh value, $u\in\mathbb R^N$, and advances in time by solving
$N$ equations $R(u_{n+1})=0$ per step. A **case** is one initial condition and viscosity; a **family** is the
distribution cases are drawn from.

**Burgers 2D** (`appendices.tex`, `imp-appendix.tex`). On $(0,1)^2$ with $u=0$ on the boundary,
$u_t+u(u_x+u_y)=\nu\Delta u$, Gaussian bump initial data, $\nu\in[0.01,0.1]$. Grid of $256$ cells per side, so
$N=255^2=65{,}025$ interior unknowns; five-point Laplacian $K$; first-order **upwind** advection (differences taken
on the side the flow comes from, so $A(u)$ is only piecewise quadratic); backward Euler, $\Delta t=0.005$, $T=0.25$:
$$R(u_{n+1})=u_{n+1}-u_n+\Delta t\,\big(A(u_{n+1})+\nu K u_{n+1}\big).$$
The reduced model is graded against this same discrete model.

**Navier–Stokes 3D.** Periodic unit cube, $u_t+(u\cdot\nabla)u=-\nabla p+\nu\Delta u$, $\nabla\cdot u=0$, two
interacting vortices, $\nu\in[0.002,0.01]$. Mesh $64^3$, three components: $N=786{,}432$. The reduced model uses the
implicit midpoint rule, $\bar u=\tfrac12(u_n+u_{n+1})$, $\Delta t=0.01$, $T=0.2$:
$$R(u_{n+1})=u_{n+1}-u_n+\Delta t\big((\bar u\cdot\nabla)\bar u+\nabla\bar p-\nu\Delta\bar u\big).$$
The reference is a pseudo-spectral solution with a time step at least forty times smaller, so the NS error also
contains the reduced model's own time-discretisation error; the Burgers error does not.

**A reduced-order model (ROM)** restricts candidates to $\tilde u=G\,a$, with a fixed **bank** $G\in\mathbb R^{N\times R}$
($R=512$ for Burgers, $R=64$ for NS) and weights $a\in\mathbb R^R$. Substituting into $R(\cdot)$ leaves $N$ equations
in few unknowns, which in general cannot all vanish. Two moves define "best":

1. **Test the residual.** Fix $M$ test vectors (rows of $P\in\mathbb R^{M\times N}$): smooth sine modes (Burgers) or
   divergence-free Fourier modes (NS). Row $m$ of $P\,R$ is a weighted average of the residual.
2. **Least squares.** $a_{n+1}=\arg\min_a\tfrac12\|S\,P\,R(Ga)\|_2^2$ with a fixed diagonal row scaling $S$.
   This is least-squares Petrov–Galerkin (LSPG) on $M$ fixed moments.

**Why the pressure disappears.** For a divergence-free test $w$ on the periodic cube,
$\int w\cdot\nabla p=-\int(\nabla\cdot w)\,p=0$. The code stores advection in rotational form,
$g_j\times(\nabla\times g_k)$; it differs from $(u\cdot\nabla)u$ by $\nabla\tfrac12|u|^2$, which the tests also
annihilate — a difference of form, not of result.

## 2. The bank

**Coordinate network.** A small MLP $g_\phi$ reads a point $x$ and returns $R$ values; column $r$ of $G$ is output $r$
evaluated at every node (`imp-method.tex`, eq. `coordnet`). Input features are sines and cosines of $2\pi\kappa\cdot x$.

| | Burgers 2D | NS 3D (controlled study) |
|---|---|---|
| Features | 128 random frequencies, 256 features | 364 integer wavevectors with $\|\kappa\|_\infty\le4$, 728 features, fixed |
| Hidden layers | 2 × 1024, SiLU | 4 × 512, SiLU |
| Outputs | 512 values | a vector potential of $3\times64$ components |
| Boundary / constraint | multiplied by $\mu(x)=16x(1-x)y(1-y)$ | each bank function is the curl of its potential |

Source: `appendices.tex` §Bank (both problems).

**Boundary conditions built in.** $\mu$ vanishes on the boundary, so every column vanishes there, for every set of
weights; the boundary equations never enter the solve.

**Divergence-free built in (NS).** Each function is $\nabla\times\psi_r$, and $\nabla\cdot(\nabla\times\psi)=0$, so
every combination is divergence-free and periodic. On a mesh the sampled bank is projected onto divergence-free fields
and made orthonormal (`bankio.py: mesh_bank`, Löwdin orthonormalisation).

**Ordering** (`imp-appendix.tex` §Ordering). Training does not rank columns, so afterwards: thin QR $G=Q_GR_G$; each
training field's coordinates $R_Ga_i$, divided by $\|u_i\|$, form the rows of $\mathcal A$; SVD
$\mathcal A=USV^{\mathsf T}$; set $T=R_G^{-1}V$ and $\widehat G=GT=Q_GV$. The columns of $\widehat G$ are orthonormal
and sorted, and by Eckart–Young the first $R'$ are the best $R'$-dimensional subspace of the bank for the scaled
training fields. At full width nothing changes. This **ordered bank** is what makes the width $R'$ a knob.

## 3. Two forms on the same bank

$$\tilde u=\widehat G_{R'}\,c,\ c\in\mathbb R^{R'}\ \ \text{(span, the default since 2026-12-04)},\qquad
\tilde u=G\,h(z),\ z\in\mathbb R^{k}\ \ \text{(head)}.$$

The **head** is $h(z)=W_{\rm dir}z+W_3\,\sigma(W_2\,\sigma(W_1z+b_1)+b_2)+b_3$, hidden width 256, SiLU $\sigma$
(`head_rom.py: head_apply`).

| | Burgers 2D | NS 3D |
|---|---|---|
| Span unknowns per step | 512 | 64 + 3 frame = 67 |
| Head unknowns per step | 16 | 8 + 3 frame = 11 |

**Why head solutions lie in the span** (`03-analysis.tex`, Proposition "Head inside span"). Every $G\,h(z)$ is a
linear combination of the columns of $G$, so the head manifold $\mathcal M_k\subseteq\operatorname{range}(G)$, and
$\operatorname{dist}(u,\operatorname{range}G)\le\operatorname{dist}(u,\mathcal M_k)$ for every $u$. The head can
never represent a field better than the full span; it can still produce a smaller *trajectory* error (section 7).

## 4. Training

```mermaid
flowchart LR
  data["training states u_i<br/>(full-order runs)"]:::input --> bank["1. coordinate network g_φ<br/>loss: relative projection error<br/>+ orthonormality penalty<br/>(NS: + energy above wavenumber 10)"]:::trained
  bank --> coef["exact bank weights a_i* = G⁺u_i"]:::computed
  coef --> head["2. head h and one code z_i per state<br/>(auto-decoder): h(z_i) ≈ a_i*"]:::trained
  bank --> order["3. ordering: QR + SVD → Ĝ = G T"]:::computed
  bank --> ops["4. per mesh: tests, reduced operators,<br/>advection tensor, compression"]:::computed
  classDef trained fill:#fdeee6,stroke:#f47230,color:#000
  classDef computed fill:#f4f4f4,stroke:#888,color:#000
  classDef input fill:#fff6d6,stroke:#c9a100,color:#000
```

- **NS bank**: 512 training cases × 6 times, translated to their energy centroid, resampled to $48^3$, compressed to
  512 leading components; loss = relative squared projection error + energy above wavenumber 10 (weight 1) +
  departure from orthonormality (weight 0.01); Adam then L-BFGS (`appendices.tex`).
- **Burgers bank**: auto-decoder on 576 trajectories, 300 000 steps, weight decay $10^{-5}$, orthonormality penalty
  $10^{-4}$ (`appendices.tex`).
- **Head**: trained after the bank is frozen, on the exact least-squares weights, with one free code per training state
  (no encoder). NS: every eighth case held out for validation, 21 snapshots per case, $10^5$ Adam steps.
- **Frozen afterwards**: bank, head, ordering, stored training codes. Nothing is trained at query time.

The harder NS family uses a **POD bank** instead of a coordinate network (`imp-appendix.tex` §Navier–Stokes); only its
head is trained. Its POD used 6 frames per training trajectory while its heads saw 21 (section 11).

## 5. Inference for one new case

```mermaid
flowchart TB
  u0["initial field u₀"]:::input --> ctr["centre on energy centroid s₀ (NS)"]:::step
  ctr --> proj["project: a₀ = Gᵀ u₀ (orthonormal bank)"]:::step
  proj -->|span| c0["c₀ = a₀"]:::solved
  proj -->|head| fit["initial fit: z₀ = argmin ½‖h(z) − a₀‖²<br/>from 4 nearest stored codes"]:::solved
  c0 --> step["each step: unknowns w = (c or z, δ)<br/>minimise ½‖r(w)‖², r = S P R(ũ)"]:::solved
  fit --> step
  step --> lm["Levenberg–Marquardt<br/>(column-scaled, damping ÷3 / ×10)"]:::solved
  lm -->|next step, warm start w+(w−w_old)| step
  lm --> out["output: ũ = shift(G a, s)"]:::step
  bankf["bank G, head h, operators (frozen)"]:::frozen --> step
  classDef frozen fill:#e8f0fb,stroke:#257de0,color:#000
  classDef solved fill:#e6f7f2,stroke:#00b894,color:#000
  classDef step fill:#f4f4f4,stroke:#888,color:#000
  classDef input fill:#fff6d6,stroke:#c9a100,color:#000
```

**Reduced residual (NS, `appendices.tex` §Reduced step, `shift_rom.py: make_frozen_step`).** With $L=PG$
($M\times R$), advection tensor $\mathcal T_{mjk}=P_m[g_j\times(\nabla\times g_k)]$ ($M\times R\times R$),
$D_d=P\,\partial_dG$, $\lambda_m$ the eigenvalue of $-\Delta$ for test $m$ and $\bar a=\tfrac12(a+a^n)$:
$$r_m=\frac{[L(a-a^n)]_m-\Delta t\,\mathcal T_m[\bar a,\bar a]+\Delta t\,\nu\lambda_m[L\bar a]_m-\sum_{d=1}^3\delta_d[D_d\bar a]_m}{1+\tfrac12\Delta t\,\nu\lambda_m}.$$
*Derivation.* Test $R(G\bar a)$ against $P$: the time derivative gives $L(a-a^n)$; diffusion $-\nu\Delta$ becomes
$\nu\lambda_m L$ because the Fourier tests are eigenfunctions of $-\Delta$; advection is the bilinear form
$\mathcal T[\bar a,\bar a]$ (sign from the rotational form); pressure drops out; the frame term is section 6. Every
operator is computed once offline.

**Jacobians.** Span (unknowns $c,\delta$): $J=[\,\partial r/\partial a\mid\partial r/\partial\delta\,]$ with
$\partial r/\partial a=S\big(L-\tfrac12\Delta t\,\operatorname{sym}(\mathcal T)\bar a+\tfrac12\Delta t\,\nu\Lambda L-\tfrac12\sum_d\delta_dD_d\big)$
and $\partial r/\partial\delta_d=-S\,D_d\bar a$, where $\operatorname{sym}(\mathcal T)=\mathcal T+\mathcal T^{\mathsf T}$ over
the last two indices. Head (unknowns $z,\delta$): chain rule through $a=h(z)$,
$$J_{\rm head}=\big[\,(\partial r/\partial a)\,J_h(z)\ \big|\ \partial r/\partial\delta\,\big],\qquad J_h=W_{\rm dir}+J_\varphi(z).$$
The left factor is the same matrix; the head keeps only $k$ combinations of its columns.

**Levenberg–Marquardt** (`fast_lm.py`): step $(\hat J^{\mathsf T}\hat J+\lambda I)^{-1}\hat J^{\mathsf T}r$ on
column-normalised $\hat J$; accept if the residual decreases (plus a round-off acceptance rule); stop when
$\max_j|J_j^{\mathsf T}r|/(\|J_j\|\|r\|)\le10^{-9}$ (NS), eq. `stationarity`.

**Worked example (NS, $R=64$, $k=8$).**

| | head, 584 tests | span, 584 tests | span, rule (35 432 tests) |
|---|---|---|---|
| unknowns | 11 | 67 | 67 |
| residual rows | 584 | 584 | 279 after offline compression |
| Jacobian | $584\times11$ | $584\times67$ | $279\times67$ |
| span/head error, median (held-out) | 1 | 6.36 | 1.05 and 1.03 |

Sources: `numbers.tex` (`numUniTestsPaperNs`, `numUniTestsRuleNs`, `numUniRowsNs`, `numFreshSpanHeadRatio`,
`numUniNsHoMedian`, `numUniNsHoBMedian`).

## 6. The moving frame (NS only)

The vortices travel, so the bank is evaluated in a frame centred on the flow:
$\tilde u(x,t)=\sum_ja_j(t)\,g_j(x-s(t))$. Translation commutes with advection, diffusion and the divergence-free
projection on the periodic cube, so in the moving frame the equation gains one term, $\dot s\cdot\nabla v$; over a step
with shift increment $\delta=s^{n+1}-s^n$ its tested form is $-\sum_d\delta_d\,D_d\bar a$ (the last term above).
**Three extra unknowns** $\delta\in\mathbb R^3$ per step, three extra Jacobian columns. It exists only on the periodic
problem because only there do translations map the domain and the boundary conditions to themselves; on the
Burgers square, a shifted bank would violate the Dirichlet factor. Without the frame the span has 231 times the head's
error (`numUniNoFrameRatio`).

## 7. Tests and visibility

A **test function** is one row of $P$. With $W=SP$, the tested Jacobian on an $\mathsf M$-orthonormal basis $\Phi$ of a
linear trial space is $B=W\mathcal J\Phi$, and its smallest singular value $\sigma_{\min}(B)$ — the **visibility** — is
the smallest tested residual a unit-size trial perturbation can produce.

**One-step identity** (`03-analysis.tex`, Proposition "One-step error"). Linearise $R(v)=\mathcal J(v-u^\star)$, write
$p=\Phi\Phi^{\mathsf T}\mathsf Mu^\star$ (best approximation) and $d=u^\star-p$ (projection error). For $v=\Phi a$,
$p=\Phi a_p$: $WR(v)=B(a-a_p)-W\mathcal Jd$, so the minimiser has $a-a_p=B^+W\mathcal Jd$, i.e.
$\tilde u-p=\Phi B^+W\mathcal Jd$. Because $\tilde u-p\in\mathcal V$ and $d\perp_{\mathsf M}\mathcal V$,
$$\|\tilde u-u^\star\|_{\mathsf M}^2=\|d\|_{\mathsf M}^2+\|B^+W\mathcal Jd\|_2^2\le\|d\|_{\mathsf M}^2\Big(1+\frac{\Gamma^2}{\sigma_{\min}(B)^2}\Big).$$
Error = projection error + **in-space drift**; small visibility permits a large drift.

**Why too few tests hurt the span more.** At a shared state the head's possible moves span the range of $J_h$ (plus
the frame), a subspace of the span's tangent space. Restricting to a subspace cannot lower visibility
(Corollary "Fewer directions"), and it removes the least visible directions if they lie outside it. Measured: median
$\sigma_{\min}$ 4.3 for the span against 303 for the head (`numProbeSigmaSpan`, `numProbeSigmaHead`); the span's least
visible direction lies 99.97% outside the head's tangent space (`numProbeOutsideLeast`). Appending tests can only raise
visibility (Corollary "More tests").

## 8. The test rule and the compression

**Seen fraction.** With tests orthonormal in $u^{\mathsf T}\mathsf Mv$,
$$e_j(M)=\frac{\sum_{m\le M}(w_m^{\mathsf T}\mathsf Mg_j)^2}{\|g_j\|_{\mathsf M}^2}\in[0,1],\qquad
\sigma_{\min}(W\Phi)^2\le\|W\phi_j\|^2=e_j(M),$$
so a bank function mostly outside the tests is weakly observed through the time-derivative part. The paper's 584 NS
tests see 40% of the median bank function and 6% of the least seen (`numUniEnergyMedianPaperPct`,
`numUniEnergyWorstPaperPct`).

**Rule** (`02-method-additions.tex`, eq. `rule`): $M_\eta(R')=\min\{M\in\mathcal A:\ e_j(M)\ge\eta\ \forall j\le R'\}$,
$\eta=0.98$, $\mathcal A$ = multiples of four (NS, Burgers 2D; four rows per Fourier wavevector) or complete shells
(Burgers 3D). Result: NS 35 432 tests, Burgers 2D 28 308, Burgers 3D 4 352 (`numUniTestsRule*`). Visibility on 8 NS
development cases rises from 0.009 to 0.95 (`numUniVisPaper`, `numUniVisRule`). It is a heuristic: it guarantees each
bank function is seen, not every combination.

**Compression row-count bound.** Every residual and Jacobian column is a combination of fixed vectors: the $R'$
columns of $PG$, the $R'$ columns of $\Lambda PG$, the $R'(R'+1)/2$ symmetrised tensor columns
$\operatorname{sym}(\mathcal T)_{:,i,j}$ ($i\le j$), and the $3R'$ columns of $D_d$. Their span has dimension at most
$$2R'+\tfrac12R'(R'+1)+3R' = 128+2080+192 = 2400\quad(R'=64),$$
whatever $M$ is. With $Q$ an orthonormal basis of that span, $\|Q^{\mathsf T}r\|=\|r\|$ and
$(Q^{\mathsf T}J)^{\mathsf T}Q^{\mathsf T}r=J^{\mathsf T}r$, so the LM iterates are unchanged (`compress.py`; verified to
3e-15). Weighting the vectors by the training spread and cutting singular values below $10^{-6}$ keeps 279 rows (an
approximation without a bound). **Code vs paper:** the compressed variant drops the viscosity-dependent row scaling so
that $Q$ does not depend on the query; viscosity then multiplies the $\Lambda PG$ block.

## 9. Evaluating the advection term

(`02-method-additions.tex` §Three evaluations.)
- **(T) stored tensor**: $PA(Ga)=\mathcal T[a,a]$, exact for a quadratic discrete operator, $O(MR^2)$ per evaluation and
  in storage. Used for NS.
- **(D) all nodes**: form the field, apply the full-order stencil everywhere, test by a fast transform. Exact for any
  stencil, including Burgers' sign-switching upwind, but $O(NR)$ — a control, not a fast method. Used in the Burgers
  studies.
- **(Q) quadrature**: $\sum_iw_i\,\psi(x_i)A(\tilde u)(x_i)$ at $m\ll N$ points; because the bank is continuous the
  points can be off the mesh (Gauss–Legendre, rank-1 lattices) with analytic derivatives. An approximation, and off-mesh
  evaluation also changes the operator (section 6 of the paper).

## 10. What is nonlinear, and how the span differs from POD

- **Span**: linear in its weights ($\tilde u=\widehat G_{R'}c$) on Burgers, Poisson, heat and the cylinder. On NS the bank
  is evaluated at $x-s$ with the shift $s$ an unknown, so the trial set is a nonlinear manifold (the union of shifted spans,
  $R'+3$ coordinates). The solve is nonlinear wherever the PDE is (advection). For linear PDEs (Poisson, heat) a span query is one linear solve.
- **Head**: also nonlinear in the unknowns through $h(z)$; non-convex initial fit.
- **Span vs POD**: both are linear spaces solved by LSPG. The differences: the bank is a continuous function of space
  (sampled on any mesh, differentiable analytically, usable off-mesh), trained by a projection loss rather than a
  snapshot SVD, and ordered by a PCA *inside* the bank. On the harder NS family the bank *is* a POD basis, so there the
  span is a POD-LSPG model with the bank-energy test rule and a moving frame.

## 11. Results in one table, and the caveats

| Problem | Span (rule tests) vs better earlier model | Head still needed? | Source |
|---|---|---|---|
| NS original family, held-out | median 1.05 / 1.03 × head, largest 1.08 / 1.09, time 1.34 / 1.31 | no (head slightly better) | `numUniNsHo*` |
| Burgers 2D, held-out | median 0.92 × earlier span, largest 0.91 | no (head 11.5–16.9× worse: initial field) | `numUniBurgersHo*`, `numUniBurgersHead*` |
| Burgers 3D, held-out | largest 0.98 × earlier span | no | `numUniBthreeHoWorst` |
| NS harder family, output times | 2.0–2.8 × head (6-frame bank); 1.07–1.10 median, 1.45 largest (21-frame bank) | at the output times, yes | `reports/2026-12-05-harder-ns-dense-bank.md` |
| NS harder family, all 21 times (held-out) | 21-frame-bank span 0.23 / 0.17 × head (median), 0.62 / 0.46 (largest) | no | same report, job C |

**Caveats.**
- NS development worst-case ratio 1.13 (above the 1.10 bar; held-out passed at 1.08 and 1.09) — `numUniNsDevWorst`.
- **Harder family, resolved 2026-12-05/06**: its POD bank was built from the six output frames only, while its heads
  were trained on 21 frames. Between output times the bank's projection error is 10.7× / 19.2× its value at
  $t=0.04$, and the frozen head is no better than the span when errors are measured every 0.01 — its 2–3× advantage
  exists only at the output times. A 21-frame bank makes the span far more accurate over the whole sampled trajectory
  (confirmed on held-out cases). Wider tests (2026-12-04) did not help. Comparator: the paper's frozen head, trained for
  the 6-frame bank; a head retrained on the 21-frame bank was not tested.
- The paper's headline speedup on the harder family (3.3–11.7×, held-out, three seeds) is measured at the output times.
  Re-measured on 32 development cases at $64^3$ (seed 0, 80-entry ladder, every call returning all 21 frames;
  `reports/2026-12-06-harder-ns-alltimes-speedup.md`): the frozen heads are 5.9–9.6× faster than the matched solver at
  the output times and 3.1–5.0× over all times; the 21-frame-bank span is 3.5–5.0× on either measure.
- One trained bank and head per problem; development choices; discrete same-grid references (NS controlled study).

---

## Glossary

| Term | Meaning |
|---|---|
| full-order model (FOM) | the ordinary mesh solver, one unknown per mesh value |
| case, family | one sampled problem; the distribution it comes from |
| bank, $G$ | fixed matrix whose $R$ columns are spatial functions; candidates are $Ga$ |
| coordinate network | a network that reads a point $x$ and returns the bank functions' values there |
| ordered bank, $\widehat G$, width $R'$ | bank re-combined so its columns are sorted by importance on training data; the first $R'$ columns |
| span | solving for all $R'$ weights directly |
| head, $h$, code $z$ | small network mapping $k$ numbers to bank weights; the solver finds $z$ |
| auto-decoder | training a decoder together with one free code per training example, without an encoder |
| test function, $P$, $M$ | smooth weighting vectors against which the residual is averaged; how many |
| tested residual | $SPR(\tilde u)$, the $M$ numbers the solver minimises |
| LSPG | least-squares Petrov–Galerkin: minimise a tested residual by least squares |
| Levenberg–Marquardt (LM) | damped Gauss–Newton method for nonlinear least squares |
| stationary | a point where the gradient of the objective is (numerically) zero |
| moving frame, $\delta$ | evaluating the bank at $x-s(t)$; $\delta$ is the shift's change over a step |
| projection error, best fit | distance from the reference to the closest field the trial space contains (after centroid alignment for NS) |
| in-space drift | distance from the reduced solution to that best fit, inside the trial space |
| visibility, $\sigma_{\min}$ | smallest singular value of the tested Jacobian on an orthonormal trial basis |
| seen fraction, $e_j(M)$ | share of bank function $j$'s squared norm captured by the first $M$ tests |
| test rule, $\eta$ | smallest $M$ with $e_j(M)\ge\eta$ for every retained function; $\eta=0.98$ |
| compression, rows | replacing the residual by its coordinates in a fixed basis of the space it lives in |
| stored tensor / all nodes / quadrature | three ways of evaluating the tested advection term (section 9) |
| development / held-out | cases used for choices / new cases run once after choices were fixed |
| paired median ratio | median over cases of (one model's error ÷ the other's) on the same case |
| output times / all times | the six benchmark times $t=0,0.04,\dots,0.2$ / every 0.01 |
| 6-frame / 21-frame bank | POD built from the output times only / from every 0.01 |
