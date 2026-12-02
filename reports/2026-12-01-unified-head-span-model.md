# One model for head and span: a penalised/restricted correction on the ordered bank

Tests whether one reduced model with one knob, $a=h(z)+E\beta$ (frozen head plus a controlled correction in the bank span), can replace the head (used on Navier–Stokes 3D) and the free span (used on Burgers 2D) in the JCP paper. **Numbers are final** for this lane: development cases were used for all tuning, the knob rule was committed before the held-out cases were run once, and every table is generated from the run JSONs by `reports/2026-12-01-unified-head-span-model.py`. Branch `exp/2026-12-01-unified-head-span` (mirror `origin/codeonly/exp/2026-12-01-unified-head-span`), lane `experiments/unified-head-span/`.

## Answer in brief

- **No knob setting beats the better fixed variant on either problem** on development cases: the best median ratio to the head on Navier–Stokes is 1.000, and to the span on Burgers 1.000.
- Over the tested grids every family broadly interpolates in accuracy between the two variants as its knob moves (with solver-gate failures at some interior settings, listed in the tables), and the two problems need **opposite ends** of every knob. The registered selection rule therefore picked an endpoint on both problems for every eligible family (primary family C: C_0 on Navier–Stokes = the head, C_512 on Burgers = the span). With endpoints excluded, **no family qualifies on both problems** (interior eligible: none).
- **Held-out, registered bar: NOT met.** Navier–Stokes passes (C_0: median ratio 1.000, gates 32/32). On Burgers the selected C_512 has exactly the span's error (median ratio 1.000, worst 1.000) but fails S4 in 1 of 8 cases (failed gate: second_tolerance_stationary in 1): the solve that carries the redundant head unknowns does not reach the $10^{-8}$ stationarity threshold at every step, although its trajectory agrees with the $10^{-7}$ solve within the registered refinement bound and its error equals the span's. The plain span passes all 8. Even a pass would have come only from endpoint settings, i.e. the head on Navier–Stokes and the span on Burgers under a common parameterisation: the per-problem switch, relabelled.
- Recommendation (last section): **keep both variants and print the matched baseline table**; do not unify the paper around this model.

## The model and its three variants

Bank coefficients are $a=h(z)+E\beta$. $h$ is the frozen trained head, $E$ embeds a correction $\delta=E\beta$ in the bank span, and all unknowns are solved together by the existing least-squares (Levenberg–Marquardt) reduced solve of the tested residual. Knob grids were fixed in the protocol before any run.

```mermaid
flowchart LR
  z["latent z (k)"]:::solved --> h["frozen head h"]:::frozen
  h --> plus(("+"))
  beta["correction β"]:::solved --> E["embedding E<br/>A: I + penalty μ<br/>B: visible directions τ<br/>C: first R' columns"]:::knob
  E --> plus
  plus --> a["bank coefficients a"] --> G["frozen ordered bank G"]:::frozen --> u["field"]
  u --> res["tested residual P R(u)"] --> lm["LM solve of (z, β)"]:::solved
  classDef frozen fill:#e8f0fb,stroke:#257de0
  classDef solved fill:#e6f7f2,stroke:#00b894
  classDef knob fill:#fdeee6,stroke:#f47230
```

- **A, penalty**: $E=I$, objective $\tfrac12\|WR(a)\|^2+\tfrac12\mu^2\hat\sigma^2\|G\delta\|_{\mathsf M}^2$, $\hat\sigma$ = largest visibility of the span at the initial state, so directions with visibility $\sigma_i\ll\mu\hat\sigma$ are suppressed. $\mu\to\infty$ is the head, $\mu=0$ the span. **A-w** weights the penalty by the inverse spread of the training coefficients along each ordered direction.
- **B, restricted**: $E$ = singular vectors of the tested span Jacobian with $\sigma_i\ge\tau\sigma_1$, recomputed every step.
- **C, prefix correction** (proposed in the protocol from Corollary "fewer directions" and Proposition "nested prefixes"): $E$ = first $R'$ ordered bank columns; $R'$ is the width knob the paper already uses.

## Experiment 1 — baseline table under identical controls

Same bank, tests, step, tolerance and solver for head and span on each problem. "Span" starts from its own projection of the initial field (its native start); "span (head-fit start)" starts from exactly the head's initial field; on Navier–Stokes $M=584$, $\Delta t=0.01$, error = max over evolved times; on Burgers $R=512$, $M=8192$, $\Delta t=0.005$, error = max over all times including $t=0$. "Better" is the variant with the lower median error on that cohort. Time ratios pair each arm with the better variant in the same job.

**Navier–Stokes, development (32 cases)** — better variant: head

| setting | median error | worst error | median ratio to head | median ratio to span | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates |
|---|---|---|---|---|---|---|---|---|
| head | 0.086% | 0.247% | 1.000 | 0.138 | 0/32 | 1.00 | 61 | 32/32 |
| span (own projection start) | 0.688% | 1.704% | 7.274 | 1.000 | 0/32 | 1.40 | 85 | 32/32 |
| span (head-fit start) | 0.679% | 1.703% | 7.243 | 0.997 | 0/32 | 1.39 | 85 | 32/32 |

**Navier–Stokes, held-out (32 cases)** — better variant: head

| setting | median error | worst error | median ratio to head | median ratio to span | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates |
|---|---|---|---|---|---|---|---|---|
| head | 0.080% | 0.169% | 1.000 | 0.158 | 0/32 | 1.00 | 61 | 32/32 |
| span (own projection start) | 0.545% | 1.061% | 6.361 | 1.000 | 0/32 | 1.39 | 84 | 32/32 |
| span (head-fit start) | 0.546% | 1.064% | 6.362 | 0.999 | 0/32 | 1.39 | 84 | 32/32 |

**Burgers, development (6 cases)** — better variant: span

| setting | median error | worst error | median ratio to head | median ratio to span | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates |
|---|---|---|---|---|---|---|---|---|
| head | 1.503% | 2.545% | 1.000 | 11.487 | 0/6 | 1.43 | 302 | 5/6 |
| span (own projection start) | 0.148% | 0.392% | 0.087 | 1.000 | 6/6 | 1.00 | 150 | 6/6 |
| span (head-fit start) | 1.503% | 2.545% | 1.000 | 11.487 | 0/6 | 1.00 | 150 | 6/6 |

**Burgers, held-out (8 cases)** — better variant: span

| setting | median error | worst error | median ratio to head | median ratio to span | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates |
|---|---|---|---|---|---|---|---|---|
| head | 0.990% | 1.680% | 1.000 | 16.930 | 0/8 | 1.74 | 384 | 4/8 |
| span (own projection start) | 0.067% | 0.203% | 0.059 | 1.000 | 8/8 | 1.00 | 150 | 8/8 |
| span (head-fit start) | 0.990% | 1.680% | 1.000 | 15.778 | 2/8 | 1.00 | 150 | 7/8 |

On Navier–Stokes the head is the better variant and the span starting from the head fit is about 7.243 times worse in median (development); on Burgers the span is better and the head is 11.487 times worse in median. The Burgers head error is dominated by its initial fit: the head cannot represent the initial bump as well as the 512-wide span (median initial error 1.503% against 0.102%). Started from the head's initial field, the Burgers span has the same max-over-time error as the head (median 1.503% against 1.503% on development), because that maximum is attained at $t=0$: on Burgers the span's advantage is its better representation of the initial field, not a better evolution from a shared field. On Navier–Stokes the two starts give nearly the same span error, so the head's advantage there is in the evolution.

## Experiment 2 — Navier–Stokes development cases: error and time against the knob

![knob sweeps](2026-12-01-unified-head-span-model-assets/knob-sweep.png)

*Development cases, consistent start. Rows 1–2: Navier–Stokes (better variant: head); rows 3–4: Burgers (better variant: span). Each column is one family, its knob values ordered from the head end (left) to the span end (right). Dashed lines: the registered 1.10 error and 1.5 time bars; circled points meet S1–S4 on development cases. Exact values are in the tables below.*

*"Meets S1–S4" on development is a screen: for the Burgers development jobs the second-tolerance stationarity was not recorded and B has no finite-difference check (Amendment 2), so on Burgers development that part of S4 is unverified, and B's zero gate passes there mean "not checked", not a demonstrated defect. Times are rollout times from a prepared initial state (one warm repetition per arm and case), not complete-query costs. A case counts as a win only if its error is below the comparator's by more than one part in a million.*

**A (penalty)**

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 |
|---|---|---|---|---|---|---|---|---|---|
| A μ=0 | 0.688% | 1.704% | 7.274 | 6.891 | 0/32 | 1.66 | 84 | 32/32 | no |
| A μ=0.0001 | 0.688% | 1.703% | 7.270 | 6.888 | 0/32 | 6.51 | 410 | 32/32 | no |
| A μ=0.001 | 0.645% | 1.643% | 6.895 | 6.645 | 0/32 | 3.50 | 207 | 32/32 | no |
| A μ=0.003 | 0.492% | 1.373% | 5.202 | 5.555 | 0/32 | 2.78 | 161 | 32/32 | no |
| A μ=0.01 | 0.236% | 0.615% | 2.544 | 2.489 | 0/32 | 2.23 | 121 | 32/32 | no |
| A μ=0.03 | 0.152% | 0.370% | 1.687 | 1.497 | 0/32 | 1.89 | 100 | 32/32 | no |
| A μ=0.1 | 0.112% | 0.293% | 1.228 | 1.187 | 0/32 | 1.60 | 80 | 32/32 | no |
| A μ=0.3 | 0.093% | 0.254% | 1.053 | 1.027 | 0/32 | 1.30 | 62 | 32/32 | yes |
| A μ=1 | 0.086% | 0.247% | 1.001 | 0.999 | 7/32 | 1.32 | 61 | 32/32 | yes |
| A μ=∞ (10⁸) | 0.086% | 0.247% | 1.000 | 1.000 | 0/32 | 1.30 | 61 | 32/32 | yes |
| A μ=0 (common start) | 0.679% | 1.703% | 7.243 | 6.889 | 0/32 | 1.68 | 84 | 32/32 | no |
| A μ=0.01 (common start) | 0.237% | 0.614% | 2.545 | 2.485 | 0/32 | 2.21 | 121 | 32/32 | no |
| A μ=0.1 (common start) | 0.112% | 0.293% | 1.229 | 1.185 | 0/32 | 1.60 | 80 | 32/32 | no |
| A μ=∞ (10⁸) (common start) | 0.086% | 0.247% | 1.000 | 1.000 | 0/32 | 1.31 | 61 | 32/32 | yes |

**A-w (weighted penalty)**

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 |
|---|---|---|---|---|---|---|---|---|---|
| A-w μ=0 | 0.688% | 1.704% | 7.274 | 6.891 | 0/32 | 1.65 | 84 | 32/32 | no |
| A-w μ=0.0001 | 0.123% | 0.320% | 1.327 | 1.295 | 0/32 | 3.04 | 182 | 32/32 | no |
| A-w μ=0.001 | 0.096% | 0.257% | 1.056 | 1.039 | 0/32 | 2.05 | 115 | 32/32 | no |
| A-w μ=0.003 | 0.090% | 0.251% | 1.015 | 1.014 | 0/32 | 1.79 | 97 | 32/32 | no |
| A-w μ=0.01 | 0.087% | 0.248% | 1.003 | 1.002 | 6/32 | 1.59 | 81 | 32/32 | no |
| A-w μ=0.03 | 0.086% | 0.248% | 1.000 | 1.001 | 12/32 | 1.42 | 70 | 32/32 | yes |
| A-w μ=0.1 | 0.086% | 0.247% | 1.000 | 1.001 | 13/32 | 1.30 | 61 | 32/32 | yes |
| A-w μ=0.3 | 0.086% | 0.247% | 1.000 | 1.000 | 16/32 | 1.31 | 61 | 32/32 | yes |
| A-w μ=1 | 0.086% | 0.247% | 1.000 | 1.000 | 16/32 | 1.31 | 61 | 32/32 | yes |
| A-w μ=∞ (10⁸) | 0.086% | 0.247% | 1.000 | 1.000 | 0/32 | 1.30 | 61 | 32/32 | yes |

**B (restricted)**

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 |
|---|---|---|---|---|---|---|---|---|---|
| B τ=0 | 0.688% | 1.704% | 7.274 | 6.891 | 0/32 | 3.62 | 66 | 32/32 | no |
| B τ=0.0001 | 0.688% | 1.704% | 7.274 | 6.891 | 0/32 | 3.67 | 66 | 32/32 | no |
| B τ=0.001 | 0.688% | 1.704% | 7.274 | 6.891 | 0/32 | 3.55 | 66 | 32/32 | no |
| B τ=0.003 | 0.688% | 1.704% | 7.274 | 6.891 | 0/32 | 3.52 | 66 | 32/32 | no |
| B τ=0.01 | 0.688% | 1.703% | 7.274 | 6.890 | 0/32 | 14.19 | 674 | 28/32 | no |
| B τ=0.03 | 0.688% | 1.704% | 7.272 | 6.891 | 0/32 | 20.30 | 1058 | 21/32 | no |
| B τ=0.1 | 0.629% | 1.683% | 6.638 | 6.809 | 0/32 | 29.31 | 1638 | 1/32 | no |
| B τ=0.3 | 0.139% | 0.333% | 1.538 | 1.347 | 0/32 | 5.20 | 156 | 32/32 | no |
| B τ=2 | 0.086% | 0.247% | 1.000 | 1.000 | 0/32 | 3.49 | 61 | 32/32 | no |

**C (prefix correction)**

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 |
|---|---|---|---|---|---|---|---|---|---|
| C R'=0 | 0.086% | 0.247% | 1.000 | 1.000 | 0/32 | 1.00 | 61 | 32/32 | yes |
| C R'=4 | 0.087% | 0.249% | 1.005 | 1.008 | 3/32 | 1.31 | 85 | 32/32 | yes |
| C R'=8 | 0.091% | 0.263% | 1.037 | 1.063 | 0/32 | 1.42 | 93 | 32/32 | yes |
| C R'=16 | 0.103% | 0.279% | 1.131 | 1.128 | 0/32 | 1.76 | 120 | 32/32 | no |
| C R'=32 | 0.144% | 0.874% | 1.628 | 3.534 | 0/32 | 2.81 | 198 | 32/32 | no |
| C R'=48 | 0.661% | 1.286% | 6.717 | 5.201 | 0/32 | 4.36 | 299 | 28/32 | no |
| C R'=64 | 0.688% | 1.704% | 7.274 | 6.891 | 0/32 | 1.56 | 84 | 32/32 | no |

No setting beats the head (smallest median ratio 1.000, at A_1e+08). A, A-w and C pass all numerical gates in every case at every tested setting except C_48 (28/32); towards the span end the error simply approaches the span's. These are short-horizon trajectory results, not a stability proof. B equals the span for every $\tau$ below the smallest relative visibility of the span, whose median $\sigma_{\min}/\sigma_1$ at the initial state is 0.0093 on Navier–Stokes development cases (0.142 on Burgers, where B therefore equals the span for all $\tau\le0.1$). B fails the solver gates in many cases for $0.01\le\tau\le0.1$ and costs more than 1.5× the head at every $\tau$ because of its per-step singular value decomposition.

## Experiment 3 — Burgers development cases


**A (penalty)**

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 |
|---|---|---|---|---|---|---|---|---|---|
| A μ=0 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.08 | 150 | 6/6 | yes |
| A μ=0.0001 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 48.52 | 8326 | 0/6 | no |
| A μ=0.001 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 57.75 | 10000 | 0/6 | no |
| A μ=0.003 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 52.82 | 9211 | 0/6 | no |
| A μ=0.01 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 34.40 | 5900 | 1/6 | no |
| A μ=0.03 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 16.85 | 2874 | 3/6 | no |
| A μ=0.1 | 0.168% | 0.393% | 1.071 | 1.002 | 6/6 | 6.34 | 1058 | 4/6 | no |
| A μ=0.3 | 0.341% | 0.570% | 3.333 | 1.454 | 6/6 | 2.87 | 458 | 6/6 | no |
| A μ=1 | 1.003% | 1.515% | 7.883 | 3.865 | 6/6 | 2.15 | 333 | 5/6 | no |
| A μ=∞ (10⁸) | 1.503% | 2.545% | 11.487 | 6.494 | 0/6 | 1.96 | 302 | 5/6 | no |
| A μ=0 (common start) | 1.503% | 2.545% | 11.487 | 6.494 | 0/6 | 1.08 | 150 | 6/6 | no |
| A μ=0.01 (common start) | 1.503% | 2.545% | 11.487 | 6.494 | 0/6 | 33.80 | 5796 | 1/6 | no |
| A μ=0.1 (common start) | 1.503% | 2.545% | 11.487 | 6.494 | 0/6 | 6.73 | 1126 | 4/6 | no |
| A μ=∞ (10⁸) (common start) | 1.503% | 2.545% | 11.487 | 6.494 | 0/6 | 1.96 | 302 | 5/6 | no |

**A-w (weighted penalty)**

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 |
|---|---|---|---|---|---|---|---|---|---|
| A-w μ=0 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.08 | 150 | 6/6 | yes |
| A-w μ=0.0001 | 0.362% | 0.624% | 2.413 | 1.593 | 6/6 | 25.61 | 4396 | 2/6 | no |
| A-w μ=0.001 | 0.686% | 1.266% | 5.948 | 3.230 | 6/6 | 3.71 | 604 | 5/6 | no |
| A-w μ=0.003 | 0.905% | 1.653% | 7.580 | 4.219 | 6/6 | 2.77 | 445 | 5/6 | no |
| A-w μ=0.01 | 1.130% | 2.047% | 9.082 | 5.223 | 6/6 | 2.36 | 372 | 5/6 | no |
| A-w μ=0.03 | 1.256% | 2.281% | 9.932 | 5.820 | 6/6 | 2.17 | 341 | 6/6 | no |
| A-w μ=0.1 | 1.372% | 2.436% | 10.642 | 6.217 | 6/6 | 2.02 | 312 | 6/6 | no |
| A-w μ=0.3 | 1.452% | 2.509% | 11.177 | 6.403 | 6/6 | 1.98 | 306 | 6/6 | no |
| A-w μ=1 | 1.490% | 2.538% | 11.413 | 6.476 | 6/6 | 1.96 | 302 | 6/6 | no |
| A-w μ=∞ (10⁸) | 1.503% | 2.545% | 11.487 | 6.494 | 0/6 | 1.96 | 302 | 5/6 | no |

**B (restricted)**

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 |
|---|---|---|---|---|---|---|---|---|---|
| B τ=0 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.49 | 150 | 0/6 | no |
| B τ=0.0001 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.49 | 150 | 0/6 | no |
| B τ=0.001 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.49 | 150 | 0/6 | no |
| B τ=0.003 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.49 | 150 | 0/6 | no |
| B τ=0.01 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.49 | 150 | 0/6 | no |
| B τ=0.03 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.49 | 150 | 0/6 | no |
| B τ=0.1 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.49 | 150 | 0/6 | no |
| B τ=0.3 | 0.176% | 0.394% | 1.164 | 1.005 | 6/6 | 12.78 | 2124 | 0/6 | no |
| B τ=2 | 1.503% | 2.545% | 11.487 | 6.494 | 0/6 | 2.36 | 302 | 0/6 | no |

**C (prefix correction)**

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 |
|---|---|---|---|---|---|---|---|---|---|
| C R'=0 | 1.503% | 2.545% | 11.487 | 6.494 | 0/6 | 1.39 | 302 | 5/6 | no |
| C R'=16 | 1.436% | 2.500% | 11.106 | 6.379 | 6/6 | 1.49 | 322 | 6/6 | no |
| C R'=32 | 1.317% | 2.406% | 10.342 | 6.140 | 6/6 | 1.66 | 362 | 6/6 | no |
| C R'=64 | 1.153% | 2.219% | 9.187 | 5.662 | 6/6 | 1.93 | 420 | 6/6 | no |
| C R'=128 | 0.872% | 1.802% | 7.260 | 4.599 | 6/6 | 2.97 | 646 | 6/6 | no |
| C R'=256 | 0.390% | 0.771% | 3.016 | 1.966 | 6/6 | 22.43 | 4754 | 0/6 | no |
| C R'=512 | 0.148% | 0.392% | 1.000 | 1.000 | 6/6 | 1.07 | 150 | 6/6 | yes |

**Does a head part let a narrower span reach the same error?** Not with the tested solver and settings. With the head on the full bank and a correction on the first 256 ordered columns, the worst development error is 0.771% (median 0.390%), 1.966 times the 512-wide span, and its solves pass all gates in 0 of 6 cases. For context only (different job and $M=4096$): the paper's plain 256-wide span has worst 0.835% and median 0.459%; a matched comparison (same $M$, same job) was not run, so the size of the head part's contribution at width 256 is not established.

Variant A reaches span accuracy on Burgers for $\mu\le0.1$ (A μ=0.1: median ratio 1.071, worst 1.002), but the coupled solve with 528 unknowns is slow and often exhausts its iteration budget there (time ratio 6.3, gates 4/6). For $\mu\ge0.3$ the solve is faster (time ratio 2.87 at μ=0.3, 1.96 at the head limit, all above the 1.5 bar) but the error grows towards the head. On Navier–Stokes the same family needs $\mu\ge0.3$ to stay within 10% of the head. The usable ranges do not overlap.

## Experiment 4 — knob rule and held-out cases

The rule (`analysis/select_knob.py`, committed with its output before any held-out run): per family and problem, the development setting meeting S1–S4 with the smallest median ratio (ties within 0.01 broken by time); a family is eligible only with a qualifying setting on both problems. Selected settings:

| family | Navier–Stokes setting | Burgers setting | interior (endpoints excluded) |
|---|---|---|---|
| A | A_1e+08 | A_0 | NS A_1; Burgers none qualifies |
| Aw | Aw_1e+08 | Aw_0 | NS Aw_0.1; Burgers none qualifies |
| B | none qualifies | none qualifies | NS none qualifies; Burgers none qualifies |
| C | C_0 | C_512 | NS C_4; Burgers none qualifies |

Held-out result against the registered bar (S1 median ratio ≤ 1.10, S2 worst ratio ≤ 1.10, S3 time ratio ≤ 1.5, S4 all gates; both problems):

| family | problem | setting | median ratio | worst ratio | time ratio | gates | meets S1–S4 | controls passed |
|---|---|---|---|---|---|---|---|---|
| A | Navier–Stokes 3D | A_1e+08 | 1.000 | 1.000 | 1.30 | 32/32 | yes | yes |
| A | Burgers 2D | A_0 | 1.000 | 1.000 | 1.08 | 6/8 | no | yes |
| Aw | Navier–Stokes 3D | Aw_1e+08 | 1.000 | 1.000 | 1.29 | 32/32 | yes | yes |
| Aw | Burgers 2D | Aw_0 | 1.000 | 1.000 | 1.07 | 6/8 | no | yes |
| C | Navier–Stokes 3D | C_0 | 1.000 | 1.000 | 1.00 | 32/32 | yes | yes |
| C | Burgers 2D | C_512 | 1.000 | 1.000 | 1.06 | 7/8 | no | yes |

All held-out arms (including the interior diagnostics that were not selected):

**Navier–Stokes 3D, held-out** — better variant: head

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 | gate failures (cases) |
|---|---|---|---|---|---|---|---|---|---|---|
| head | 0.080% | 0.169% | 1.000 | 1.000 | 0/32 | 1.00 | 61 | 32/32 | yes | — |
| span (own projection start) | 0.545% | 1.061% | 6.361 | 6.294 | 0/32 | 1.39 | 84 | 32/32 | no | — |
| span (head-fit start) | 0.546% | 1.064% | 6.362 | 6.314 | 0/32 | 1.39 | 84 | 32/32 | no | — |
| A μ=1 | 0.080% | 0.168% | 1.001 | 0.999 | 6/32 | 1.30 | 61 | 32/32 | yes | — |
| A μ=∞ (10⁸) | 0.080% | 0.169% | 1.000 | 1.000 | 0/32 | 1.30 | 61 | 32/32 | yes | — |
| A-w μ=0.1 | 0.080% | 0.169% | 1.000 | 1.000 | 15/32 | 1.31 | 61 | 32/32 | yes | — |
| A-w μ=∞ (10⁸) | 0.080% | 0.169% | 1.000 | 1.000 | 0/32 | 1.29 | 61 | 32/32 | yes | — |
| C R'=0 | 0.080% | 0.169% | 1.000 | 1.000 | 0/32 | 1.00 | 61 | 32/32 | yes | — |
| C R'=4 | 0.080% | 0.171% | 1.004 | 1.013 | 4/32 | 1.37 | 84 | 32/32 | yes | — |

**Burgers 2D, held-out** — better variant: span

| setting | median error | worst error | median ratio to better | worst ratio to better | cases better than head (beyond round-off) | median time ratio to better | median LM iterations | cases passing all gates | meets S1–S4 | gate failures (cases) |
|---|---|---|---|---|---|---|---|---|---|---|
| head | 0.990% | 1.680% | 16.930 | 8.272 | 0/8 | 1.74 | 384 | 4/8 | no | second_tolerance_stationary ×4 |
| span (own projection start) | 0.067% | 0.203% | 1.000 | 1.000 | 8/8 | 1.00 | 150 | 8/8 | yes | — |
| span (head-fit start) | 0.990% | 1.680% | 15.778 | 8.272 | 2/8 | 1.00 | 150 | 7/8 | no | second_tolerance_stationary ×1 |
| A μ=0 | 0.067% | 0.203% | 1.000 | 1.000 | 8/8 | 1.08 | 150 | 6/8 | no | second_tolerance_stationary ×2 |
| A μ=0.1 | 0.084% | 0.228% | 1.257 | 1.125 | 8/8 | 13.89 | 2366 | 3/8 | no | stationary ×4, second_tolerance_stationary ×5 |
| A-w μ=0 | 0.067% | 0.203% | 1.000 | 1.000 | 8/8 | 1.07 | 150 | 6/8 | no | second_tolerance_stationary ×2 |
| C R'=256 | 0.126% | 0.576% | 2.640 | 2.838 | 8/8 | 31.30 | 6593 | 0/8 | no | stationary ×8, second_tolerance_stationary ×8 |
| C R'=512 | 0.067% | 0.203% | 1.000 | 1.000 | 8/8 | 1.06 | 150 | 7/8 | no | second_tolerance_stationary ×1 |

Held-out reproduction of the published Navier–Stokes ratio: lane 6.362 against published 6.362 (passed; the automated check compares medians only; the independent conclusions review compared both arms case by case and found agreement to better than 1e-11 relative).

## Controls

| check | Navier–Stokes | Burgers |
|---|---|---|
| published development numbers reproduced (2%) | span/head median 7.059 vs 7.059, worst per-case difference 0.034% | span worst 0.392% vs 0.392% |
| limit identities (μ→∞ = head, μ=0 = span, R'=0 / R'=R, τ) | 704 checks, all pass; worst gap 2.8e-09·‖u₀‖ | 108 checks, all pass; worst gap 2.3e-08·‖u₀‖ |
| held-out identities (Navier–Stokes 3D) | 192 checks, all pass | cohort complete: True |
| held-out identities (Burgers 2D) | 40 checks, all pass | cohort complete: True |

## What failed and was retracted or repaired

- **Burgers stationarity test made the μ→∞ control pass vacuously** (Amendment 1): the parent lane divides by the Frobenius norm of the whole Jacobian, so a large penalty block made every step 'stationary' after zero iterations (51% error). Caught by the local smoke test; replaced by the column-normalised test of the Navier–Stokes lane for all arms, with the parent solver kept as an in-job control.
- **First Navier–Stokes submission failed in one second** (template bug: `CONFIG` substituted inside `MPLCONFIGDIR`); no results, recorded in `runs/attempt1-sacct.txt`.
- **Independent code review (Codex) found qualification and timing gaps** (Amendment 2, `reviews/codex-code-review-1.md` in the assets): timing paired across jobs/GPUs, an incomplete S4 flag, vacuous identity and Burgers-B finite-difference checks, a clock that omitted coefficient reconstruction. All fixed before held-out; the first Navier–Stokes development runs were superseded and rerun. The Burgers development jobs predate the fix: their B arms have no finite-difference check (so B shows 0 gate passes on Burgers development) and their second-tolerance stationarity is not recorded.
- **Burgers head fits flagged unqualified at a round-off floor** (Amendment 3): converged fits (8 starts agree to 1e-16) ended on the tiny-step rule at stationarity 1–4e-9 against a 1e-9 threshold; a floor rule was registered before held-out and applied to development and held-out alike. This **relaxed an initializer qualification gate after development data had been seen**; it is defensible (identical multistart costs, tolerance gaps four orders below the errors) and changes no error, but it means S4 is not exactly the gate registered on the protocol date.
- **Independent conclusions review (Codex, `reviews/codex-conclusions-review-1.md`)** recomputed all aggregate rows from the raw summaries and confirmed the controls and the ordering of commits, and found overstatements in the first draft of this report, now corrected: a claimed Burgers head/span gap "under identical initial fields" (false: from the head fit both have the same max error), "qualified across the whole knob range" for C (false at R'=48), unqualified "stable and monotonic" wording, an unscoped "no" for the narrower span, and round-off differences counted as wins.
- **Missing diagnostic.** For the held-out Burgers failures of the second-tolerance stationarity gate, the summaries retain only a pass/fail flag, not the failing step, attained stationarity or reason; the trajectory gaps (at most 3e-9·‖u₀‖ against a 1e-6 bound) are retained.

## Budget

60 Tufts jobs (A100, `gpu` partition), 26136 allocated GPU-seconds = 7.26 GPU-hours of the 300 GPU-hour ceiling; namespace `/cluster/tufts/paralab/tawal01/unified-head-span-20261201/` (cleaned after pull). Every log shows `jax_backend=gpu`; x64 and highest matmul precision throughout.

## Is the bar right?

The 10% / 1.5× bar is reasonable, with one weakness that this study exposes: because the knob may differ per problem, a family passes simply by allowing both endpoints, which is exactly the per-problem choice a referee objects to. A bar that answers the referee needs either one knob value for both problems or an interior setting on each. The interior check reported above is that stricter reading; it fails on development cases already.

## Recommendation

Keep both variants and print the matched baseline table. The unified model contains both variants exactly at its limits and, over the tested grids, broadly interpolates between them, but on these two problems no tested setting is better than the endpoint suited to each problem, the endpoints required are opposite, and the interior settings that come close are either slower (Burgers, A) or worse (Navier–Stokes, every family). This is a result for these frozen banks and heads, short horizons, 32+32 Navier–Stokes and 6+8 Burgers cases and this solver, not a proof that no unified model can work. Writing the paper as "one model, one tuned parameter" would therefore describe a relabelling of the head/span choice, not a new method. The defensible statement is the one the baseline table supports: with identical bank, tests, step, tolerance and solver, the head is the better variant on Navier–Stokes (in the evolution, from an identical initial field) and the span is the better variant on Burgers (because it represents the initial field far better; from the head's initial field the two are equal), by large factors, and the paper uses each where it is better while reporting the other.

## Glossary

| term | meaning |
|---|---|
| bank | a fixed set of learned spatial functions; a field is a weighted sum of them (64 functions for Navier–Stokes, 512 for Burgers). |
| head | a small trained network that maps a few latent numbers $z$ (8 for Navier–Stokes, 16 for Burgers) to bank weights; a nonlinear model. |
| span | all weighted sums of the bank (or of its first $R'$ ordered functions); a linear model with one unknown per function. |
| ordered bank, prefix, $R'$ | the bank functions sorted from most to least important on training data; a prefix is the first $R'$ of them. |
| correction $\delta$, $E$, $\beta$ | the part of the bank weights not produced by the head; $E$ fixes which directions it may use and $\beta$ are its unknowns. |
| knob ($\mu$, $\tau$, $R'$) | the one parameter that moves a family from the head (one end) to the span (other end). |
| tests, $M$ | the $M$ fixed weighting vectors (smooth sine modes) against which the equation residual is measured. |
| visibility, $\sigma_i$ | singular values of the tested Jacobian on a physically orthonormal basis: how strongly a unit change of the field along a direction shows up in the tested residual. |
| LM | Levenberg–Marquardt, the damped least-squares iteration used for every reduced solve. |
| consistent / common start | whether the correction starts at its knob-controlled fit of the initial field (the deployable model) or at zero, so the start equals the head fit (a control). |
| error of a case | largest relative $L^2$ difference from the same-grid full-order reference over the time steps, normalised by the initial field (Navier–Stokes: evolved times only; Burgers: including $t=0$). |
| median / worst error | median / largest case error over the cases of a cohort. |
| ratio to better | case error divided by the same case's error for the better fixed variant (head on Navier–Stokes, span on Burgers); the median and worst columns use the median of per-case ratios and the ratio of the worst errors. |
| time ratio | warm wall time of the whole rollout (second of two identical runs) divided by that of the better variant in the same job on the same GPU; a same-implementation relative measure, not a production timing. |
| gates | numerical checks per case: every step stationary at both solver tolerances, trajectories at the two tolerances agree, finite-difference check of the Jacobian, repeat run identical, reference and initial fit qualified, and the same for the comparator. |
| S1–S4 | the registered success bar: median ratio ≤ 1.10, worst ratio ≤ 1.10, time ratio ≤ 1.5, all gates, on held-out cases of both problems. |
| development / held-out | development cases were used for every choice; held-out cases (the paper's held-out cohorts, seeds 2026112301 and 2026111902) were run once after the knob rule was committed. Sealed test cohorts were not touched. |
| limit identity | a control: the knob at its head (span) end must reproduce the head (span) trajectory to round-off in the same job. |
| endpoint / interior | a knob value at the head or span limit, or strictly between them. |
