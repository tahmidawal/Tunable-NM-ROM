# One reduced model for both problems: the bank span with an energy-rule test space

Round 2 of the unified-model question (round 1: `reports/2026-12-01-unified-head-span-model.md`). The model, its test-count rule and its compression were frozen before a single run on fresh held-out cases; **numbers are final**. Every table is generated from the run JSONs by `reports/2026-12-02-unified-span-energy-rule.py`. Lane `exp/2026-12-02-unified-span-tests` (mirror `origin/codeonly/exp/2026-12-02-unified-span-tests`).

## Answer in brief

- **One model meets the registered bar on held-out cases on both problems** (success): the span of the full ordered bank, tested against the smallest number of smooth tests (a multiple of 4) that sees at least 98% of every bank function's energy. On 32 fresh Navier–Stokes cases its median error is 1.051× the head's, worst case 1.080×, at 1.34× the head's solve time; on 8 fresh Burgers cases it is 0.921× the paper's span (median), 0.915× (worst), at 1.30× its time. All numerical gates pass in every case.
- **Why it works.** The span's failure on Navier–Stokes was not the span: the paper's 584 smooth tests see only 39.604% of the median bank function's energy and 6.101% of the worst. With tests that see the bank, the span's visibility rises from 0.0093 to 0.95 and its drift largely disappears. This is the mechanism the paper proposes, now shown directly.
- **Caveat.** On development cases the Navier–Stokes worst-case ratio was 1.131, above the 1.10 bar; it passed on held-out (1.080). The worst-case margin on Navier–Stokes is thin and case-dependent; the median result (within about 4–5% of the head) is the robust one. The held-out run was made at the user's explicit decision after this development shortfall was reported.
- **Recommendation.** The paper can present one model — the ordered-bank span with width $R'$ as its single knob and a test space fixed by the bank-energy rule — and report the head as a specialised compression that ties it on Navier–Stokes. Details and limits below.

## The model

$$\tilde u = \widehat G_{R'}\,c,\qquad c^\star=\arg\min_c \tfrac12\|Q^{\mathsf T} W_M R(\widehat G_{R'}c)\|_2^2,\qquad M = \min\{M\in4\mathbb N:\ \textstyle\sum_{m\le M}(w_m^{\mathsf T}g_j)^2\ge 0.98\,\|g_j\|^2\ \ \forall j\le R'\}.$$

$Q$ is the offline compression basis (Navier–Stokes only; identity on Burgers). With the exact basis the objective equals the full tested residual; the frozen model uses an importance-weighted truncation of it, an approximation whose effect on accuracy was measured on development cases (table 4), not bounded a priori.

- Tests $W_M$: the first $M$ smooth Fourier (Navier–Stokes) or sine (Burgers) modes, as in the paper; only their number changes, and it is computed from the bank alone. Navier–Stokes: $M=35432$ (paper: 584); Burgers ($R'=512$): $M=28308$ (paper: 8192).
- Navier–Stokes cost: the residual is unweighted and compressed once offline. Its building blocks span at most $2R'+R'(R'+1)/2+3R'=2400$ directions (exact compression, verified equal to the uncompressed solve to 3e-15·‖u₀‖); importance weights from the bank's training spread then keep 279 rows. Viscosity enters only as a scalar, so nothing is recomputed per query.
- Burgers: unchanged dense solver at the new $M$. Width $R'$ stays the paper's knob; both problems use the full bank.

```mermaid
flowchart LR
  bank["frozen ordered bank (offline)"]:::frozen --> rule["energy rule: smallest M with ≥98% of every function seen"]:::offline
  rule --> comp["offline compression of the tested residual"]:::offline
  comp --> solve["per query: LM solve for c"]:::solved
  solve --> u["field = bank · c"]
  classDef frozen fill:#e8f0fb,stroke:#257de0
  classDef offline fill:#fdeee6,stroke:#f47230
  classDef solved fill:#e6f7f2,stroke:#00b894
```

## Held-out result (fresh cohorts, run once, model frozen beforehand)

| problem | comparator | cases | median error ratio | worst-case ratio | time ratio | cases passing all gates | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Navier–Stokes | head, 584 tests | 32 | 1.051 | 1.080 | 1.34 | 32/32 | yes | yes | yes | yes |
| Burgers | span, 8192 tests | 8 | 0.921 | 0.915 | 1.30 | 8/8 | yes | yes | yes | yes |

Held-out medians: Navier–Stokes unified 0.097% against head 0.094%; Burgers unified 0.230% against the paper's span 0.247%, and the Burgers head is 10.457× the span. Cohorts: Navier–Stokes seed 2026120201 (32 cases), Burgers seed 2026120202 (8 cases), never used before and checked not to coincide with any development, earlier held-out or training case.

## How we got there (development cases only)

**1. Test count is the cause** (8 Navier–Stokes development cases).

| tests M | median energy seen | worst energy seen | span visibility | span ÷ head (median) | span ÷ head (range) |
|---|---|---|---|---|---|
| 584 | 0.396 | 0.061 | 0.0093 | 8.052 | 4.905–14.707 |
| 2336 | 0.742 | 0.113 | 0.0307 | 5.086 | 3.528–10.762 |
| 9344 | 0.962 | 0.230 | 0.2313 | 1.116 | 1.040–3.844 |
| 37376 | 1.000 | 0.985 | 0.9541 | 1.036 | 1.005–1.120 |
| 159012 | — (complete) | — | 0.9535 | 1.036 | 1.006–1.120 |

**2. Full-width span with the rule** (32 Navier–Stokes development cases; compiled solve times).

| model | median ratio to head | worst ratio | time ratio |
|---|---|---|---|
| span_584 | 7.274 | 6.891 | 1.79 |
| span_rule | 1.028 | 1.120 | 7.93 |
| span_rule_compressed | 1.028 | 1.120 | 2.01 |
| head_rule_compressed | 1.002 | 1.039 | 1.46 |

Exact compression changes nothing (gap 3e-15); the compiled and host solvers agree to 5e-15. Per-query compression cost 1.04 s is what the offline variant removes.

**3. Width cannot be traded for time** (32 cases): narrower prefixes are cheaper but lose accuracy faster.

| width R' | tests M | rows | median ratio | worst ratio | time ratio |
|---|---|---|---|---|---|
| 16 | 6840 | 216 | 12.975 | 10.754 | 0.86 |
| 24 | 15756 | 420 | 5.252 | 5.299 | 0.97 |
| 32 | 15756 | 688 | 3.476 | 3.556 | 1.04 |
| 40 | 22964 | 1020 | 2.166 | 2.063 | 1.23 |
| 48 | 35432 | 1416 | 1.545 | 1.455 | 1.43 |
| 56 | 35432 | 1876 | 1.154 | 1.160 | 1.68 |
| 64 | 35432 | 2400 | 1.028 | 1.120 | 2.01 |

**4. Offline compression and test weighting** (32 cases).

| variant | rows | median ratio | worst ratio | time ratio | gates |
|---|---|---|---|---|---|
| span_exact | 2400 | 1.040 | 1.121 | 2.03 | 32/32 |
| span_trunc1e-06 | 279 | 1.039 | 1.131 | 1.32 | 32/32 |
| span_trunc1e-05 | 236 | 1.052 | 1.148 | 1.30 | 32/32 |
| span_trunc0.0001 | 134 | 1.138 | 1.231 | 1.26 | 32/32 |
| span_trunc1e-06 | 279 | 1.039 | 1.131 | 1.33 | 32/32 |
| span_w0.5_trunc1e-06 | 267 | 1.102 | 1.182 | 1.31 | 32/32 |
| span_w1_trunc1e-06 | 258 | 1.424 | 1.309 | 1.62 | 32/32 |
| span_w2_trunc1e-06 | 179 | 8.388 | 6.168 | 3.02 | 30/32 |
| span_w-0.25_trunc1e-06 | 290 | 1.156 | 1.230 | 1.35 | 32/32 |
| span_w-0.5_trunc1e-06 | 300 | 1.474 | 1.598 | 1.46 | 32/32 |
| span_w-1_trunc1e-06 | 323 | 3.744 | 4.970 | 1.71 | 32/32 |

Uniform weighting of the rule's tests is best; weighting towards large or small scales is worse in both directions. The frozen model uses the 1e-6 truncation.

**5. Time step** (4 worst development cases, diagnostic): halving $\Delta t$ removes part of the span's excess over its best possible fit, then it plateaus.

| Δt | case | span ÷ head(584, same Δt) | span ÷ its best fit | head ÷ span best fit |
|---|---|---|---|---|
| 0.01 | 202609202/10 | 1.170 | 1.224 | 1.047 |
| 0.01 | 2026111901/3 | 1.120 | 1.144 | 1.022 |
| 0.01 | 2026111901/15 | 1.116 | 1.134 | 1.017 |
| 0.01 | 2026111901/7 | 1.095 | 1.145 | 1.045 |
| 0.005 | 202609202/10 | 1.053 | 1.065 | 1.011 |
| 0.005 | 2026111901/3 | 1.097 | 1.108 | 1.010 |
| 0.005 | 2026111901/15 | 1.051 | 1.063 | 1.011 |
| 0.005 | 2026111901/7 | 1.081 | 1.102 | 1.019 |
| 0.0025 | 202609202/10 | 1.048 | 1.061 | 1.012 |
| 0.0025 | 2026111901/3 | 1.104 | 1.115 | 1.010 |
| 0.0025 | 2026111901/15 | 1.048 | 1.063 | 1.014 |
| 0.0025 | 2026111901/7 | 1.086 | 1.105 | 1.017 |

**6. After the freeze (option 2, development only):** pinning the moving frame ruins the span (231.224× the head); halving $\Delta t$ brings the worst-case ratio to 1.096 but costs 2.50× the head's time. No change to the frozen model.

**7. Burgers development** (6 cases, against the paper's span at 8192 tests, Amendment 4 solver):

| arm | tests | median ratio | worst ratio | time ratio | gates |
|---|---|---|---|---|---|
| head | 8192 | 11.487 | 6.494 | 1.41 | 4/6 |
| span_common | 8192 | 11.487 | 6.494 | 1.00 | 6/6 |
| span_rule | 28308 | 1.000 | 1.000 | 1.30 | 6/6 |
| head_rule | 28308 | 11.487 | 6.494 | 1.57 | 6/6 |

## What failed or was retracted

- A bigger Burgers head was not attempted: the October head-refit campaign (`worktrees/2026-10-18-jcp-qualify/experiments/separable-decoder/HFIT.md`) had already shown heads of latent size 8–128 stay 6–10× above the span's best fit.
- Galerkin (residual orthogonal to the span and frame tangent) did not converge in the local smoke test; dropped.
- Large-scale and small-scale weighting of the complete tests, narrower widths, and removing the frame all made the span worse (tables above).
- Burgers: one development case failed the strict second-tolerance stationarity gate; Amendment 4 gave the Burgers solver the Navier–Stokes round-off acceptance rule before any decisive run, after which both span arms passed every gate in every development case (the Burgers head still passed in 4 of 6).
- The Navier–Stokes worst-case ratio missed the bar on development (see Caveat). It is reported, not removed.
- Independent Codex review of code and conclusions (`codex-r2-review.md` in the assets) found the verdict script did not enforce cohort identity and completeness, the equality of the compiled (timed) and host (graded) solves, or a missing finite-difference check; all three are now enforced and the verdict is unchanged (compiled and host agree to 3e-15). It also corrected the wording of this report (the truncated objective above; "cannot beat" below; the Burgers gate statement; the scope of the freshness check).
- Review findings are listed in the assets (`codex-r2-review.md`).

## Limits

- One frozen bank and head per problem, short horizons, discrete same-grid references; 32 + 8 held-out cases. The time comparison is a same-implementation compiled solve, not a production cost study, and excludes offline work (operator build, compression), which is charged once per bank.
- On Navier–Stokes the head already sits about 2% above the span's best possible fit, so the span has little room to beat it; here it ties it.
- Comparators were fixed in the freeze document (head on Navier–Stokes, the paper's span on Burgers) from round 1's measurements; on the fresh Navier–Stokes cohort the paper's 584-test span was not re-run, so "better variant" there rests on round 1 (span about 6–7× worse than the head on two earlier cohorts).
- S2 is the ratio of the cohorts' worst errors; it does not say every case is within 10%. The fresh-cohort checks exclude coincidence with development and earlier held-out cases on both problems and with training cases on Navier–Stokes; Burgers training parameters were not compared (continuous random draws).
- The bank-energy threshold (98%) and the compression tolerance (1e-6) were chosen on development data.

## Budget

Both rounds: 111 Tufts jobs, 9.48 allocated GPU-hours of the 300 allowed.

## Glossary

| term | meaning |
|---|---|
| bank, ordered bank | a fixed set of learned spatial functions, sorted from most to least important on training data. |
| span, width $R'$ | all weighted sums of the first $R'$ bank functions; one unknown per function. The paper's tuning knob. |
| head | a small trained network mapping 8 (Navier–Stokes) or 16 (Burgers) latent numbers to bank weights. |
| tests, $M$ | the smooth weighting functions against which the equation residual is measured; $M$ is how many. |
| energy seen | the fraction of a bank function's squared norm captured by the first $M$ tests (tests are orthonormal). |
| energy rule | choose the smallest $M$ for which every bank function has at least 98% of its energy seen. |
| visibility | smallest over largest singular value of the tested Jacobian on an orthonormal span basis: how evenly the tests see all span directions. |
| drift | movement of the reduced solution within the span, away from the span's best fit, that lowers the tested residual but raises the error. |
| best possible fit (floor) | the error of the closest field in the span to the reference at each time. |
| compression (exact / truncated) | replacing the many tested residual rows by an orthonormal basis of the space they live in (exact) or of its important part (truncated); computed once offline. |
| error ratio | case error divided by the comparator's on the same case; median over cases, or worst-case error over worst-case error. |
| time ratio | median over cases of compiled solve time divided by the comparator's, measured in the same job. |
| gates | numerical checks: stationary at both solver tolerances, the two tolerances agree, finite-difference Jacobian check, reference refinement, initial fit. |
| S1–S4 | the registered bar: median ratio ≤ 1.10, worst ratio ≤ 1.10, time ratio ≤ 1.5, all gates, on held-out cases of both problems. |
| development / held-out | development cases were used for every choice; held-out cases were drawn fresh and run once after the model was frozen. |
