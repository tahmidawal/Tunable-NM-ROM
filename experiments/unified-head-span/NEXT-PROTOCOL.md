# Unified model, round 2 — 2026-12-02 (development only until a held-out run is registered)

User instruction (2026-12-02): keep pushing until one model works on both problems at the level of the
better fixed variant. Guard rules kept from round 1: all iteration on development cases; every attempt
retained; held-out once at the end with the selection rule committed first; same success bar
(`configs/criteria.json`); sealed cohorts untouched.

Why not a bigger Burgers head: the round-5 head-refit campaign (`worktrees/2026-10-18-jcp-qualify/
experiments/separable-decoder/HFIT.md`) already swept K 8–128, widths to 2048, depth, regularisation
and 8x data; the best head's fresh-state best fit stays 6–10x the span floor (t=0 worse). So round 2
tries to make the **span** work on Navier–Stokes instead (the span is already the paper's knob R').

Step S1 (diagnostic): the NS span's drift is along directions the 584 smooth tests barely see. Sweep
M = 584, 2336, 9344, 37376 and the full dealiased space 159012 (= the complete spectral residual),
recording test energy captured per bank function, visibility, span/head error and time, and the span's
projection floor, on 8 development cases. Promotion: a span setting whose dev median error is within
1.10x of the head is carried to the full 32-case development sweep.

## S1 outcome (8 dev cases, jobs 7817659/7817660)

Span/head NS error ratio falls from 4.9–16x at M=584 to 1.01–1.08x at M=37376 and the full residual
(identical). The tests at M=584 see a median 40% (worst 6%) of a bank function's energy; at 37376 at
least 98.5%; relative visibility tracks it (0.009 -> 0.95). The head is already at the span's
projection floor on NS, so the span can tie but not beat it.

## Round-2 model (fixed now, before the 32-case dev runs)

**Unified model = the span of the ordered bank, tested against the first M_rule smooth tests, where
M_rule is the smallest M at which every bank function has >= 98% of its energy in the tests.** The
rule uses the bank alone. NS: computed in-job (expected ~37k); Burgers (R'=512): M_rule = 28308
(`analysis/burgers_m_rule.json`). On NS the residual is exactly compressed to rank(B) <= 2400 rows
per query (`ns/compress.py`; control: compressed == raw trajectory). Timing: compiled LM
(`ns/fast_lm.py`) for both head and span on NS (control: compiled == host trajectory); Burgers
already uses its compiled solver. Comparators are unchanged: head at M=584 (NS), span at M=8192
(Burgers). Success bar unchanged (criteria.json S1–S4).

## Round 2 results so far (development)

- NS 32 cases, span with the energy rule (M=35432): median error ratio to head 1.028, worst-case ratio
  1.120, gates 32/32; compressed solve 2.0x the head's compiled time plus a 1 s per-query compression.
- Burgers 6 cases, span at M_rule=28308: error <= the M=8192 span in every case, time ratio ~1.28.
- NS width sweep (R' 16..64): narrower spans are cheaper but lose accuracy fast (R'=56 ~1.15x, R'=48
  ~1.5x); full width is needed.
- Local smoke (worst dev case): offline, viscosity-independent compression of the unweighted residual
  with importance-weighted truncation keeps 279 rows (tol 1e-6) at unchanged error and head-level time;
  a Galerkin/tangent solve did not converge (non-stationary steps, 100x slower) and is dropped.

Next: r2c on all 32 NS dev cases (truncation 1e-6, 1e-5, 1e-4).

## Round 2c/2w (development)

- r2c, 32 NS dev cases, unweighted residual, offline importance-weighted compression to 279 rows
  (tol 1e-6): median 1.039, worst-case ratio 1.131, compiled time ratio 1.32, gates 32/32. Exact (2400
  rows) 1.040 / 1.121 / 2.03. Truncation 1e-4 (134 rows): 1.138 / 1.231 / 1.26.
- Time-step diagnostic (4 worst cases): halving dt cuts the span's excess over its floor but it
  plateaus near 5–10%; the head at the complete tests is slightly worse than at its 584 tests.
- r2w: complete tests weighted towards large scales, w_m = (lam_1/lam_m)^s, s in {0.5, 1, 2}, 279-row
  compression; s is a development-tuned parameter of the test rule and will be fixed before held-out.
- r2w result: large-scale weighting hurts monotonically (s=0.5: 1.102/1.182; s=1: 1.424/1.309; s=2:
  8.39/6.17, gates 30/32). Dropped. Burgers rerun under Amendment 4: all gates 6/6 for span and
  span_rule; span_rule/span error 1.000 median and worst, time 1.30.
- r2n: small-scale weighting s in {-0.25, -0.5, -1}.
- r2n result: small-scale weighting also hurts monotonically (s=-0.25: 1.156/1.230; s=-0.5: 1.474/1.598;
  s=-1: 3.744/4.970). Uniform weighting (s=0) is the optimum; the remaining NS worst-case gap is not a
  test-weighting effect.
