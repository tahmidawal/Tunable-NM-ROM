# Confirmation experiments for the round-2 model — registered 2026-12-03 before any run

The frozen round-2 model (FROZEN-R2.md) is NOT changed by any of these. User request 2026-12-03: run
items 1–7 of the follow-up list and report the results.

1. **NS comparator on the fresh cohort.** Seed 2026120201 (32 cases, already opened once for the frozen
   model): add the paper's span at 584 tests. Re-runs head and frozen span in the same jobs (same
   numbers expected; identity reported). Reported: which native variant is better on this cohort.
2. **Threshold sensitivity (development only).** Energy threshold 0.95, 0.97, 0.98, 0.99, 0.995.
   NS: 32 dev cases, M from the rule, 1e-6 offline compression. Burgers: 6 dev cases,
   M = 24788 / 26968 / 28308 / 29976 / 32264 (`analysis/burgers_m_rule_sweep.json`). Reported: M,
   error and time ratios per threshold. Claim allowed only if the ratios vary little across thresholds.
3. **Second fresh NS cohort.** Seed 2026120301 (never used; checked), 64 cases, frozen model, head at
   584, paper span at 584. Reported: the S1–S4 numbers and the full distribution of per-case ratios
   (median, 90th percentile, max). This is a confirmation of the frozen model, run once.
4.–7. (harder NS family, mesh dependence, complete-query cost, cylinder / 3D Burgers) are registered
   separately once their code paths are identified.

## Item 6 — complete-query cost (registered 2026-12-03 before the run)

The paper's §7 harness (`cost/`, copied from `2026-11-18-jcp-paired-cost`, config `three_head_dev16.json`
of run p04, unchanged comparators: 90 classical spectral configurations, 9 POD heads, 4 POD spans) with
one more target, `span_rule_c`: the frozen round-2 span (energy rule 0.98, offline truncated compression
1e-6) inside the same complete query (input transfer, frame, projection, LM steps, six outputs, output
transfer). The energy-rule operator build and compression are offline setup, charged like operator
assembly. Same development cohort (seed 202609202, 16 cases), L40S like p04. New arm has no admitted
reference state, so it is gated on solver validity and reference refinement only. Reported: its matched
comparators and time ratios exactly as §7 reports them for the heads.
