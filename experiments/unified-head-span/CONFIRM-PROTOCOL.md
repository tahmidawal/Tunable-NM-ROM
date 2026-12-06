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

## Item 4 — harder NS family (registered 2026-12-03 before the run)

Code: the benchmark lane's `ns3d-hard` (copied, `hard/`), its per-mesh POD bank `bank128_s0b`, heads
`rdev_s0_64`, frozen settings `frozen_rank/frozen_64.json`, and its alias-free padded operator builder.
Development cohort `genB_dev` (seed 2026111112, 64 cases, references already on the cluster); the sealed
test cohort 2026111113 is asserted unused; the paper's fresh cohort (2026111151) is NOT used (already
opened). Mesh 64^3, ranks 96 and 128. Arms: the paper's frozen head and frozen span for each rank, and the
energy-rule span (98% rule; registered fallback if unreachable inside the complete dealiased test space:
98% of each column's capturable energy), unweighted residual, offline truncated compression 1e-6, the
benchmark's fixed damped Gauss–Newton sweeps at steps {10, 20, 40} x sweeps {3, 6}. Errors and timing as
the benchmark (max over five evolved frames; warm full calls, interleaved medians on 8 timing cases).
The bank is re-orthonormalised (QR, same subspace) where its stored orthonormality is above 1e-10.
Success is judged per rank on development as for the original family (median and worst ratios to the
frozen head within 1.10, time within 1.5). A held-out run on a NEW seed follows only if development
passes, with settings frozen first.

## Item 7 — cylinder and Burgers 3D (registered 2026-12-03 before the run)

Cylinder: not run. The paper's cylinder ROM is already the span of its bank solved by Galerkin projection
(no tests), on a non-periodic channel; the test-count rule has nothing to act on. Reported as such.

Burgers 3D: the paper's model M2 (R'=512), mesh 65^3, validation cohort seed 923801 (development; the
held-out 923901 and training 923701 seeds are asserted unused), first 9 cases. Both arms use the span with
the 'exact' rule (reference upwind advection at every node, 3D DST; no tensor): at the paper's
M = complete_M(65, 2048) tests and at the shell-completed energy-rule M (98%). Reported: M, capture,
errors (worst incl. t=0 and evolved), solver terminations and relative time. No held-out run unless the
rule arm is at least as accurate as the paper-M arm on development.

**Item 5 correction (2026-12-03, after the first 128^3 run):** reusing the 64^3 head at other meshes needs
its output scaled by (n/64)^{3/2}, because the bank columns are scaled by n^{-3/2}; without it the head's
initial fit was 34% off at 128^3 (job 7830033, kept as `runs/c5-ns-mesh128`, head arm invalid, span arms
unaffected). Rerun at 96^3 and 128^3 as `c5b-*` with the scaled head output; 64^3 is unaffected.

**Item 7 held-out (registered 2026-12-03 after development, before the run):** development showed the rule
arm at least as accurate as the paper-M arm (worst 0.859x, median 1.000x, all steps stationary), so the
protocol allows one held-out run: fresh seed 2026120302 (never used; checked), 8 cases, same arms and
settings, run once.

**Item 4 status:** width 96 on development misses the bar (median about 2x the head); per protocol no
held-out run for the harder family. Width 128 reran on an H200 after an A100 out-of-memory failure.
