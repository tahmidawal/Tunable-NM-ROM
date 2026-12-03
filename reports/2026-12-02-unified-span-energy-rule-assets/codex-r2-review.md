**Overall: the supplied results support a qualified held-out pass.** The arithmetic matches the registered thresholds, but the verdict script does not fully enforce every claimed safeguard. No supplied evidence demonstrates that these gaps changed the reported outcome.

| Problem | Median paired error ratio | Worst-error ratio | Median paired time ratio | Gates |
|---|---:|---:|---:|---:|
| NS | 1.050895 | 1.080499 | 1.339378 | 32/32 |
| Burgers | 0.920770 | 0.914709 | 1.298698 | 8/8 |

These match [r2_verdict.json:2](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_verdict.json:2).

1. **Compression: sound construction; the final truncation is approximate.**

   For the documented polynomial residual, `[A | λA | sym(T) | Dd]` spans every residual and Jacobian column. An orthonormal basis containing that range preserves residual norms, Jacobian column norms, normal equations, and therefore LM steps. `offline_basis` correctly removes viscosity dependence by retaining `λA` separately. Its “exactness” remains subject to floating-point arithmetic and the `1e-13` rank cutoff. See [compress.py:39](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/ns/compress.py:39).

   Truncation accuracy **was measured on development cases**: the driver records truncated-versus-exact field differences when the exact arm runs, and the aggregates report both arms’ solution errors. However, `1e-6` is an importance-weighted singular-value cutoff—not a guaranteed relative residual, Jacobian, or solution-error bound. See [span_r2c.py:19](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/ns/span_r2c.py:19), [span_r2c.py:169](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/ns/span_r2c.py:169).

   **Overstatement:** the report’s equation minimizes the full tested residual, whereas the final NS implementation minimizes its truncated projection. That approximation should appear in the mathematical model. [Report:14](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-02-unified-span-energy-rule.md:14).

2. **Bug — NS accuracy and timing come from different solver invocations without an enforced equivalence gate.**

   Errors come from the host rollout; times come from compiled rollouts. The driver records `fast_host_gap`, but the verdict never checks it. A compiled solve could therefore be stationary yet disagree with the host trajectory and still pass. See [span_r2c.py:130](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/ns/span_r2c.py:130), [span_r2c.py:163](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/ns/span_r2c.py:163), [r2_verdict.py:13](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_verdict.py:13).

   The compiled solver implements the documented LM rules, and the earlier development control reports a maximum host/compiled field gap of approximately `4.9e-15`. That supports empirical equivalence; the host implementation itself was outside the permitted reads, so exact implementation equivalence cannot be established here. [r2_aggregates.json:88](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_aggregates.json:88).

   The visible timing structure is fair for **warm compiled rollout time**: both arms receive an untimed warm-up, five repetitions, burn calls, synchronization, and retained timing arrays. Excluding query-independent compression is legitimate for a fixed-bank online comparison. Initial fitting and reconstruction are also outside this timing, so it is not end-to-end query latency. [span_r2c.py:156](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/ns/span_r2c.py:156).

3. **Bugs / risks — the verdict applies the threshold formulas correctly, but does not enforce the complete registration exactly.**

   S1 is the median paired ratio; S2 is the ratio of maximum errors; S3 is the median paired time ratio. Both problems and final counts of 32 and 8 are required. Those calculations are correct. [r2_verdict.py:27](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_verdict.py:27).

   Remaining gaps:

   - **Bug:** cohort completeness is checked by count, without validating seeds, unique case identities, or `complete` flags. Burgers additionally reads only `cases[0]` from each file. Duplicate or incorrect cohorts could satisfy the counts. [r2_verdict.py:8](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_verdict.py:8), [r2_verdict.py:17](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_verdict.py:17).
   - **Bug:** a missing NS Jacobian-action result passes because its default is zero. [r2_verdict.py:13](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_verdict.py:13).
   - **Risk:** comparators are hard-coded. This matches `FROZEN-R2`, but does not implement `criteria.json`’s selection of the native variant with lower held-out median error. Burgers aggregates support its comparator choice; fresh-cohort NS native-span evidence is absent here. [criteria.json:6](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/configs/criteria.json:6).
   - **Risk:** Burgers’ variable named `fit` checks only `reference_ok`; there is no separate initial-fit gate. Native-span initialization may make an optimization-fit gate unnecessary, but that exemption is not explicit. [r2_verdict.py:23](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_verdict.py:23).

4. **Ordering: consistent with a precommitted freeze, with a provenance limit.**

   The log places freeze commit `5a057d43a` at **19:52:13**, development-only probes at **19:55:58**, and held-out results at **20:04:10**. Both requested `COMMIT.txt` files contain the full freeze SHA.

   Thus, no ordering violation is visible. However, commit subjects and run stamps alone do not prove the exact committed contents of the verdict script/configs or actual job start times. Those stronger checks require evidence outside the permitted reads.

5. **Interpretation: development failure does not invalidate this held-out pass.**

   The registered success cohort is held-out only, and the development admission rule is NS-positive **or** Burgers-positive. Burgers qualified, so the NS development ratio of `1.131` did not itself prohibit the fresh test. [criteria.json:5](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/configs/criteria.json:5), [criteria.json:16](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/configs/criteria.json:16).

   The defensible claim is: **this frozen configuration met the stated thresholds on these fresh cohorts**, while missing NS S2 on development. Neither result establishes a population worst-case guarantee. Also, S2’s `1.080` is a ratio of cohort maxima—not proof that every paired case ratio is below `1.10`.

   **Overstatement:** “the span … cannot beat the head” does not follow from the head being near the span’s approximation floor. That proximity limits possible improvement; it does not prohibit it. [Report:133](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-02-unified-span-energy-rule.md:133).

6. **Report reconciliation: numeric tables match; several prose claims need qualification.**

   All **45 numeric table rows** match the supplied aggregates at displayed precision. The headline ratios, absolute medians, and budget also match.

   - **Overstatement:** “after which every gate passed” is too broad: the amended Burgers development head still has **4/6** passing cases. The compared span arms have 6/6. [Report:126](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-02-unified-span-energy-rule.md:126), [r2_aggregates.json:375](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/analysis/r2_aggregates.json:375).
   - **Risk / overstatement:** the new Burgers collision assertion shown in the diff checks development and earlier held-out cases, without an explicit training-case comparison there. The stronger assertion about both drivers checking training disjointness is not established. `burgers/unified_burgers.py:175–177` in the supplied diff; [FROZEN-R2.md:15](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/FROZEN-R2.md:15).
   - **Nit:** the registered NS rule chooses the smallest **multiple of four**; the report omits that restriction. “Complete tests” also mislabels weighting performed on the `M_rule` prefix. [Report:14](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-02-unified-span-energy-rule.md:14), [report:91](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-02-unified-span-energy-rule.md:91).

The audit remained read-only; no jobs or git writes were performed.