**The held-out “NOT met” verdict stands. Keeping both variants is a defensible recommendation, but several supporting claims need correction.**

I independently recomputed all 103 aggregate rows from the 44 retained production summaries. Their numerical values and gate counts match the implemented aggregation rule; the saved knob selection also reproduces. The report’s copied JSON inputs match the lane’s inputs.

The controls are real and pass:

- NS development reproduction: **7.059136** versus **7.059036** published; worst per-case discrepancy **0.033741%**.
- NS held-out reproduction: **6.361716**; independently checking both arms case by case gives a worst relative discrepancy below **4.5×10⁻¹²**.
- Burgers reproduction: **0.391844646%** versus **0.391845%** published.
- All requested identity pairs are populated and within bounds: **704/108 development checks** and **192/40 held-out checks**, for NS/Burgers respectively. These use actual rollouts, with nonzero solver iterations.

The retained history supports the claimed ordering: protocol `838d110f8` → amendments/development → selection and held-out configurations `488a579ab` → held-out results `1161574ff`. Every held-out summary records `488a579ab` as its source. I found no retained held-out rerun or subsequent retuning.

1. **Error — the concluding “identical initial field” claim is false for Burgers.**  
   [Report:285](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-01-unified-head-span-model.md:285) claims large advantages under identical initial fields. With the common head-fit start, Burgers’ median span/head maximum-error ratio is essentially **1.000** on both cohorts. The development errors are **1.503% for both**; held-out medians are **0.990% for both**. The large Burgers advantage concerns the span with its **own projection start**, as the tables correctly show. This supports the native-method recommendation, but does not establish a large matched-initial-field advantage.

2. **Error — C is not qualified across the whole NS knob range.**  
   [Report:137](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-01-unified-head-span-model.md:137) says A, Aw and C remain numerically qualified throughout. Its own [C table:134](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-01-unified-head-span-model.md:134) gives **28/32** gate passes at C₄₈. That sentence directly contradicts the data.

3. **Overstatement — universal stability and monotonicity are unestablished.**  
   [Report:8](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-01-unified-head-span-model.md:8) and [report:285](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-01-unified-head-span-model.md:285) describe every family as stable and monotonic. There are small nonmonotonic changes in aggregate errors, and substantial solver qualification failures at some settings. More fundamentally, short trajectory comparisons do not establish perturbation stability or long-time stability. “Broadly interpolates in accuracy over the tested grid” would be supported; the stronger wording is not.

4. **Error — Burgers development “S1–S4” is actually a partial-S4 screen.**  
   [analyze.py:67](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/analysis/analyze.py:67) explicitly ignores missing secondary-tolerance stationarity when summarizing development. Consequently, Burgers A₀, Aw₀ and C₅₁₂ receive “yes” without evidence for that part of S4. [Amendment 2:22](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/AMENDMENT-2.md:22) discloses this limitation, but the table labels remain inaccurate. Burgers B’s missing FD checks likewise establish **missing qualification**, rather than a demonstrated Jacobian defect. This does not invalidate opening held-out: NS already supplies qualifying development settings.

5. **Missing — distinguish prospective repairs from a post-development gate relaxation.**

   - [Amendment 1:3](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/AMENDMENT-1.md:3) followed a failed local smoke control, before production Burgers runs. The stationarity repair is justified and makes the control meaningful.
   - [Amendment 2:20](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/AMENDMENT-2.md:20) followed development data. Rerunning NS after timing repairs is appropriate; retaining Burgers with incomplete qualification requires the labeling correction above.
   - [Amendment 3:10](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/AMENDMENT-3.md:10) **relaxes initializer qualification after observing development failures**. Its multistart agreement and small tolerance gaps make it defensible, and it precedes held-out. Nevertheless, it changes S4’s operational definition. The experiment is not wholly unchanged preregistration.

   S1–S3 thresholds, grids and cohorts remained unchanged. None of these amendments reverses the negative held-out verdict.

6. **Missing — the automatic held-out NS reproduction control omits the registered per-case requirement.**  
   [analyze.py:213](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/analysis/analyze.py:213) checks only the median, whereas [PROTOCOL.md:76](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/PROTOCOL.md:76) also requires per-case agreement. My independent comparison passes that omitted check comfortably. Thus the control conclusion is correct, but the automated certificate is incomplete.

7. **Overstatement — the negative result needs an implementation-and-grid scope.**  
   [Report:202](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-01-unified-head-span-model.md:202) answers the narrower-span question categorically, although C₂₅₆ passes gates on **0/6** development cases. This establishes failure of the tested solver/configuration, not an impossibility for the model class. The comparison with plain R256 also changes the test count, so “the head part buys little” lacks a matched control.

   The supported conclusion is: **no tested interior setting qualified on both problems**. Six Burgers development cases, eight lane-held-out cases, frozen checkpoints, short horizons and previously published cohorts do not support a broader no-go claim.

8. **Missing — retain enough detail to audit the decisive secondary solve.**  
   The primary C₅₁₂ failure is correctly identified: Burgers case 6 has `tighter_all_steps_stationary=false`, while its primary solve passes. Its [raw summary:1933](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/runs/burgers-heldout-6/output/summary.json:1933) gives a field gap of **3.014×10⁻⁹**, below the **10⁻⁶** bound. However, the summary retains only a secondary-stationarity Boolean, without the failed step, attained stationarity or termination reason. A referee would reasonably request those diagnostics. This is a formal qualification failure despite excellent trajectory agreement.

9. **Missing — timing is fairly paired, but its scope needs precision.**  
   Same-job pairing and GPU burns are present, repairing the original cross-GPU comparison. However, [burgers/unified_burgers.py:275](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/burgers/unified_burgers.py:275) constructs initial corrections—and B’s initial basis—before the clock starts at line 303. These are rollout-kernel timings from prepared initial states, not complete-query costs. Only one warm measurement per arm/case is retained. Also, [report:204](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-01-unified-head-span-model.md:204) calls Burgers A at μ≥0.3 “fast”, although its reported ratios remain **1.96–2.87**, exceeding S3’s 1.5 limit.

10. **Nit — roundoff differences are counted as wins.**  
    [analyze.py:143](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/analysis/analyze.py:143) uses strict floating-point inequalities. Consequently, [report:90](/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-01-unified-head-span-model.md:90) reports **19/32 wins** for the head-limit arm despite its verified identity with the head. These should be numerical ties.

**Overall verdict:** the report’s central conclusions stand with narrower wording. All selected families fail held-out S4 on Burgers—A and Aw pass 6/8 cases; C passes 7/8—while NS passes. Endpoint-only selection fairly describes a relabelled per-problem choice, and retaining both native variants is reasonable. Interior settings or a shared knob value were **not** requirements of the original success bar; they should remain supplemental interpretation. The data do not establish general impossibility, universal stability, or a large Burgers advantage under identical initial fields.

No files were changed and no jobs were run.