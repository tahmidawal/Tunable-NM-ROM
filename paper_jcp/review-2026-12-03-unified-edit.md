**Overall verdict: the new result is supported, but the edit needs correction before submission.** The main problems are statistical wording, the mathematical interpretation of the test rule, missing qualification caveats, and older statements that now need narrower scope.

All **72 new numerical macros** reproduce from the supplied JSONs; those JSONs match the report assets and recorded hashes. No files were edited, no manuscript build or experiment was run, and no GPU or cluster jobs were launched.

1. **Error — the rule checks bank functions, not every function in their span.**  
   [02-method-additions.tex:140](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/02-method-additions.tex:140), and [03-analysis.tex:146](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/03-analysis.tex:146).

   “Every function of the span” is substantially stronger than `eq:rule`. Even an orthonormal bank can satisfy the columnwise 98% condition while having a completely invisible linear combination. For example, tests that miss the normalized sum of 64 orthonormal bank functions capture \(63/64=98.4375\%\) of **each** function but miss that sum entirely.

   **Suggested wording:** “We choose the smallest admissible test count that captures at least \(\eta\) of the squared norm of each retained bank function. This columnwise criterion is a heuristic; it does not guarantee uniform observation of the span.”

   `eq:seenbound` is a valid **upper** bound on the smallest singular value of \(W\Phi\). It supplies no positive lower bound, and it is not itself a bound on the full tested Jacobian \(W\mathcal J\Phi\). Replace “weakly observed whatever the solver does” with “weakly observed by the time-derivative contribution.”

2. **Error — the stated rounding rule differs from the implementation.**  
   [02-method-additions.tex:146](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/02-method-additions.tex:146).

   Navier–Stokes and Burgers 2D round to a **multiple of four**. They do not complete every equal-wavenumber shell. On Navier–Stokes, the reported \(M=35432\) stops within a shell; completing that shell would give \(35544\). Burgers 3D does use shell completion.

   **Suggested wording:** “The admissible counts are multiples of four for Navier–Stokes and Burgers 2D; Burgers 3D completes equal-eigenvalue shells.” Put that admissible set inside the minimum in `eq:rule`, and add “when such a count exists.”

3. **Error — several Burgers statements confuse median errors with medians of paired ratios.**  
   [05-burgers.tex:125](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/05-burgers.tex:125), particularly lines 125–129 and 139–140.

   | Statement | What the data actually show |
   |---|---|
   | Development median error “does not change” | It decreases from **0.148417% to 0.144113%**. The median **paired ratio** is 1.000. |
   | Held-out median error is 0.92 times the earlier median | **0.920770** is the median paired ratio. The ratio of medians is **0.932186**. |
   | Head median error is 11.5 / 16.9 times the span’s | These are median paired ratios. Ratios of median errors are **10.124 / 14.819**. |

   **Suggested wording:** “The median of the per-case error ratios is …”; for development, “The largest error remains unchanged, and the median paired error ratio is one, although two cases improve.”

   Also add “median paired” to the 1.05/1.03 statements in the abstract, introduction, summary table and conclusions. The detailed Navier–Stokes subsection correctly distinguishes the ratio of largest errors from individual-case ratios; preserve that distinction.

4. **Overstatement — numerical-check caveats have not followed the new results into the manuscript.**  
   [05-burgers.tex:136](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/05-burgers.tex:136), [02-method-additions.tex:32](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/02-method-additions.tex:32), and [appendices.tex:270](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/appendices.tex:270).

   The Burgers head results underlying 11.5/16.9 pass the recorded gates in **5/6 development cases and 4/8 held-out cases**. The latter fail second-tolerance stationarity. Reporting them without qualification conflicts with `03-analysis.tex:168`, which says failed runs are excluded.

   Moreover, the unified Burgers runs use the column-normalized stationarity criterion and the later round-off acceptance amendment; the method and checks table still describe the earlier Frobenius-normalized criterion.

   **Suggested wording:** “The observed head/span median paired ratios were …; the head failed the recorded numerical checks in one development case and four held-out cases. The initial-fit errors nevertheless demonstrate its poorer representation of these initial fields.”

   Separately, restrict the appendix’s claim of meeting **all four registered criteria** to Navier–Stokes and **Burgers 2D**. The Burgers 3D evidence records stationarity, not the complete two-tolerance/Jacobian/reference qualification used for that claim.

5. **Error — the harder-family limitation belongs to the chosen dealiased test space, not to every test available on the mesh.**  
   [04-navier-stokes.tex:180](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex:180) and [08-conclusions.tex:55](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/08-conclusions.tex:55).

   “All the tests the mesh admits” and especially “content that no test on that mesh sees” overstate the obstruction. The reports identify the **restricted dealiased Fourier test space**. Other mesh-resolved Fourier modes can see the omitted content.

   **Suggested wording:** “Within the chosen dealiased Fourier test space, the least-captured bank functions reach only 70% and 65%, so the 98% rule is unattainable.”

   The fallback and the explicit statement that the remaining head advantage has not been causally explained are otherwise appropriate.

6. **Overstatement — the harder-family improvement is not a test-count-only comparison.**  
   [04-navier-stokes.tex:184](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex:184); selection occurs in [build_numbers.py:536](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/build_numbers.py:536).

   The generator selects the lowest development median among several step/sweep settings. The reported new settings use **20 steps × 6 sweeps** at width 96 and **40 × 6** at width 128; the frozen span uses **10 × 3**. Row scaling and compression also change.

   **Suggested wording:** “Among the tested fallback-rule configurations, varying time-step count and nonlinear sweeps, the lowest development median errors were …, compared with … for the frozen benchmark span.”

   Keep “development” beside these numbers. These are not results under the original-family matched controls.

7. **Inconsistency — the promised measurement of truncation error is missing.**  
   [02-method-additions.tex:163](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/02-method-additions.tex:163) promises that §`sec:ns:rule` measures truncation’s effect, but [04-navier-stokes.tex:153](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex:153) supplies only the truncated result and the separate exact-compression identity.

   The missing comparison is available: exact versus truncated compression gives median paired ratios **1.039654 versus 1.039100**, and ratios of largest errors **1.121258 versus 1.131018**.

   **Suggested addition:** “Reducing the exact 2400-row representation to 279 rows changes the median paired ratio little, but raises the ratio of largest errors from 1.121 to 1.131. This approximation was selected on development data and has no a priori error bound.”

8. **Error — mesh statistics are described as exact equalities.**  
   [03a-mesh.tex:68](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/03a-mesh.tex:68) and [08-conclusions.tex:33](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/08-conclusions.tex:33).

   The residual sizes are **279, 274 and 272**, not “the same size.” The iteration counts are **62–64 per query**, with median 63. The per-case counts do remain identical across the three meshes. The reported error comparison is also between cohort medians.

   **Suggested wording:** “Across eight development cases, the median iteration count was 63 on each mesh, with identical per-case counts of 62–64. The compressed residual contained 279, 274 and 272 rows, and median errors differed by less than 1%.”

9. **Overstatement — the abstract loses essential timing boundaries.**  
   [main.tex:46](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/main.tex:46).

   The unrestricted mesh-independence claim does not apply to the **all-node Burgers implementation used to establish the new result**. Its evolution traverses the grid. The separately demonstrated mesh-independent Burgers timings concern off-mesh quadrature.

   The speedup sentence also drops the earlier abstract’s boundaries: **3.3–11.7× is online solve time**, and **25–54× is cylinder rollout time without field reconstruction**. With field output, the latter is 11–18×.

   **Suggested wording:** “With preassembled tensors or fixed quadrature, the online reduced solve avoids mesh traversal. Benchmark speedups are 3.3–11.7× for the harder Navier–Stokes online solve and 25–54× for cylinder rollout without field reconstruction.”

   The new complete-query paragraph in `07-cost.tex:83` is numerically consistent and correctly compares methods within the new run. Its development-only, original-initializer scope should remain explicit.

10. **Overstatement — Burgers 3D “at the same solve time” is too strong and names the wrong timing scope.**  
    [05-burgers.tex:134](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/05-burgers.tex:134).

    These are warm **full queries including projection and decoding**, with ratios 1.004 and 1.006. The confirmation report explicitly says repetitions were not retained and arms were timed in fixed order.

    **Suggested wording:** “Descriptive warm-query timings were approximately equal; both arms used all-node advection. These measurements do not establish production timing equivalence.”

11. **Overstatement — the causal conclusion is broader than the experiment.**  
    [01-introduction.tex:98](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/01-introduction.tex:98), [04-navier-stokes.tex:175](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex:175), and `08-conclusions.tex:29`.

    The test sweep strongly supports insufficient testing as the main explanation for the **large original-family deficit**. “The difference … is caused by the tests” and “a property of the tests and not of the span” imply an exclusive, broader conclusion. The observed phenomenon depends on their interaction, and a smaller difference remains.

    **Suggested wording:** “On the original family, increasing the test space largely removes the span’s accuracy deficit, supporting insufficient observation of the span as the explanation for the earlier large gap.”

    At `04-navier-stokes.tex:138`, change “changes neither further” to “changes neither materially”: the recorded values are close, not identical.

12. **Error — the negative blend statement again substitutes one statistic for another.**  
    [appendices.tex:286](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/appendices.tex:286).

    “No setting … had a lower median error” is literally false: Navier–Stokes `Aw_0.1` has an absolute median error about **0.074% lower** than the head, while its median paired ratio is slightly above one. The generator checks the paired statistic, not absolute medians.

    **Suggested wording:** “No tested family had qualifying interior settings on both problems. The registered selection chose the head endpoint on Navier–Stokes and the span endpoint on Burgers.”

    Add that the selected Burgers endpoint formulations subsequently failed stationarity checks in **one or two of eight held-out cases**. That is a substantive part of the first report’s negative result.

13. **Inconsistency — the narrower-width results use a different compression variant.**  
    [appendices.tex:295](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/appendices.tex:295).

    The width sweep uses row-scaled, per-query exact compression, whereas the final model uses unweighted, offline truncated compression. “Narrower prefixes … are cheaper” should be scoped to that sweep: width 56 takes 1.68× head time there, versus 1.32× for the final full-width model.

    **Suggested wording:** “In a separate width sweep using exact compression and the original row scaling, narrower prefixes reduced solve time relative to that sweep’s full-width configuration, while increasing error.”

14. **Inconsistency — several retained passages need qualification or a forward reference.**

    | Location | Needed revision |
    |---|---|
    | [04-navier-stokes.tex:103](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex:103) | “We did not test a span from which weakly observed directions had been removed” now conflicts with the appendix. Say “These single-step diagnostics did not test removal; subsequent restricted-correction experiments are reported in Appendix …”. |
    | [07-cost.tex:67](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/07-cost.tex:67) | Replace “The span … is slower and less accurate than every head configuration” with “The original 584-test span …”. |
    | [imp-benchmarks.tex:390](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/imp-benchmarks.tex:390) | “Head … preferable … on both Navier–Stokes families” needs “under these benchmark settings,” followed by a reference to the new original-family result. Amend its source, not the generated file. |
    | [02-method-additions.tex:94](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/02-method-additions.tex:94) | “We use the span only … with no head” must be restricted to the width/test study, excluding the new head comparison. |
    | [04-navier-stokes.tex:194](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex:194) | “One solution family” no longer describes the entire section. Start “The original-family matched comparison …”; qualify the learned-constraint benefit by the original test count. |
    | [build_numbers.py:570](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/build_numbers.py:570) | Scope the summary’s head advantage to the original matched tests. Change “Can one … serve every problem?” to “Where does the bank-rule span suffice?” and identify paired medians. |

    The appendix’s cohort description also needs the new cohorts: its current Navier–Stokes description gives only 16 development and 32 earlier held-out cases.

15. **Style — the abstract is accessible but padded and insufficiently precise.**  
    [main.tex:40](/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/main.tex:40).

    Defining *bank* and *head* helps. The elementary opening, three question-and-answer transitions, repeated “we call,” and closing “we report this limit” make it read like an explanatory pitch. “Seen” and “width” remain unexplained, while the offline compression central to feasibility is absent.

    Useful replacements:

    - “After offline training, each new query determines the coefficients from the governing equations without reference solution data.”
    - “The test rule captures at least 98% of each bank function’s squared norm.”
    - “Offline residual compression keeps the Navier–Stokes solve small.”
    - “With the threshold and compression tolerance fixed on development data, the number of retained bank functions controls model size.”

    The title is **not a strict contradiction**, since nonlinear heads remain central to the comparisons and harder-family result. It does understate the new linear-span contribution. An optional broader title is: *Learned-bank reduced-order models: trial spaces, residual tests and computational cost.*

The mathematics otherwise checks out: `eq:seen` is the projection-energy fraction for nonzero bank functions and real mass-orthonormal tests; `eq:seenbound` follows by testing the minimum singular-value characterization on a coordinate vector. The rank count is correct for the stated unforced quadratic residual:
\[
2R'+\frac{R'(R'+1)}2+3R'=2400\qquad(R'=64).
\]
Exact orthogonal compression preserves the residual norm, \(J^\mathsf Tr\), and \(J^\mathsf TJ\), hence the corresponding LM steps in exact arithmetic. Those identities do **not** extend to the 279-row truncation.