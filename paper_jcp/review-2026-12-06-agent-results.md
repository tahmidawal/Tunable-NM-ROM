The new result macros agree with the supplied reports. The main problems are qualification, scope, and a few misleading statistical descriptions, ranked below.

1. **High — Unqualified E3 head timings become firm conclusions.**  
   **Locations:** conclusions, summary table and its generator, §7 “Limits.”  
   **Quotes:** “makes a query with the head more than ten times slower”; “head 464–472 ms”; “§…does [validate the timing comparison].”  
   The arithmetic assertion supports the observed difference, but cannot override failed timing-stability checks. The supplied report also provides no component timing establishing that the fit “dominates.”  
   **Replace with:** “Observed head median query times were `\numCostHoHeadMs` ms, but failed the timing-stability check; their timing comparisons are descriptive. The held-out study validates the test-rule span’s comparison with the matched same-mesh solver.” Replace “a faster implementation…is needed before…compared” with “Stable timings are needed to qualify the head’s complete-query comparison.”

2. **High — Conclusions treat an unmatched coarse solver as an equal-accuracy counterexample.**  
   **Locations:** conclusions, including “complete-query comparison…favours” and “not faster than the coarse-mesh solver chosen on development cases.”  
   The frozen comparator fails held-out accuracy matching. The held-out-selected comparator supports a descriptive advantage for the span. §7 itself largely preserves this distinction.  
   **Replace with:** “The frozen coarse-mesh comparator is slightly faster but fails held-out accuracy matching. A comparator selected to match accuracy on held-out cases takes `\numCostHoAnyRatio` times as long; this comparison is descriptive.” Explicitly label the earlier head/POD/coarse-solver conclusions as development results with the original fit.

3. **High — E1 headline claims omit the matching statistic and eligible-setting restriction.**  
   **Locations:** abstract, introduction, conclusions, summary table/generator, benchmark sentence/importer.  
   **Quote:** “on the same held-out cases with errors compared at every 0.01, the speedup is `\numHoatAll`.”  
   This is **worst-case-error matching**, covering 48 table rows; six ten-step rows cannot enter that range. Median matching gives 0.3–2.2, including slowdowns.  
   **Replace with:** “For settings returning fields every 0.01, worst-case-error-matched speedups are `\numHoatAll`; median-error-matched ratios are `\numHoatAllMed`, so the head is not uniformly faster.” In §4.3, retain the separate ten-step range and identify it explicitly as worst-case matched at every 0.02.

4. **Medium — E3’s aggregate speed ratio is presented as a per-case ratio.**  
   **Location:** §7 held-out results.  
   **Quote:** “`\numCostHoSameMeshRatio` times faster, in every case.”  
   The 1.93 is the ratio of cohort median runtimes; individual ratios vary.  
   **Replace with:** “The ratio of cohort median runtimes is `\numCostHoSameMeshRatio`; the span is faster on every held-out case.”

5. **Medium — E1 does not reproduce the published timing range under an identical seed protocol.**  
   **Location:** §4.3, with implications for introduction wording.  
   **Quote:** “which reproduces the published range.”  
   Current output-time speedups are 3.3–12.3, versus published 3.3–11.7. Accuracy uses three model seeds, but current timings use seed 0; published timings used seed-specific measurements passing the gates.  
   **Replace with:** “Output-time errors reproduce the published evaluations. Current output-time speedups are `\numHoatOut`; accuracy uses all three model seeds, while each timing comparison uses the seed-0 head and its comparator on the same GPU.”

6. **Medium — E2 needs precise time, statistic, and comparison scope.**  
   **Location:** §4.3 new-head paragraph.  
   **Quotes:** “Over all 21 times”; “times the error…in the median”; “the span is the more accurate”; “takes…times the time.”  
   Errors exclude the initial frame; ratios are paired medians, not ratios of median errors. The runtime macros select **output-returning calls**, not dense-returning calls. Evidence is at one mesh and training seed, with differing numerical settings.  
   **Replace with:** “At \(64^3\), for one training seed and the selected numerical settings, median per-case new-head/comparator error ratios over the 20 evolved sampled times are… . The selected span configurations have lower paired-median and largest errors; this comparison does not isolate the trial representation. For calls returning the six output fields, runtime ratios are… .” Label the summary table’s earlier comparator explicitly as the **frozen head**.

7. **Medium — Completed work remains listed as open; development-only wording survives.**  
   **Locations:** conclusions “Open questions”; §7 “Limits.”  
   **Quotes:** “A head trained on the bank built from every 0.01, and held-out timings at all meshes…”; “The measurements use development cases.”  
   **Replace with:** “Further training seeds and meshes would test the dense-bank-head findings; held-out dense-bank-span timing remains open.” Qualify the second sentence as “The earlier measurements in §§…use development cases.” E1 samples every 0.01/0.02; it does not establish continuous-time error or necessarily score every internal solver step.

8. **Medium — Nonlinear parameterization does not establish a smooth manifold.**  
   **Location:** method sentence and importer.  
   **Quote:** “itself a nonlinear manifold, the union of the shifted spans.”  
   A union of translated spans need not be a smooth manifold; nonlinear reduced equations are a separate property.  
   **Replace with:** “At fixed frame shift the trial space is linear in its coefficients. Treating the shift as an unknown gives a nonlinear parameterization of the translated-span trial set. Navier–Stokes advection also makes the reduced equations nonlinear.”

9. **Lower — Build guards and rounded bounds need tightening.**  
   **Location:** `build_numbers.py`; reproduction-control prose.  
   **Quote:** `m["HoatCases"] = "128"`.  
   This is hard-coded, not derived or asserted. Assert cohort sizes, seed/mesh coverage, ladder size, scoring-time exclusions, E3 head timing failures, and the frozen coarse comparator’s accuracy failure explicitly. `not af["qualified"]` alone does not establish that last failure. Also replace “within” rounded control bounds with “approximately”: E1’s actual minimum is −1.377%, outside “−1%,” and E3’s ratios extend beyond the rounded 0.93–0.98 endpoints.