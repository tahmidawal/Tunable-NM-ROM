The aggregation formulas look correct. The main issues are claim scope, timing, and controls—not a demonstrated frame-index error.

1. **Timing and accuracy measure different calls.**  
   `hard_dense.py:200` computes errors with 21 frames; `hard_dense.py:202–209` times “**the standard six output frames**,” using a separate head wrapper too. These timings can describe the six-frame benchmark, but do not establish the cost of the reported dense trajectory. They also violate the repository’s same-invocation requirement.  
   **Fix:** compute accuracy from the timed invocation’s outputs. Report six-frame and 21-frame costs separately, explicitly labeled.

2. **The proposed conclusion exceeds the sampled measure and does not isolate the cause.**  
   `DENSE-PROTOCOL.md:86–88`: “**more accurate … over the whole trajectory on this family**.” C tests maxima at 20 sampled times, not the continuous trajectory. Comparing the dense-bank span with the frozen old-bank head is a valid system comparison—the protocol acknowledges this—but cannot establish superiority of span solving over a trained head. Steps, test counts, and compression also differ or are insufficiently disclosed: `hard_dense.py:69–70,177–179,196–200`.  
   **Fix:** claim lower sampled peak-error statistics against this specific frozen head. Publish each arm’s steps, test count and compression settings; use a retrained dense-bank head and matched numerical settings for a method comparison. The `<= 1` criterion technically permits equality, so it guarantees “no worse,” not strictly “more accurate.”

3. **The report obscures the post hoc endpoint change.**  
   `2026-12-05-harder-ns-dense-bank.md:3`: “**protocol … registered before the runs**”; lines 27 and 61 present the all-times analysis without marking it exploratory. Yet `DENSE-PROTOCOL.md:69` explicitly says “**introduced after job A**.” The glossary at report line 108 also says “**no held-out cases unless the bar is met**,” contradicting Amendment 2’s C run.  
   **Fix:** label A/B all-times results exploratory and C a separately registered confirmation attempt. Update the introduction and glossary in generator lines 61–66 and 200. The amendment itself transparently discloses the change; no concealed threshold alteration is evident from the supplied text.

4. **“Best fit” is conditional on a prescribed translation.**  
   `hard_dense.py:55–56`: “`c = SR.grid_centroid(t)`” followed by projection with `Gj @ Gj.T`. This is the orthogonal projection at the reference’s chosen centre, assuming orthonormality and norm-preserving shifts. The solver also evolves translation, so it is not necessarily the closest point over all translated bank fields, as the report’s glossary claims at line 104.  
   **Fix:** call it “projection error after reference-centroid alignment,” or minimize over translation too. Job A establishes the registered representation deficit; it does not by itself establish the full mechanism in protocol lines 18–19, particularly that training “protected” the head.

5. **The bar uses an unregistered setting selector.**  
   `2026-12-05-harder-ns-dense-bank.py:125`: “`best = min(... key=lambda k: np.median(evolved(R[k])))`”. This selects by absolute median error, then tests paired-median, largest-error and timing ratios. A different setting could satisfy all three while the selected one fails.  
   **Fix:** show pass/fail for each registered setting and state the selection policy, including whether both ranks must use one common setting. **The current miss remains correct:** neither listed setting passes either rank’s complete bar.

6. **Bank-control claims are stronger than their enforcement.**  
   `hard_dense.py:149` records “`min_cosine`” and “`eigen_ratio_max`,” but never asserts the protocol’s thresholds; generator lines 111–113 unconditionally say “**reproduces the stored bank**.” The printed B values pass, so this is not evidence that B failed. Separately, `hard_dense.py:160–161` checks only eigenvalues for C; generator line 160 describes the rebuilt bank as matching B. Equal eigenvalues do not establish equal spatial subspaces.  
   **Fix:** gate B on both registered tolerances. Preserve/load B’s bank directly, or compare the rebuilt rank prefixes against it; otherwise describe C’s check specifically as a spectrum match.

7. **Fresh mode records a reproduction check that never happened.**  
   `hard_dense.py:112`: “`rep['reproduction_gap_max'] = 0.0`”. Fresh references have no stored-reference comparison. The recorded `fresh_checked_against` also omits the sealed cohort added at line 108.  
   **Fix:** record reproduction as not applicable and save the complete seed/count list actually checked.

Checks that look sound: the 20/40-step span output indices align with the 21 reference frames; POD uses every requested frame and applies centring per frame; the coincidence comparison correctly checks whole parameter vectors. The five-time maxima, 20-post-initial-time maxima, paired medians, Job A reading rule and C thresholds are implemented as written. Add divisibility and horizon assertions for the head. Actual frozen settings, f64, centring-helper equivalence, and timing burn-in cannot be fully verified from the omitted configs/helpers.
