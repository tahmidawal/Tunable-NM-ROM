The new **measured-value macros match the supplied JSON**, including rounding. The main problems are interpretation and scope, rather than transcription.

1. **High — the cause of the output-time gap has not been established.**  
   **Locations:** introduction; §4.3; conclusions.  
   **Quotes:** “The cause is the bank”; “before the cause was found”; “which favoured the head.”  
   The evidence identifies poor intermediate-time representation and a reversal under the sampled-trajectory metric. It does not isolate why the head beats the span at output times: the rebuilt-bank comparison changes several settings and still misses the output-time acceptance bar.  
   **Replace with:** “The six-time bank represents intermediate states poorly. Including those states removes the frozen head’s advantage in maximum sampled-trajectory error, but does not establish the cause of its advantage at the output times.”

2. **High — the headline comparisons imply a reduction between unlike experiments.**  
   **Locations:** abstract, introduction, conclusions, summary table, benchmark sentence.  
   **Quote:** “with errors at every 0.01 the speedup is smaller.”  
   The supported within-run reduction is **5.9–9.6× → 3.1–5.0×**, not **3.3–11.7× → 3.1–5.0×**. The latter changes cohort, seeds, meshes, configurations, ladder and output accounting. §4.3 acknowledges most differences but omits the published 450-entry ladder.  
   **Replace with:** “In a separate comparison on 32 development cases at \(64^3\), using seed-0 models and an 80-entry ladder, the same tested heads achieve 5.9–9.6× at output times and 3.1–5.0× over the sampled trajectory. This does not re-estimate the published held-out, three-seed range obtained with a 450-entry ladder.”  
   Use the existing `AllSpeed*` macros for the new values.

3. **Medium — the ranges pool configurations with different roles.**  
   **Locations:** §4.3 speed paragraph; `build_numbers.py` arm filters.  
   **Quotes:** “seed-0 heads whose step counts give all 21 frames”; “The span … is … times faster.”  
   The head range includes `r96_head`, `r128_head` and `r128_head_fast`; the span range includes both widths at both 20 and 40 steps. Only the 40-step span settings received the stated held-out confirmation. These are configuration ranges, not one selected head versus one validated span.  
   **Replace with:** “These ranges cover the three listed head configurations, including the fast variant, and four dense-bank span configurations; the held-out accuracy confirmation concerns the 40-step spans.”  
   Replace substring/count checks with explicit arm IDs and configuration assertions.

4. **Medium — equality of maxima does not establish time-independent error.**  
   **Locations:** §4.3; conclusions.  
   **Quotes:** “removes the variation … in time”; “its error does not depend on whether the time is an output time”; “every model was several times less accurate.”  
   Projection errors still vary. The width-128, 20-step span’s median changes from 0.246% to 0.248%; old-bank spans’ median maxima increase by roughly twofold, not severalfold.  
   **Replace with:** “The dense bank reduces the early intermediate-time projection-error peaks. For the four tested span configurations, the worst-case error maxima and matched solver configurations coincide under both sampling grids.”  
   In the conclusions, replace “every model” with a statement specifically about the frozen heads’ median maximum errors.

5. **Medium — “slightly behind” hides a substantial worst-case deficit.**  
   **Locations:** abstract, introduction, conclusions; summary-table accuracy row.  
   **Quote:** “slightly behind at the six output times.”  
   `DenseHoOutMedA/B` support median paired ratios **1.10/1.07**, but `DenseHoOutWorstA/B` give **1.46/1.45**. The assertions explicitly preserve this distinction. The summary also drops “median” from its 0.17–0.23 claim.  
   **Replace with:** “At \(64^3\), the 40-step dense-bank span has median paired sampled-trajectory error ratios of 0.23 and 0.17 against the frozen head. At output times its median ratios are 1.10 and 1.07, but its largest-error ratios are 1.46 and 1.45.”  
   Retain the corresponding macros. This supports a qualified extension of the span default, not output-time equivalence.

6. **Medium — two statistical definitions need correction.**  
   **Location:** §4.3, “States between the output times.”  
   **Quotes:** “its median over cases at \(t=0.01\)–\(0.03\)”; “Errors are maxima over 21 sampled times.”  
   The 11/19 factors use the **largest of three per-time medians**, not a pooled median or every intermediate-time median. Errors exclude \(t=0\).  
   **Replace with:** “The largest per-time median projection error at \(t=0.01,0.02,0.03\) is … times that at \(t=0.04\). We return 21 frames including the initial state; errors are maxima over the 20 positive sampled times, versus five evolved benchmark output times.”

7. **Lower — provenance and remaining wording need tightening.**  
   **Locations:** appendix/import substitutions; build script; benchmark paragraph.  
   **Quotes:** “128 training trajectories”; “far lower trajectory error.”  
   The new training-count claim has no supporting macro or independent data field in the supplied evidence. Dense-run mesh and cohort provenance are also not asserted; explicitly state \(64^3\), since 96/128 are widths. Add metadata-backed checks for those claims.  
   **Replace benchmark wording with:** “Under these separately selected benchmark settings, the head has lower maximum error at the evolved output times than the span on the original six-time bank.”

No explicit “cause unknown” or “head needed” sentence survives in the **shown edited passages**. However, the unchanged clause beginning “how well the bank represents states between output times…” is truncated by the diff; check its omitted continuation for a stale “not measured” claim.
