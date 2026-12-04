I would request revisions. References below use the pasted source lines; no files were opened or modified.

1. **High — The controls do not justify excluding the tests or bank as causes.**  
   `paper_jcp/sections/04-navier-stokes.tex:207`: “The unseen part of the bank is therefore not the cause. Nor is the bank itself”; `sections/08-conclusions.tex:60`: “neither the tests nor the bank explain the difference.”

   The **complete pool** of 500,092 tests captures essentially 100%; the reported solves use prefixes of 455,944/469,036 tests selected by the 98% rule. `build_numbers.py:551` checks capture of the complete pool, not the selected prefix. Furthermore, the projection floor measures only the output states; the report explicitly leaves representation between outputs unresolved.

   **Replace with:** “Enlarging the test pool and applying the absolute bank-energy rule did not close the gap on these development cases. The span solution also exceeds its projection error at the sampled output times; representation between those times remains untested.”

   Distinguish the complete pool from the selected prefix and assert the latter’s actual capture. Apply the same qualification to the introduction and report’s “ruled out” language.

2. **High — The time-step and shape conclusions exceed the diagnostics and are attributed to the wrong tests.**  
   `sections/04-navier-stokes.tex:211–213`: “is a change of shape … leaves it unchanged … two or four times as many time steps do not reduce it”; `sections/08-conclusions.tex:93`: “although its tests see the whole bank.”

   All traces are **old-test** arms. The assertions at `build_numbers.py:569–572` concern framewise medians, chiefly the first evolved output—not every case or the whole trajectory. Later errors do decrease: at width 128, the final-time median falls from 0.306% with 20 steps to 0.233% with 40. Global centroid alignment cannot distinguish local displacement from deformation.

   **Replace with:** “With the earlier tests, excess error is already present at the first evolved output. Increasing the step count does not reduce that first-output median, although later errors decrease. Global centroid alignment changes the framewise median errors little, and substantial coefficient drift remains; these diagnostics do not distinguish local displacement from deformation.”

   Remove the wide-test qualification from the conclusion’s trace claim.

3. **Medium — “Exact compression” is not established by the generator.**  
   `sections/04-navier-stokes.tex:214–216`: “Exact compression … changes the median error by at most \numUniWideTruncPct\,\%.”  
   `reports/2026-12-04-harder-ns-wide-tests.py:65` computes `median(1e-08) / median(1e-06) - 1`, for 20/40 steps and three sweeps. Equal retained ranks at \(10^{-8}\) and \(10^{-10}\) do not establish exactness. Also, the maximum is **2.5133%**, so “at most 2.5%” rounds a bound downward.

   **Replace with:** “Tightening the compression tolerance changes the median error by about \numUniWideTruncPct\,\% at most over the tested settings.”

   Name both tolerances and the settings using generated macros. Retain “exact” only with an independently verified exact/uncompressed comparison.

4. **Medium — Old-test ratios are reused for the wide-test result; the abstract also misnames the smoother-family statistic.**  
   `main.tex:66–67` and `tables/summary.tex:13`: “2.0 to 2.8 … also with tests that see the whole bank.”  
   Those macros describe the **old** tests. The wide-test paired medians are 2.1530 and 2.9666, producing **2.2 and 3.0**. The introduction distinguishes these correctly.

   **Replace with:** “On development cases, the paired median span-to-head error ratios are \numUniHardARatio{} and \numUniHardBRatio{} with the earlier tests, and \numUniWideARatio{} and \numUniWideBRatio{} with the enlarged test pool.”

   Apply this to the conclusions too. At `main.tex:62`, replace “with a median error … times that of the head” with **“with median over-case ratios of span error to head error of …”**. These are paired medians, not ratios of median errors.

5. **Medium — The finer-mesh result needs its fallback qualification.**  
   `sections/04-navier-stokes.tex:213–214`: “The span on the \(96^3\) mesh has …”; report generator `:175`: under-resolution “is refuted.”

   The 2.1 macro is correctly rounded, but this is width 96 only. On this mesh, the complete capped pool captures **90.09%** of the least-seen function; the selected prefix captures **88.29%**, using the relative fallback. It is not another successful absolute-rule run, nor a mesh-convergence demonstration.

   **Replace with:** “On the finer mesh, at width 96 and using the relative-capture fallback, the selected span setting retains a paired median error ratio of \numUniWideMeshRatio{} to that mesh’s head. This refinement does not close the gap.”

   Replace the report’s “refuted” with the same limited conclusion.

6. **Medium — The new framing introduces two mathematical overstatements.**  
   `sections/01-introduction.tex:33`: the head lies “inside that span.” Equation `eq:modes` puts the head in the **full** bank span, not necessarily an arbitrary truncated prefix.

   **Replace with:** “The head restricts the solve to a manifold inside the full bank span.”

   `main.tex:47`: “keeping fewer … makes the model faster and less accurate.” Nested approximation spaces do not imply monotone trajectory accuracy; the conclusions explicitly report counterexamples.

   **Replace with:** “Keeping fewer functions reduces approximation capacity and computational cost without retraining; trajectory accuracy need not vary monotonically.”

7. **Medium — Several passages still make the head the primary formulation.**  
   These should be qualified as historical benchmark choices or rewritten around the default:

   | Location | Remaining wording | Proposed replacement |
   |---|---|---|
   | `imp-method.tex:33,62` | “fit head”; “knobs: width \(R'\); head or span” | “fit optional head”; “default: span; tuning parameter: width \(R'\)” |
   | `imp-method.tex:121,159` | Decoder defined through network coefficients; head first in `eq:modes` | Define \(\tilde u=\widehat G_{R'}c\) first, then introduce \(Gh(z)\) as the alternative. |
   | `imp-method.tex:185,191,227` | “A head query solves”; “We choose \(M\) with the width”; time stepping written first in \(z\) | State the default objective and stepping in \(c\); specify bank-derived \(M\), and label earlier benchmark test choices separately. |
   | `imp-method.tex:251,284,297,346` | Preassembly, cost, architecture requirements and implementation lead with the head | Give the span formulation first; qualify head-specific requirements and Jacobians explicitly. |
   | `04-navier-stokes.tex:1,8` | “the head and its span”; “whether the span needs the head at all” | “Navier–Stokes: test selection for the span”; “evaluate the default span with bank-derived tests.” |
   | `04-navier-stokes.tex:185` | “The rule does not carry over” | “The absolute rule cannot be met within the original dealiased test pool.” |
   | `08-conclusions.tex:14,51`; `tables/summary.tex:11,16` | Generic “model” speedups and head-only complete-cost summary | Identify the harder-family speedups and older cost measurements as head results; separately report the default-span comparison. |

   Make imported-text changes through `import_iclr.py`.

8. **Lower — Selection and provenance need explicit definitions.**  
   `reports/2026-12-04-harder-ns-wide-tests.py:44–45`: `best()` minimizes **median error among three-sweep arms**, not paired median ratio or all tested arms. On \(96^3\), it selects 20 steps with ratio 2.09 although 40 steps gives 2.07.

   **Replace ambiguous “best” wording with:** “the three-sweep setting minimizing median trajectory error on development cases.”

   At `04-navier-stokes.tex:208–210`, specify that the 2.9–5.5 projection-floor ratios use the **old-test, 20-step, three-sweep arm at both widths**, and divide each case’s maximum evolved error by its maximum projection error over the five outputs.

   Not every new numerical statement uses a macro: the meshes and “two or four” multipliers are literal. The report generator also hardcodes cohort/seed/time metadata despite saying “Every number is generated.” Generate these from configuration fields and assert agreement across runs. Finally, replace “31, the largest the mesh holds” with “the largest non-Nyquist component included here.”

**Author decisions:** `main.tex:27` retains “nonlinear-manifold” in the title, and `main.tex:71` retains “nonlinear manifold” among the keywords. Suggested alternatives are “learned-basis” and “learned trial spaces”; retaining the current terminology is an editorial choice. The imported benchmark text was not supplied, so its remaining head-first passages cannot be enumerated responsibly.

All **12 new macro expansions** agree with the supplied aggregates, and the generator’s four control-error comparisons support numerical reproduction of those arms. The raw runs, protocol, full benchmark sources and actual `unified-hard-wide.json` snapshot were not supplied, so their provenance and additional assertions remain unverified.
