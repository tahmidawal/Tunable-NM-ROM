# Codex code review 2 (gpt-6.3-astra, read-only, 2026-12-11)

Prompt: `codex-code-2.prompt.md`. Reviewed mirror commit 2b84c89be3 (worktree 29473a59a5). Verbatim final message:

## Findings

**Verdict — hold publication.** A1 fixes most of the numerical implementation defects from review 1. The independently recomputed orders agree with `fits.json`, but the report contains a fundamental solver misidentification, is stale, and omits registered results.

Reviewed [mirror commit `2b84c89be3`](https://github.com/tahmidawal/Tunable-NM-ROM/tree/2b84c89be3d68af43ff3da60e97db3ded1e48352/experiments/conv-complexity), corresponding to worktree commit `29473a59a5`. Paths below are relative to `experiments/conv-complexity/`.

1. **Blocker — `make_report.py:76–80,155–156,292,310`, `REPORT.md:7,54,198,216`. CC and UB are misidentified.**  
   CC is central advection with CN-R. UB is sign-upwind advection with backward Euler, a first-order discretization (`../jcp-fom2d/DESIGN.md:50–51`). They use the same initial-condition population. The report calls them smooth and sharper families and explicitly denies that UB is first order. Its measured spatial and temporal orders of 0.923 and 0.861 are consistent with first-order behavior. The E0 ST orders establish approximately second-order **joint space–time refinement** of the reference solver, without independently establishing both orders for every solver.  
   **Fix:** Correct the family definitions, headline and glossary. Distinguish the reference Richardson results from the registered finite-difference ladder results.

2. **Blocker — `REPORT.md:3,10,84–113,137,176–192`, `checks/fits.json:32–42,2144–2186,8017–8060`. The committed report is stale.**  
   The report says two attempts, 20 reproduction cells, and omits W512. The fitted data contain three passing attempts and 26 reproduction cells. W512 also materially changes the interpretation of LSPG-CN.  
   **Fix:** Regenerate the report after fitting, in the same pipeline invocation. Add a check that regenerating from committed `fits.json` produces an identical report.

3. **Important — `fits.py:105–120`, `make_report.py:150–152`. The registered cost-to-accuracy fit is missing.**  
   Only the post-data restricted-error sensitivity is fitted. I independently recovered the following slopes using the implementation's cost-versus-median-error front, restricted to one job.

   | Family | Full front | Full-front slope | Reported sensitivity |
   |---|---:|---:|---:|
   | CC | 22 points | −0.692515 | −0.465999 |
   | UB | 20 points | −1.340730 | −1.640395 |

   The original C1 front additionally uses worst error (`../jcp-fom2d/DESIGN.md:100–101`). That definition gives 26 and 24 single-job points, with slopes −0.680736 and −1.406708.  
   **Fix:** State which Pareto definition governs, report the unrestricted registered fit first, and retain the restricted fit as sensitivity.

4. **Important — `fits.py:182–195,208–224,245–253,265–283`. Valid-case populations are inconsistent.**  
   The Q3 distance matrix correctly excludes invalid cases, but contamination independently takes every finite case at each endpoint. Q4 uses all non-null scores regardless of driver validity. This occurs in production. R128 LSPG-BDF2 tighter excludes `val32|1` from Q3 (`checks/selfconv-c2oR128.json:19,2611,4393`), yet Q4 counts 38 cases at every step (`checks/fits.json:4256–4277`). The finest-step median changes from 0.00413532 to 0.00418429 on the 37-case population. At step 0.0025, the contamination median changes from \(1.771\times10^{-9}\) to \(2.084\times10^{-9}\). No current qualification flips.  
   **Fix:** Carry case IDs and validity masks into scoring summaries. Compute contamination on the eligible population, report missing comparator measurements, and distinguish any intentionally unfiltered descriptive totals.

5. **Important — `fits.py:223–232`, `checks/fits.json:1468–1516`. Bootstrap intervals condition on the original qualification decision.**  
   The resampled median-then-slope statistic is correct, but `ok` is frozen outside the bootstrap. For R128 production CNR, the third distance is \(1.07624\times10^{-4}\), just below the \(1.08215\times10^{-4}\) threshold. Repeating qualification on the same 2,000 bootstrap draws admits three points in 1,017 draws and two in 983. The resulting interval is [1.679, 1.949], versus the stored [1.752, 1.956].  
   **Fix:** Either explicitly describe the intervals as conditional on the selected pairs or bootstrap distances and solver measurements jointly, repeating qualification and reporting insufficient-fit counts.

6. **Important — `fits.py:364–388`, `../jcp-combined/c3run.py:248–277,566–569`. The 3D BE cost fit drops the baseline step.**  
   The code correctly parses B subjects, but fixed-sweep BE at 0.01 is always A. Consequently BE uses 50/100/200 steps while CN uses 25/50/100/200. Using the median of the paired A averages, consistent with the earlier `analyze_pm.py:437` convention, gives:

   | Width | Missing 25-step time | Current BE exponent | Four-step exponent |
   |---|---:|---:|---:|
   | W256 | 18.685 ms | 0.93269 | 0.92264 |
   | W512 | 70.273 ms | 0.97596 | 0.94786 |

   The fitter also computes exponents from invalid panels, merely recording `panel_valid`.  
   **Fix:** Include the A baseline once per setting, document the aggregation, and withhold invalid-panel exponents. Label these end-to-end query timings, since `fs3.py:171–185` includes projection and decoding.

7. **Important — `process.sh:5–13`, `cluster/collect.sh:11–17`. Processing can bypass archive verification.**  
   The attempt regex accepts `c2oR999` and `c3fW1`. An interrupted pull that creates `archive/output` bypasses collection and checksum verification on retry. The GPU grep accepts a matching line from any `.out`, including an unrelated old log. The negated warning grep correctly catches matches, but treats grep exit 2 (read error) as success. `pipefail` does not change that.  
   **Fix:** Use the exact eight-name allowlist, verify configuration identity, require `COMPLETE`, check `OUTPUTS.sha256` on every invocation, and inspect the specific result job's log for preflight, precision and `ALL-DONE`. Handle grep statuses 0, 1 and 2 separately.

8. **Important — `fits.py:58–60,198–203,261–264,365–370,416–431`, `make_report.py:53–66`. Gate success does not establish acceptance of the fitted artifacts.**  
   Each input is discovered independently. A failed reprocessing attempt can leave an old E0 or self-convergence file that still enters the fit. Conversely, eight passing G-score files alone cause the report to declare finality even if a subsequent E0 scoring or self-convergence step failed. G-score and E0 result hashes are available but never compared.  
   **Fix:** Build one validated inventory per attempt, binding gate, E0, self-convergence and timing data to the same result hash and expected configuration. Require complete accepted artifacts for finality, and reject duplicate settings in Q5/Q6 as well.

9. **Important — `make_report.py:89–99,189–202,204–230`. The time-order and floor-dominance conclusions overreach the data.**  
   The LSPG filter correctly matches `ad-LSPG|`, and excludes BE from the printed second-order list. However, it prints the finest pairwise order even when the underlying pairs are unqualified, and asserts general order loss regardless of the results. W512 adaptive CN has pairwise orders 1.992 and 1.931 and fitted \(q=1.890\), CI [1.806, 2.004]. Its order loss is much less evident than W256's. The claim of floor dominance at every step is also unsupported. Archived R384 production CNR at 0.005 has median error 0.001979, **5.82 times** its floor (`checks/fits.json:2433–2441,3257–3275`).  
   **Fix:** Generate conclusions per width and qualified range. Print the missing Q4 total-error-versus-step table, qualification statuses per step, and the fixed-sweep/adaptive method differences.

10. **Important — `fits.py:299–318`, `make_report.py:86–88,206–224,308–309`. The floor interpretation and width-rate summary are too strong.**  
    All eight archived floors pass the registered scalar-median change criterion. W1024 nevertheless has an estimated residual time error of 2.20% of its floor. The glossary calls the anchor distance a bound, although the Richardson calculation is conditional on second-order asymptotic behavior. The headline promotes the selected 2D prefix slope −2.266 over the registered all-width slope −1.648. It also hard-codes the R512 reversal and would print “up to \(R'=\text{—}\)” for a monotonic sequence.  
    **Fix:** Report anchor distance, scalar change, and conditional residual estimate together. Lead with the all-width slope, label the minimum-selected prefix descriptive, and generate the reversal statement from the actual medians.

11. **Important — `fits.py:314`, `make_report.py:223,306`, `../jcp-combined/c3common.py:121–125`, `../jcp-combined/fs3.py:43–45,150–162`. Two method descriptions are inaccurate.**  
    The 3D test count is extended to complete an eigenvalue shell. W256 and W512 actually use \(M=1027\) and \(2052\) (`runs/c3fW256/archive/output/result.json:105` and the corresponding W512 line). Fixed-sweep also has an adaptive startup, followed by \(K\) sweeps per remaining step. The blanket “exactly \(K\) ... per step, no stopping tolerance” description is false.  
    **Fix:** Report actual test counts and adaptive startup. Retain zero contamination as the A1.3 convention for the defined fixed-sweep method.

12. **Important — `make_report.py:40–43,178–182,198–202,241–243,262–266`. Markdown tables are malformed.**  
    Unescaped `|` characters inside arm names create additional columns. In Q3 the header has 12 apparent cells against nine delimiter cells, preventing normal GitHub table rendering. Q2 and Q5 values shift into incorrect columns or disappear.  
    **Fix:** Escape embedded pipes in every header and cell centrally in `tab()`, or give each arm component its own column. Validate rendered column counts.

13. **Important — `collect_sources.py:182–184,200`, `fits.py:394–413`, `make_report.py:268–277`. Q6 omits registered archived evidence and can fail on invalid panels.**  
    `data/quadrature.json` is collected but never consumed. It already contains 2D and 3D P1e evidence, including a 3D `lat8192`→`lat32768` worst distance of 0.004210 and failed rollout criterion (`data/quadrature.json:813–820`). The report says only pending. With no common valid cases, `D.max(0)` raises. Consecutive summaries also use different populations and retain NaNs.  
    **Fix:** Report archived P1e separately from the pending new panel, include consecutive distances, and return explicit insufficient-valid-case records.

14. **Minor — `fits.py:84–90`, `checks/fits.json:224,477`. The registered time-threshold labels multiply by three twice.**  
    `thr` already contains the factor three. For CC, following the serialized rule literally yields \(q=1.5285\) instead of the correctly calculated 1.6748.  
    **Fix:** Serialize the actual numeric threshold and underlying second-largest-mesh reference error separately.

15. **Minor — `make_report.py:81–85,135–153,189,234–266,289–314`. Reporting and glossary gaps.**  
    The near-zero mesh slopes support empirical flatness over the tested range. Exact independence and “only decoding grows” are stronger claims, particularly since the R128 BE input exponent is 0.0125. The report omits input exponents and most registered consecutive slopes. The Q3 equation needs \(\log_2[d(\Delta t)/d(\Delta t/2)]\). Two timing headers say seconds while displaying milliseconds. The kernel intervals inherit 10,000 resamples and seed 20261017 (`../jcp-p1-scaling/p1stats.py:13–14,244–262`), contradicting the universal glossary definition of 2,000 and seed 20261211.  
    **Fix:** Separate inference contracts, derive numerical metadata from source records, and define \(M\), kernel names, configuration labels, A–B–A timing, reproduction coverage and gate columns.

16. **Minor — `fits.py:28–33,432`, `checks/fits.json:529,612`. The output is invalid strict JSON.**  
    Both unavailable 3D spatial slopes are serialized as `NaN`. Python accepts them, but standard JSON consumers reject the entire file.  
    **Fix:** Convert unavailable numerical results to `None` and serialize with `allow_nan=False`.

## Checked and correct

- **Independent GAL recomputation** from `checks/selfconv-c2oR128.json:1510,1834,4788,5192`. All four halving distances qualify for both schemes.

  | Tight GAL | Recomputed \(q\) | Stored \(q\) | Recomputed 95% CI |
  |---|---:|---:|---:|
  | CN | 2.000906684 | 2.000906684 | [2.000133, 2.001638] |
  | BDF2 | 2.026587472 | 2.026587472 | [2.010842, 2.058548] |

- **Q3 fitting** — `fits.py:208–234` correctly fits all qualifying distances, including potentially non-contiguous selections. A1.3 imposes no contiguity requirement. R128 production BDF2 and CNR use the two coarsest distances. Production CN correctly receives no fit. All 30 ladder results reproduce within \(3.4\times10^{-15}\). The bootstrap correctly resamples case rows, computes column medians, then fits the slope, subject to finding 5.

- **Q1 registered filters and single-job costs** — CC spatial 1.839256 (two points), temporal 1.674764, cost 0.986034 from `fcc`. UB spatial 0.922966, temporal 0.860785, cost 0.760341 from `fub`. No `fub4k` timing enters these fits. Neither 3D spatial ladder qualifies. G2 and the three excluded 2D S cases are correctly extracted.

- **Score parsing and reproduction** — All 8,892 archived 2D, 25,920 archived non-vendor 3D and 6,492 new non-vendor observations reconcile. Quadrature keys remain separate. For W256 adaptive LSPG-CN tight at 0.01, case 58 gives the maximum relative difference **\(4.94355123405924\times10^{-14}\)** across 64 cases, matching `checks/fits.json:2597–2602` and `data/rom3d_time.json:13217`. All 26 overlaps reproduce, with global maximum \(3.12097\times10^{-13}\).

- **Mesh and width fits** — All ten fitted Q2 intervals satisfy the registered flatness criterion. Both dimensions use the correct archived GAL-BDF2 tight anchors and \(d/3\). The 2D minimum is genuinely R384. The 3D all-width slope is −1.567458. All 42 checked Q2/Q3/Q4 bootstrap intervals reproduce within \(4.5\times10^{-15}\).

- **Timing and gates** — Final time is 0.25, explicitly asserted in `../jcp-combined/fs3.py:174–175`. The 2D sum-of-stage-medians label is correct. All three logs contain GPU preflight, x64, highest precision and completion. Both 3D G-FS1 outcomes are exact. I independently reproduced all 19,200 first-order 3D comparisons. All eleven archived source hashes match. The dry-run return-code check and eight-job submission cap are present.

**Verification limits:** The local shell failed at sandbox startup, and the managed approval policy blocked the alternative local execution tools. I therefore used the pinned repository mirror and independent in-memory JavaScript calculations, including reproduction of the seeded bootstrap. The mirror excludes the large R128 raw `result.json`, so I verified its recorded hash and gate outputs but could not independently replay its raw-row gate. No files were edited, and no jobs were submitted.
