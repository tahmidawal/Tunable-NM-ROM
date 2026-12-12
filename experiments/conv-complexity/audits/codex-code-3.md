# Codex review 3 (gpt-6.3-astra, read-only, 2026-12-12)

Prompt: `codex-code-3.prompt.md`. First attempt failed at sandbox start (`codex-code-3a-sandbox-failed.log`); the rerun reviewed the pinned mirror a0b21021c (worktree 3831edbab3). Verbatim final message:

156,688
## Findings

**Verdict — the recomputed numerical results pass.** I found no numerical blocker in the eight collected attempts. The acceptance pipeline still has gaps, and several report claims and omissions warrant correction before publication.

I used the [pinned GitHub mirror at `a0b21021c`](https://github.com/tahmidawal/Tunable-NM-ROM/tree/a0b21021c/experiments/conv-complexity), corresponding to worktree commit `3831edbab3`. The local shell failed at sandbox startup. All paths below are relative to `experiments/conv-complexity/`.

1. **Important — `fits.py:93–133,586–591`, `process.sh:17`. Production configuration identity remains insufficiently checked.**  
   The inventory checks the attempt name, smoke flag, completion and shared result hash. It never compares the actual configuration with the registered production configuration. An attempt retaining its production name but using a case subset, different quadrature rule or shorter ladder can pass its own internally consistent gate. Both drivers support case subsets. Eight such accepted entries still set `final=true`.

   **Fix:** Compare the normalized result configuration against `configs/<attempt>.json`, allowing only the staged reference-path substitution. Require the expected settings, cases, rules, ladder and production mode. Explicitly check the 3D `G_FS1` outcome. All eight current staged configurations match their registered configurations.

2. **Important — `fits.py:98–131,294–304,381–404`, `selfconv.py:193`, `process.sh:12–33`. A2.6 binds result hashes but does not establish complete artifact acceptance.**  
   The fitter never requires archive verification or successful completion of `process.sh`. A failed reprocessing attempt can leave previously generated files eligible when `result.json` is unchanged. The coefficient archives used for decoding are outside the binding. Furthermore, `new_scores()` checks that every supplied score has a result row, without checking the reverse. A valid JSON score file missing observations, or a self-convergence file missing ladders, can therefore receive accepted status.

   **Fix:** Generate an acceptance record only after all processing succeeds. Bind the result, coefficient archives, gate, E0 scores and self-convergence files by hash, verify exact expected key and case coverage, and require that record in `inventory()`. Invalidate it before reprocessing.

3. **Important — `cluster/collect.sh:13–17`, `process.sh:15–24`. Archive deletion precedes full validation.**  
   `process.sh` correctly checks the specific job log, but collection still accepts `ALL-DONE` from any `.out` and deletes the remote directory before those checks. `sha256sum -c` also verifies only listed entries. A truncated manifest containing valid checksums for a subset can pass. The processing log check does not explicitly require `x64=True`.

   **Fix:** Verify the exact expected manifest membership, job-specific completion, GPU backend, x64 and precision before remote deletion. Retain the corrected grep exit-status handling.

4. **Important — `REPORT.md:67–74`, `make_report.py:186–191`, `fits.py:240`. The 3D full-order conclusion still overreaches.**  
   The report says the 3D error stalls at the time-step error and that “the 3D order is the E0 Richardson value above.” UB decreases from 6.43% to 2.55%, with consecutive spatial slopes 0.638, 0.489 and 0.352. That does not establish a time-error plateau. Neither registered spatial fit qualifies. The E0 joint-refinement order belongs to the reference solver alone.

   These 3D ladder medians also use **eight cases**, whereas the reference Richardson results use 64 (`checks/fits.json:877,961`).

   **Fix:** State that neither fixed-step ladder identifies a registered spatial order, report the eight-case population, and reserve the Richardson conclusion for E0.

5. **Important — `REPORT.md:113`, `make_report.py:227–232`, `checks/fits.json:2043–2047,2069–2085`. Display rounding reverses the apparent qualification decision.**  
   R128 production CNR shows a third distance of \(1.1\times10^{-4}\) and contamination of \(1\times10^{-5}\), suggesting qualification despite `QQ··`. The underlying comparison is

   \[
   1.07624415\times10^{-4}
   <
   1.08214586\times10^{-4}.
   \]

   The stored rejection is correct. Similarly, the rounded UB threshold at `REPORT.md:52` obscures a very close exclusion.

   **Fix:** Print sufficient precision for borderline comparisons, or add the ratio of distance to the qualification threshold. Identify which pairwise orders involve unqualified distances.

6. **Important — `make_report.py:275–284`, `REPORT.md:233–248,286–305`. Q4 hides the only invalid observation.**  
   The fitter now correctly excludes R128 LSPG-BDF2 `tighter`, `val32|1`, at 0.0003125. Its median is 0.00418429138 over 37 cases (`checks/fits.json:9489–9510`). The report excludes all 32 `tighter` arms from both dimensions, yet states that one invalid rollout was excluded. Every displayed 2D row consequently shows 38 cases. The missing tight–tighter comparator is also invisible in Q3 (`checks/fits.json:1739–1744`).

   **Fix:** Include the tighter tables or explicitly describe their omission and identify the excluded observation. Print case counts aligned with each step, instead of `sorted(set(v['n']))`. Report missing comparator counts.

7. **Important — `fits.py:311–322,536–565`, `make_report.py:333–353`. Two missing-data cases remain unresolved.**  
   In Q3, a bootstrap sample with no finite measurements at the second contamination endpoint can produce `max(finite, NaN) == finite`, incorrectly qualifying an unmeasured pair. In Q6, distances to the finest rule use a common population, while consecutive summaries still use separate per-pair populations. The report omits those consecutive distances entirely.

   **Fix:** Require both resampled endpoint medians to be finite. Apply the appropriate common-case mask consistently to Q6 and print consecutive distances, counts and the insufficient-data reason. These edge cases do not change the current production fits.

8. **Minor — `REPORT.md:11–12,97,159`, `make_report.py:105–117,215–232`. Clarify the time-order summaries.**  
   R512 GAL-CN's fitted 2.10 and printed pairwise 2.00 values are mathematically consistent. The first order calculated from the two column medians is **2.317424**, whereas the median of individual case orders is **2.004254**. Three individual coarse-pair orders exceed three. The current explanation is directionally correct but could make this distinction explicit.

   The LSPG headline also advertises fixed sweeps while its filter selects only `LSPG|` tight arms.

   **Fix:** Give the R512 example, label both headline summaries `tight`, and either include the fixed-sweep results in the headline or remove them from its heading.

9. **Minor — `REPORT.md:78–93,311–357,361–379`, `make_report.py:199–207,299–353`. Registered reporting and glossary gaps remain.**  
   Q2 omits case counts, masking the 16-case R128/R256, 38-case R384 and 64-case 3D populations. Consecutive slopes remain absent for Q2, mesh-based Q5 and Q6. The kernel exponents come from an offset power model \(a+bR'^p\), which is unspecified. The archived Q6 “worst residual ratio” is actually the relative discrepancy of the tested nonlinear advection vector, evaluated at the coarser rule's states (`../jcp-p1-scaling/DESIGN.md:287–290`). The archived BE settings and rollout threshold are also unstated.

   **Fix:** Add populations, consecutive slopes, the kernel fit equation, the A-subject timing aggregation, and precise P1e definitions. Label the A2.3–A2.5 statistical changes as post-data amendments.

10. **Minor — `process.sh:25–34`, `fits.py:586–596`, `README.md:9–11`. Report freshness remains a separate manual step.**  
    The committed report is current and `--check` is implemented. Neither processing nor fitting invokes report regeneration or verification. The README also describes the old generic first-order check rather than the dedicated 2D gate.

    **Fix:** Provide a single finalization command that runs fitting, report generation and the freshness check. Update the processing instructions.

## Checked and correct

### Independent numerical recomputation

I independently implemented the seeded case bootstrap, including NumPy-compatible PCG64 draws, median distances, joint endpoint contamination resampling, requalification and percentile intervals.

| Tight ladder | Recomputed \(q\) | Stored \(q\) | Recomputed 95% CI |
|---|---:|---:|---:|
| R512 GAL-CN | 2.101765 | 2.101765 | [1.994213, 2.184974] |
| R512 GAL-BDF2 | 2.032503 | 2.032503 | [2.012401, 2.067645] |
| R128 GAL-CN | 2.000907 | 2.000907 | [2.000133, 2.001638] |
| R128 GAL-BDF2 | 2.026587 | 2.026587 | [2.010842, 2.058548] |
| W1024 adaptive LSPG-CN | 1.966907 | 1.966907 | [1.912638, 2.006205] |

- **Q3:** All 96 ladders agree, including qualification and insufficient-bootstrap fractions. Maximum numerical discrepancy was \(4.22\times10^{-15}\). R128 production CNR reproduces the 1,017 three-pair and 983 two-pair draws.
- **Q6:** R512 slope **−2.322826719**, CI [−2.879246, −1.964896]. All three quadrature slopes and intervals agree.
- **Reproduction:** All 80 overlaps and 3,664 case comparisons reconcile. Maximum **\(2.4304340899425574\times10^{-12}\)** at R384 GAL-BDF2 `tighter`, step 0.0003125, `val32|31`, matching `checks/fits.json:7568–7572`. This passes the \(10^{-10}\) criterion.
- **Q1, Q2 and Q4:** Registered C1 front slopes are −0.680736 and −1.406708. All ten mesh fits and their intervals reproduce. Both all-width rates and the descriptive prefix fit agree.
- **Timing and gates:** All four raw 3D result hashes match. All 38,400 first-order comparisons reproduce, all four G-FS1 outcomes are exact, and all eight step-cost exponents agree. All eight production logs show GPU, x64, highest precision and completion.
- **Report integrity:** Independent in-memory reconstruction matched all 51,009 UTF-8 bytes of `REPORT.md`. All 18 Markdown tables have consistent column counts. `fits.json` parses as strict JSON.

### Previous review disposition

| `codex-code-2.md` findings | Status |
|---|---|
| 3, 6, 10, 11, 12, 14, 16 | Fixed |
| 1, 2, 4, 5, 7, 8, 9, 13, 15 | Core corrections present, residual issues identified above |

**Verification limits:** The local shell failed with `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`. The alternative Python execution tool required approval unavailable under the session policy. Consequently, I could not literally execute `make_report.py --check`; the independent full-text comparison passed. The mirror omits the four large 2D raw results, whose recorded hashes agree across the manifests, gates, E0 scores and self-convergence files. Their raw-row verification remains unperformed.

No files were edited and no jobs were submitted.

## Disposition (Claude Code, 2026-12-12)

Items 1-3: `accept.py` (configuration identity against `configs/<a>.json`, manifest membership, job log incl. x64, G-FS1/G1a, score/row coverage both ways, hashes of result, archives, gate, E0, self-convergence), called last by `process.sh` (record removed first); `fits.py` requires a matching record; `collect.sh` checks manifest membership and the job log before deleting the cluster copy. Item 4: 3D ladder text rewritten (8 cases, no registered space fit, E0 order belongs to the reference solver). Item 5: distances/contamination at 3 digits plus a d/threshold column; unqualified pairwise orders starred. Item 6: excluded observation listed, per-step case counts, tighter omission stated, missing contamination counts column. Item 7: both endpoint medians must be finite in every resample; Q6 consecutive distances on the common population and printed. Item 8: coarse-pair example generated; headings say tight; fixed sweeps included. Item 9: Q2 cases and pairwise slopes, kernel model $t=a+bR^{\prime p}$, P1e column defined, post-data labels. Item 10: `finalize.sh`, README.
