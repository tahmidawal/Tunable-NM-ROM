# Codex gpt-6.3-astra code review 1 (2026-12-11), verbatim final message

## Findings

Reviewed through commit `0693946b6b`. I also inspected the newly added `fits.py` where it consumes the reviewed outputs. **One blocker prevents the registered 2D acceptance procedure from succeeding.**

File paths are relative to `experiments/conv-complexity/` unless otherwise indicated.

1. **Blocker — `c2order.py:83–86,147–148`, `../jcp-combined/score.py:244–264`. The unchanged 2D scorer cannot perform G-score.**  
   The coefficient archive and scoring rows are compatible, but `score2d(..., check=True)` subsequently accesses `config['grid']`, `config['fom']` and FOM calibration data. The new driver supplies `ladder` instead. Every production job will encounter `KeyError: 'grid'`. Adding a `grid` alias alone will fail because `c2grid.run_list()` cannot express the new tolerance ladders or quadrature keys. Moreover, `--check` with E0 silently disables checking at `score.py:205,430–442` and exits successfully.  
   **Fix:** Implement a lane-local G-score checker using the existing independent decoder, the full `c2order.plan()` inventory, row/archive equality and the original negative controls. Require an explicit passing first-order gate bound to the same result hash before accepting E0.

2. **Important — `collect_sources.py:75–89`, `fits.py:275–295`. The 3D reproduction report compares new fine-step results with themselves.**  
   The collector correctly preserves overlapping values under `<dt>|repro`, but inserts previously unseen fine steps directly into the archived table. `fits.py` then compares that merged table with the new scores. An in-memory test with deliberately incorrect new scores produced **72 artificial zero differences among 96 reported comparisons**. Only 24 comparisons were genuine archived overlaps.  
   **Fix:** Keep archived and new tables separate. Compare only the registered factor-one controls against the original `c3grid` scores, asserting complete case coverage and matching rules.

3. **Important — `selfconv.py:33–34,49–58,105–115`, `c2order.py:123–127`. Failed solves can enter an order estimate as valid observations.**  
   `selfconv.py` checks `complete` but never reads the 2D `verified`/`finite` or 3D `valid` flags. A finite trajectory with failed Newton steps therefore contributes normally. Python's `max` also ignores a later NaN when an earlier finite maximum exists. I reproduced a distance of `1.0` with an evolved frame containing NaN.  
   **Fix:** Validate every participating row and all evolved frames before calculating distances. Preserve failure counts and case IDs, and define a common eligible case population for each fit.

4. **Important — `DESIGN.md:87–90`, `selfconv.py:142–148`, `fits.py:156–191`. The solver-contamination rule cannot support all registered ladders.**  
   Every 3D fixed-sweep `K1` ladder receives `None` from `contamination()` and consequently has no fitted order. Every `tighter` ladder is similarly classified as solver-limited without evidence. For 2D `tight`, contamination is measured only at factors 1/8 and 1/16. The fitter substitutes the maximum measured value at missing steps, a rule absent from the registration. The 2D `tighter` ladder itself contains only one distance, insufficient for an order.  
   **Fix:** Compute fixed-sweep versus adaptive-tight distances at identical schemes and steps. Distinguish unmeasured from solver-limited pairs. Specify how missing contamination measurements are handled, check both endpoints of each distance, and require sufficient qualifying distances.

5. **Important — `DESIGN.md:18–29`. Mesh independence is incorrectly described as guaranteed by construction.**  
   `../jcp-combined/c2common.py:108–132` constructs mesh-dependent projected bank matrices and eigenvalues. `vendor/quad2d/vendor/hops.py:35–47` explicitly uses discrete Laplacian eigenvalues dependent on \(L\). These enter the evolution and residual weighting in `t2core.py:115–145`. Even P1's frozen mode list recomputes eigenvalues and projections at each mesh (`../jcp-p1-scaling/p1common.py:159–164`). The 3D mesh-free path likewise rebuilds \(A_n,\Lambda_n,P_n\) (`../jcp-speed3d/bigtables.py:67–78`).  
   **Fix:** Describe near-zero mesh slopes as an empirical observation under fixed model resolution. A fixed continuous trial space does not imply mesh-independent coefficient dynamics.

6. **Important — `DESIGN.md:26,87–90`, `../jcp-combined/t2core.py:121–145`. The expected time order conflates GAL and LSPG.**  
   LSPG uses a step-dependent weighted residual and Jacobian. Its projection changes with \(\Delta t\), so the formal order of the underlying multistep scheme does not automatically transfer to the reduced solution. The prior experiment explicitly records first-order LSPG-CN behavior (`../jcp-combined/DESIGN.md:46–49`).  
   **Fix:** Separate formal GAL expectations from empirical LSPG and fixed-sweep hypotheses. A measured LSPG-CN order near one can be mathematically consistent even with negligible solver contamination.

7. **Important — `DESIGN.md:79–84`, `fits.py:66–101`. The implemented FOM fitting ranges differ materially from the registration.**  
   The registered time-order filter gives **1.675 for CC and 0.861 for UB** on the archived data. The implemented cutoff \(\Delta t\le0.0125\) gives **1.991 and 0.916**. The code references amendment A1, which is absent from the reviewed `DESIGN.md`. It also introduces a cost/error fitting interval of `[3e-4, 0.03]`. The registered CC spatial filter retains only \(L=32,64\), so its reported 1.839 is a single pairwise slope. Neither 3D family passes the registered three-times-floor spatial filter at any mesh.  
   **Fix:** Report the registered results first, document revised ranges as dated amendments or sensitivity analyses, and distinguish two-point slopes from multi-point fits. Report insufficient evidence where no admissible range exists.

8. **Important — `collect_sources.py:126–131`, `fits.py:80–94`. The 2D UB cost exponent combines different GPU jobs.**  
   The collector discards the job-to-configuration mapping and describes screening costs as coming from one GPU. UB through \(L=2048\) came from job `5373122`, while \(L=4096\) came from `5380943` (`../jcp-fom2d/checks/match-final.json:13–31`). The three-largest-mesh fit therefore crosses jobs, violating the repository's measurement rule. Both GPUs being H200s does not resolve that issue.  
   **Fix:** Retain job IDs per configuration and restrict wall-clock fits and Pareto comparisons to a single job. Use the three largest meshes available within `fub`, or obtain a common-job measurement.

9. **Important — `DESIGN.md:91–93`, `fits.py:243–256`. The floor criterion can declare convergence while the trajectory is still changing appreciably.**  
   For archived W1024, the two GAL-BDF2 median E0 errors differ by **0.558%**, passing the registered criterion. Yet the median decoded distance between those anchors is **6.61% of the finer median E0 error**, and 22/64 cases change their scalar error by more than 1%. These values are recoverable from `../jcp-combined/checks/analysis3d-c3grid-3d_e0.json:110053–110189`.  
   **Fix:** Retain the registered median-error comparison as a descriptive statistic. Require paired trajectory distances and solver sensitivity for a time-convergence claim. Treat the width slope as conditional on the changing test counts and quadrature rules.

10. **Important — `configs/smk2o.json:26–35,71–76`, `configs/smk3f.json:32–35,47–51`, `fits.py:175,218,328–341`. Smoke outputs can contaminate production summaries.**  
    Neither smoke configuration declares `smoke: true`. Both produce zero halving pairs. The 2D smoke has only one case, so the mandatory case-swap control cannot pass (`../jcp-combined/score.py:311–318`). If scored smoke outputs are retained under the documented naming convention, the fitter's unrestricted glob can overwrite production case values, and the R384 smoke quadrature result can replace the full production panel.  
    **Fix:** Mark smoke configs explicitly, use a production-attempt allowlist, reject duplicate observations, and include at least three consecutive step sizes and two cases in an end-to-end smoke test.

11. **Important — `DESIGN.md:41,94–95`, `collect_sources.py:104–107`, `fits.py:300–322`. The complete-query cost estimate is not a measured complete-query latency.**  
    The fitter adds three separately calculated stage medians. Their sum need not equal the median of a complete invocation. P1 also measured fused queries separately (`../jcp-p1-scaling/p1time.py:232–257`). The requested cost dependence on \(\Delta t\) is absent from `q5_cost()`.  
    **Fix:** Use persisted fused-query timings or paired per-invocation sums. Otherwise label the result as a sum of stage medians and explicitly leave the time-step cost exponent unresolved.

12. **Minor — `collect_sources.py:134–150`, `DESIGN.md:37`. The reference-order extraction omits G2.**  
    The extractor collects accepted production Richardson orders and D1/X1 calibrations. The registered manufactured-solution G2 evidence resides in `../jcp-references/results/summary.json:28400–28470` under `gates`. It also silently drops three unresolved 2D S cases.  
    **Fix:** Extract G2 separately with its true orders, observed orders and effectivity. Preserve outcome counts for excluded production cases. Describe D1 as separate space-only and time-only ladders.

13. **Minor — `selfconv.py:135–148`. Case alignment is checked only for time pairs.**  
    The solver-pair loop indexes arrays positionally without checking their `cases|...` entries. The complete production ladders indirectly cover those entries through the time checks, but the smoke ladders do not. A reordered tighter array could therefore generate a spurious solver discrepancy.  
    **Fix:** Validate every trajectory's case IDs and shape once at ingestion, before constructing either type of pair.

14. **Minor — `cluster/stage.py:162–168`. A failed dry-run inventory does not stop staging.**  
    The staged-import subprocess is checked, but the inventory subprocess's return code is ignored. A configuration that imports successfully and fails `plan()` can still receive a manifest ready for submission.  
    **Fix:** Require a successful return code, parse the inventory JSON, and validate the expected run counts before writing the manifest.

## Checked and correct

- **2D run plans and G1a:** All four production settings and rules match `c2grid`. R128 has 72 unique runs, the other widths have 78 each. Quadrature roles map correctly to `Setting`, including reuse of `main`. The BE production index is zero in every supplied configuration, and the vendor stride of 10 returns the correct six frames.
- **Archive and metric:** The 2D `W`, `w0`, `runs`, `cases`, cohort descriptors, checkpoint and per-time row fields match the scorer's decoding path. The independent 2D and 3D normalisers, evolved-time maximum, halving direction, adaptive key parsing, vendor exclusion and Gauss point-count ordering are correct for valid complete archives.
- **3D configurations:** Each produces 24 intended solver specifications plus the vendor control. G-FS1's BE and CN runs are deduplicated correctly. The setting panel has 10 subjects and the common panel has one, CN at factor one. Neither panel is empty.
- **Archived extraction:** All 8,892 archived 2D score rows and 25,920 non-vendor 3D score rows are retained, along with all 170 admissible 2D FOM configurations. The collector's `<dt>|repro` insertion preserves the original overlapping values.
- **Staging:** Checked Git blob equality, G-FS2 certificate hashes, all 76 local 2D reference arrays, the 3D reference checksum, bank hashes, and the four existing staged production 3D manifests. Driver directories and config paths are correct. The GPU preflight exits 42 on a non-GPU backend under `set -e`. Submission locking and output checksum verification are correctly ordered.

**Verification limits:** No files were edited and no jobs were submitted. I used read-only source inspection, archived-data calculations and in-memory fixtures. Actual GPU execution, new-run solver validity and numerical reproduction tolerances remain unverified.
