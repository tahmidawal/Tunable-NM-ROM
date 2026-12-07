# COSTHO: complete-query cost with the corrected initial fit

Prospective protocol for Task E3, committed before non-smoke computation. Outcomes are not yet measured.

## Question and scope

Measure the paper §7 complete host-to-host query on the published original-family held-out cohort with the frozen corrected initializer. All scientific settings come from `cost/configs/c6-cost-dev16.json`; no training, target tuning, or threshold changes are allowed after held-out execution. This is an evaluation of an already published cohort, not a claim that these cases have never previously been examined. The harder-family sealed cohort is excluded.

## Cohorts and frozen models

- Held-out: seed 2026112301, cases 0–31, exactly `ns/FRESH_COHORT_REGISTRATION.json`. Verify generated parameters against the registration, and check nonoverlap with the known training/development and exposed original-family cohorts by parameter identity, including rounded-to-12-decimal identity. No new physical-cohort seed is introduced.
- Original-fit development control: seed 202609202, cases 0–3. Compare these same cases against the stored p04 and c6 results. Approximate reproduction means maximum field difference at most $10^{-6}$ of the input norm, error differences at most $10^{-6}$ absolute, and median query times within a factor 1.25 of their historical case-subset medians. Historical wall times are used only to diagnose reproduction; speed comparisons use one current allocation.
- Development smoke: case 0, all query kinds, the learned and POD heads, and representative classical methods. Any implementation repair is documented before real runs. A corrected-fit development check may use the same case; no settings are chosen on held-out data.
- Targets: learned heads at $(M,\Delta t)=(292,0.02),(584,0.02),(584,0.01)$; learned span with $M=584,\Delta t=0.01$; `span_rule_c` with the inherited 98% bank-energy rule, maximum test pool 40000 and offline relative compression cutoff $10^{-6}$.
- Comparators: all 90 original classical mesh/integrator/step configurations; nine POD-head configurations and POD spans of ranks 8,16,32,64. The POD bank is regenerated on the cluster from the original training seed and checked against its frozen coefficient probe. All heads use the corrected fit in the held-out run, including POD heads.

## Query and checks

Input: host velocity field on $64^3$ and viscosity. Output: six host velocity fields at $t=0,0.04,\ldots,0.2$. Include input transfer, frame, projection/fit, reduced evolution, reconstruction, output transfer and existing diagnostic conversion. The corrected head uses `ns/query_adapter.py` and `ns/fit_api.py` unchanged, including the host/compiled original controls, fixed-anchor QR/SVD refinement, and fit API arithmetic checks on every timed invocation. Their overhead is explicitly included. No fitted code or frame is cached across calls. Offline bank/operator assembly and compilation are excluded from warm timing.

Primary fit tolerance $10^{-9}$; secondary fit tolerance $10^{-7}$, matching the published two-tolerance phase contract. Both ordinary and anchored stationarity must pass at each tolerance; fitted initial fields must agree within $10^{-6}$ of the original input norm. Preserve the complete first-invocation audit and compact fit checks on every timed call. Check equality to both the fit API's original host fit and the historical whole-query compiled initial field. These qualification checks outside the timer do not replace the primary fit and audits inside each timed call. Evolution stays at $10^{-7}$ and budget 250.

Truth: inherited same-mesh CNAB2 at $\Delta t=0.00025$, checked against half that step. Require a reference difference at most $10^{-5}$ and at most 1% of each method's measured evolved maximum error. Record every failure without stopping other targets. Errors exclude $t=0$ in the headline metric and use the maximum of the five later output errors divided by the original input norm. Report initial error separately. This is same-mesh discrete-reference accuracy, not continuum convergence.

## Timing and comparator reporting

Use one L40S allocation per run, f64, highest matmul precision, GPU preflight, explicit array arguments and GPU burn-in before every timing block. Preserve the inherited randomized order, three selection repetitions, five confirmation repetitions, and three before/after sentinel repetitions. A comparator must complete every case and have median and largest error no larger than the target. Select the fastest eligible comparator in each of POD, same-mesh classical and any-mesh classical, freeze that selection for confirmation, and retain every repetition. This is the predeclared §7 matching operation on the evaluation cohort; it does not tune the targets and is not a claim that a comparator chosen on development transferred unchanged.

Report median over cases of per-case median times; median and largest evolved error; time ratios (comparator/target), per-case ratio range and win counts; outliers; cold first calls; numerical qualification and each timing drift check separately. The three inherited drift tests each require a ratio at most 1.1. A failed timing check cannot support a qualified speed claim. Preserve descriptive times and ratios with explicit unqualified labels rather than suppressing evidence. Report transfer of the historical development error ceiling separately; it is not an added acceptance threshold for the new held-out matching experiment.

## Execution, retention and budget

Only this lane's experiment folder and `/cluster/tufts/paralab/tawal01/ns-costho-20261206` may be written. Submit through the lane wrapper, after committing and mirroring. Smoke precedes every changed driver. Budget at most 144000 allocated GPU-seconds, including failed runs. Pull completed runs with remote/local checksum comparison before deletion. Keep raw JSON/JSONL, logs, scheduler accounting and SHA256 manifests; exclude regenerable arrays larger than 50 MB from git. Local use stays below 50 GB. Generate the report and aggregates with `report/COSTHO.py`. Never overwrite historical data or mark a failed run as complete.

## Amendment 1 — historical fresh-cost refinement contract, before outcomes

Code inspection of `exp/2026-11-23-jcp-consolidated:experiments/jcp-cost-confirm/configs/fresh16.json` and `run_confirmation.py` shows that complete-cost confirmation uses primary/tighter fit tolerances $10^{-9}$/$10^{-11}$, and primary/tighter evolution tolerances $10^{-7}$/$10^{-9}$. The earlier paragraph selected the phase study's $10^{-7}$/$10^{-9}$ initial-fit pair; that pair is superseded here for COSTHO. No held-out data or smoke outcomes have been inspected at this amendment.

Use the historical cost pair for the initializer equality checks. Additionally, run every reduced method at the tighter evolution tolerance before timing, require stationarity at both settings, and require the maximum returned-field difference (including the initial field) to be at most $\min(10^{-6},0.01 e)$ of the input norm, where $e$ is the primary evolved error. The tighter query is a qualification call outside the warm timer; the primary fit remains fully recomputed inside every timed invocation. The original-fit reproduction control retains its historical primary query. Run a second development smoke with this amended check before non-smoke runs. Preserve the first smoke as an implementation check of the phase-tolerance pair, with no scientific acceptance claim.

A duplicate error computation introduced while retaining failed-call metrics is removed before real runs; this computation is outside the stopwatch. The unchanged measurement fixtures pass. The pull helper now also retains failed-run logs when a driver exits before creating an output directory.

## Amendment 2 — smoke-only import collision

Both first smoke jobs failed during offline operator compression, before references or method outcomes were produced. Importing the shared initializer prepended the NS folder, and `import compress` consequently resolved its different helper rather than `cost/compress.py`. Resolve the inherited cost compression file by an explicit file path. No numerical setting or gate changes. Repeat the amended development smoke as `costho-smoke3`; retain both failed attempts and their scheduler charges.

## Amendment 3 — audit filename retention, before real runs

The passing development smoke exposed a retention bug: `Path.with_suffix` interprets the decimal point in a subject's time-step label as a suffix. Some detailed primary/secondary smoke audit files were overwritten; the complete compact qualification records, timing records, and all checks remain in `numerical_qualification.json` and the invocation JSONL. Do not claim those overwritten detailed smoke arrays were retained. Sanitize decimal points in audit stems before passing them to the unchanged fit API. A CPU-only enumeration checks that every registered case/head/tolerance/file combination has a unique path. Query arithmetic and timing code are unchanged; the passing amended GPU smoke remains the numerical validation for the real runs.

The smoke memory adjustment reached Slurm after the job had started. Its RESIZING parent record incorrectly includes pending time, so actual allocation is reconciled using the completed batch/extern interval and the recorded pre-resize StartTime. Both raw parent records remain retained. Subsequent runs request their memory at submission and are not resized.

## Amendment 4 — freeze comparator choices on development only

Before any held-out execution, correct the initial interpretation of the matching paragraph: the user's development-only choice rule governs the primary comparisons. The previously proposed held-out selection cannot serve as primary evidence for transfer of a chosen comparator. Only development smoke data have been observed; the original-fit control is in progress.

Run the full corrected-fit harness on the same sixteen development cases (seed 202609202, cases 0–15), with the unchanged targets, complete comparator ladder, fit/trajectory/reference gates and timing repetitions. Freeze its comparator choices before held-out submission. This is the only comparator-choice run; no target, tolerance or architecture is tuned. Run the held-out cohort once with these fixed primary comparisons. Record their accuracy and timing checks, even when they fail.

To also answer the request for the matched held-out ladder, confirm **every** registered subject for five repetitions on held-out data, a decision made here in advance. Compute a clearly secondary descriptive matching table using the predeclared median-and-worst rule and selection block, followed by those independent confirmation repetitions. These secondary matches do not change any method, exclude any subject from confirmation, or support a claim that development-chosen comparators transferred. All numerical settings and the three-plus-five repetition counts remain unchanged; confirming the full ladder is the declared additional timing scope. Retain both tables and identify their interpretation. Budget accounting includes the added development run.
