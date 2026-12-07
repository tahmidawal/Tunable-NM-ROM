# COSTHO: complete-query cost on held-out Navier–Stokes cases

Status: provisional; incomplete. This report measures the frozen corrected fit inside the paper’s complete host-to-host query.

## Scope

Warm times include input transfer, frame, projection or fit, evolution, six reconstructed fields, output transfer and diagnostics. The corrected fit API, including its original-fit controls and arithmetic audits, runs anew inside every timed head query. Assembly and compilation are offline. Errors use the same-mesh discrete reference and exclude the initial output from the main metric. All current speed ratios compare methods within one allocation. Historical times are used only for reproduction diagnostics.

The [protocol](../COSTHO-PROTOCOL.md) freezes primary comparator choices on corrected-fit development cases. The held-out run tests those choices and their development error ceilings. A separate descriptive table finds matches on the published held-out cohort using the predeclared rule and independent confirmation repetitions; every candidate is confirmed, and these secondary choices do not imply development-to-held-out transfer.

## Runs and integrity

| Run | Job | GPU | State | Allocated GPU-seconds | GPU preflight | Normal exit |
|---|---|---|---|---:|---|---|
| costho-smoke | 7945927 | NVIDIA L40S | FAILED | 35 | True | False |
| costho-smoke2 | 7946030 | NVIDIA L40S | FAILED | 37 | True | False |
| costho-smoke3 | 7946084 | NVIDIA L40S | COMPLETED | 258 | True | True |

Total allocated GPU time: 330 seconds (0.0916667 hours).

## Held-out targets

| Target | Median ms | Median error (%) | Largest error (%) | Largest initial error (%) | Failed timed calls | Outliers | Complete numerical pass |
|---|---:|---:|---:|---:|---:|---:|---|

Finite failed invocations retain descriptive errors and times. Their values do not support a qualified claim.

## Primary comparators frozen on development

| Target | Group | Comparator | Median ms | Median / largest error (%) | Observed ratio | Paired ratio range | Target faster cases | Numerical pass | Drift pass | Qualified match |
|---|---|---|---:|---|---:|---|---:|---|---|---|

## Secondary descriptive matches on held-out cases

| Target | Group | Comparator | Median ms | Median / largest error (%) | Observed ratio | Paired ratio range | Target faster cases | Numerical pass | Drift pass | Qualified match |
|---|---|---|---:|---|---:|---|---:|---|---|---|

## Fixed development error ceilings

| Target | Group | Development median / largest error ceiling (%) | Target meets ceiling | Comparator meets ceiling | Numerics, drift and both ceilings pass |
|---|---|---|---|---|---|

Ratios are comparator time divided by target time; above one favors the target. Unqualified ratios are descriptive only. Per-case ratio ranges and all drift values are retained in the aggregates.

## Initial-fit checks

Passed case–head-setting pairs: 0/0. Ordinary and anchored stationarity pass for 0 pairs at the primary tolerance and 0 pairs at the secondary tolerance.

Largest normalized initial-field gaps: between tolerances —; versus the original compiled query —; versus the original host fit —.

## Original-fit development controls

| Historical run | Subject | Cases | Current block | Current ms | Historical subset ms | Time ratio | Max error difference | Time pass | Error pass |
|---|---|---:|---|---:|---:|---:|---:|---|---|

Stored-state field parity: 0/0 control records passed.

## Failures, retractions and limits

Held-out pre-timing method/case numerical failures: 0. Detailed failed checks and raw invocations are retained.
- costho-control: completion=False; log issues=[].
- costho-devfreeze: completion=False; log issues=[].
- costho-smoke: completion=False; log issues=['Traceback (most recent call last):'].
- costho-smoke2: completion=False; log issues=['Traceback (most recent call last):'].

The initial smoke attempts failed at an offline import collision, which was fixed before the passing smoke. Some detailed smoke initializer files were overwritten because decimal time-step labels were interpreted as filename suffixes. Compact checks and timed records survived; unique audit naming was fixed and enumerated before real runs. No held-out results were used to choose these repairs.

Memory adjustment arrived after start. Slurm RESIZING parent incorrectly starts at submission; completed batch/extern interval is the actual allocation, independently confirmed by recorded StartTime before resizing.

Historical claims remain unchanged. This finite ladder and published cohort do not establish continuum accuracy, accuracy between requested outputs, or optimality outside the registered methods. Cold activation/compilation records are retained separately; their runtime was already initialized.

## All candidate observations

| Subject | Block | Cases | Median ms | Median error (%) | Largest error (%) | Failed calls | Outliers |
|---|---|---:|---:|---:|---:|---:|---:|

## Cold deployment

| Method | First-call seconds | Status |
|---|---:|---|

Activation, compilation and first query in an already initialized runtime; one invocation per method, warm operating-system caches.

## Glossary

- **Complete query / ms:** milliseconds from the host input through all returned fields and solver diagnostics.
- **Head / learned head:** a trained nonlinear map from a small code to bank coefficients; the starting code is fitted for each call.
- **POD:** a basis derived from training snapshots. Its head has the same architecture with separately trained weights.
- **Span / rank / bank:** linear combinations of the indicated number of stored basis functions. `span_rule_c` chooses smooth tests using the bank-energy rule and compresses the residual offline.
- **M / time step / weak residual:** scalar smooth-test count; time between evolution steps; and equation error projected onto smooth tests.
- **Classical / mesh / CNAB2 / RK4:** full-order spectral solver; points in each spatial direction; second-order Crank–Nicolson/Adams–Bashforth; fourth-order Runge–Kutta.
- **Held-out / development:** the published evaluation cohort and the cases allowed for implementation choices and reproduction checks.
- **Median / largest / initial error:** middle or largest casewise maximum error at evolved output times, or error at the starting output; percentages are normalized by the original initial-field norm.
- **Selection / confirmation / sentinel / block:** repetitions used to choose comparators; fresh reported repetitions; before/after timing checks; and a group of repetitions.
- **Matched / eligible / same mesh / any mesh:** median and largest errors no worse than the target with successful cases; the output grid only, or any candidate grid with timed transforms.
- **Stationarity / tolerance / anchored arithmetic:** normalized gradient at the returned fit; its bound; and equivalent arithmetic designed to reduce cancellation.
- **Numerical pass / drift pass / qualified:** solver, equality and reference checks; timing stability checks; and their conjunction with matching.
- **Outliers / failed calls:** repetitions beyond casewise Tukey fences, all retained; invocations that fail explicit output or numerical checks.
- **GPU-seconds / cold / warm:** allocated GPU count times elapsed scheduler seconds; first activation and compilation; and repeated compiled execution.
- **SHA256 / manifest:** a content checksum and the list of checksums for retained or regenerable files.
