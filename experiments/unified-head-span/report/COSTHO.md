# COSTHO: complete-query cost on held-out Navier–Stokes cases

Status: provisional; incomplete. This report measures the frozen corrected fit inside the paper’s complete host-to-host query.

## Scope

Registered held-out cohort: original family, seed 2026112301, 32 cases, output mesh $64^3$.

Warm times include input transfer, frame, projection or fit, evolution, six reconstructed fields, output transfer and diagnostics. The corrected fit API, including its original-fit controls and arithmetic audits, runs anew inside every timed head query. Assembly and compilation are offline. Errors use the same-mesh discrete reference and exclude the initial output from the main metric. All current speed ratios compare methods within one allocation. Historical times are used only for reproduction diagnostics.

The [protocol](../COSTHO-PROTOCOL.md) freezes primary comparator choices on corrected-fit development cases. The held-out run tests those choices and their development error ceilings. A separate descriptive table finds matches on the published held-out cohort using the predeclared rule and independent confirmation repetitions; every candidate is confirmed, and these secondary choices do not imply development-to-held-out transfer.

## Runs and integrity

| Run | Job | GPU | State | Allocated GPU-seconds | GPU preflight | Normal exit |
|---|---|---|---|---:|---|---|
| costho-control | 7946143 | NVIDIA L40S | COMPLETED | 533 | True | True |
| costho-devfreeze | 7946226 | NVIDIA L40S | COMPLETED | 2005 | True | True |
| costho-smoke | 7945927 | NVIDIA L40S | FAILED | 35 | True | False |
| costho-smoke2 | 7946030 | NVIDIA L40S | FAILED | 37 | True | False |
| costho-smoke3 | 7946084 | NVIDIA L40S | COMPLETED | 258 | True | True |

Total allocated GPU time: 2868 seconds (0.796667 hours).

Independent CPU evidence replay passed: False. Raw invocations checked: pending; retained initializer audit files checked: pending. No timing repetition is discarded.

## Comparison outcomes

| Comparison set | Total | Numerical pass | Accuracy match | Timing stability pass | Qualified match | Fixed-ceiling contract passes |
|---|---:|---:|---:|---:|---:|---:|
| comparisons | 0 | 0 | 0 | 0 | 0 | 0 |
| descriptive_comparisons | 0 | 0 | 0 | 0 | 0 | 0 |

## Target configurations

| Target | Representation | Smooth tests before compression | Compressed residual rows | Time step |
|---|---|---:|---:|---:|
| learned_head_m292_dt0.02 | head | 292 | uncompressed | 0.02 |
| learned_head_m584_dt0.02 | head | 584 | uncompressed | 0.02 |
| learned_head | head | 584 | uncompressed | 0.01 |
| learned_span64 | span | 584 | uncompressed | 0.01 |
| span_rule_c | span_c | pending | pending | 0.01 |

## Held-out targets

| Target | Median ms | Median error (%) | Largest error (%) | Largest initial error (%) | Failed timed calls | Outliers | Complete numerical pass |
|---|---:|---:|---:|---:|---:|---:|---|

Finite failed invocations retain descriptive errors and times. Their values do not support a qualified claim.

## Primary comparators frozen on development

| Target | Group | Comparator | Median ms | Median / largest error (%) | Observed ratio | Paired ratio range | Target faster cases | Numerical pass | Accuracy match | Drift pass | Qualified match |
|---|---|---|---:|---|---:|---|---:|---|---|---|---|

## Secondary descriptive matches on held-out cases

| Target | Group | Comparator | Median ms | Median / largest error (%) | Observed ratio | Paired ratio range | Target faster cases | Numerical pass | Accuracy match | Drift pass | Qualified match |
|---|---|---|---:|---|---:|---|---:|---|---|---|---|

## Timing stability of compared methods

| Method | Largest within-confirmation half ratio | Before/after sentinel ratio | Selection/confirmation ratio |
|---|---:|---:|---:|

Each timing ratio must be at most 1.1. A missing value fails qualification.

## Fixed development error ceilings

| Target | Group | Development median / largest error ceiling (%) | Target meets ceiling | Comparator meets ceiling | Numerics, drift and both ceilings pass |
|---|---|---|---|---|---|

The fixed-ceiling contract requires numerical and timing checks plus both methods meeting the development target’s absolute error ceilings. This is a separate test from matching the target’s observed held-out errors.

Ratios are comparator time divided by target time; above one favors the target. Unqualified ratios are descriptive only. Per-case ratio ranges and all drift values are retained in the aggregates.

## Initial-fit checks

Passed case–head-setting pairs: 0/0. Ordinary and anchored stationarity pass for 0 pairs at primary tolerance 1e-09 and 0 pairs at secondary tolerance 1e-11.

Largest ordinary/anchored normalized gradients: primary —, secondary —. Ordinary direct-objective guard flags: 0; independent higher-precision objective-audit failures: 0. The ordinary guard is retained as a cancellation diagnostic; qualification follows the frozen API’s independent audit.

Largest normalized initial-field gaps: between tolerances —; versus the original compiled query —; versus the original host fit —.

## Original-fit development controls

| Historical run | Subject | Cases | Current block | Current ms | Historical subset ms | Time ratio | Max error difference | Time pass | Error pass |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| p04 | fom_m32_cnab2_s20 | 4 | selection | 15.0016 | 16.1988 | 0.926098 | 0 | True | True |
| p04 | fom_m40_rk4_s10 | 4 | selection | 22.7502 | 23.9587 | 0.94956 | 0 | True | True |
| p04 | fom_m64_cnab2_s40 | 4 | confirmation | 48.9459 | 50.2201 | 0.974628 | 0 | True | True |
| p04 | fom_m64_cnab2_s50 | 4 | confirmation | 58.1971 | 59.4311 | 0.979236 | 0 | True | True |
| p04 | learned_head | 4 | confirmation | 31.9736 | 33.3192 | 0.959614 | 5.19333e-17 | True | True |
| p04 | learned_head_m292_dt0.02 | 4 | confirmation | 25.2061 | 26.3597 | 0.956239 | 5.10659e-17 | True | True |
| p04 | learned_head_m584_dt0.02 | 4 | confirmation | 25.9795 | 27.2772 | 0.952424 | 1.71304e-16 | True | True |
| p04 | learned_span64 | 4 | confirmation | 36.699 | 37.8757 | 0.968934 | 2.63678e-16 | True | True |
| p04 | pod_head_m292_dt0.01 | 4 | confirmation | 31.0008 | 32.2677 | 0.960736 | 5.55112e-17 | True | True |
| p04 | pod_head_m292_dt0.02 | 4 | confirmation | 25.4901 | 26.7497 | 0.952912 | 8.9013e-17 | True | True |
| p04 | pod_span32 | 4 | confirmation | 24.8564 | 26.1455 | 0.950695 | 5.20417e-18 | True | True |
| c6 | fom_m32_cnab2_s20 | 4 | selection | 15.0016 | 15.9377 | 0.941265 | 0 | True | True |
| c6 | fom_m40_rk4_s10 | 4 | selection | 22.7502 | 23.6902 | 0.96032 | 0 | True | True |
| c6 | fom_m64_cnab2_s40 | 4 | confirmation | 48.9459 | 49.8183 | 0.982489 | 0 | True | True |
| c6 | fom_m64_cnab2_s50 | 4 | confirmation | 58.1971 | 59.1222 | 0.984352 | 0 | True | True |
| c6 | learned_head | 4 | confirmation | 31.9736 | 32.893 | 0.972046 | 1.60028e-16 | True | True |
| c6 | learned_head_m292_dt0.02 | 4 | confirmation | 25.2061 | 26.0952 | 0.965932 | 1.37477e-16 | True | True |
| c6 | learned_head_m584_dt0.02 | 4 | confirmation | 25.9795 | 26.8316 | 0.968244 | 6.54858e-17 | True | True |
| c6 | learned_span64 | 4 | confirmation | 36.699 | 37.621 | 0.975492 | 2.61943e-16 | True | True |
| c6 | pod_head_m292_dt0.01 | 4 | confirmation | 31.0008 | 31.9678 | 0.969751 | 3.75459e-16 | True | True |
| c6 | pod_head_m292_dt0.02 | 4 | confirmation | 25.4901 | 26.496 | 0.962035 | 8.49256e-16 | True | True |
| c6 | span_rule_c | 4 | confirmation | 28.5603 | 29.5758 | 0.965665 | 8.46762e-17 | True | True |

Stored-state field parity: 16/16 control records passed.

## Failures, retractions and limits

Held-out pre-timing method/case numerical failures: 0. Detailed failed checks and raw invocations are retained.

| Method with failed checks | Cases | Passed | Primary solver failures | Initial-fit failures | Tighter-trajectory failures | Reference or nonfinite-field failures |
|---|---:|---:|---:|---:|---:|---:|

Failure categories can overlap on a case. The reference column also rejects nonfinite physical errors.
- costho-heldout: completion=False; log issues=[].
- costho-smoke: completion=False; log issues=['Traceback (most recent call last):'].
- costho-smoke2: completion=False; log issues=['Traceback (most recent call last):'].

The initial smoke attempts failed at an offline import collision, which was fixed before the passing smoke. Some detailed smoke initializer files were overwritten because decimal time-step labels were interpreted as filename suffixes. Compact checks and timed records survived; unique audit naming was fixed and enumerated before real runs. No held-out results were used to choose these repairs.

Memory adjustment arrived after start. Slurm RESIZING parent incorrectly starts at submission; completed batch/extern interval is the actual allocation, independently confirmed by recorded StartTime before resizing.

Historical claims remain unchanged. These are costs of the existing audited, host-orchestrated fit API; no optimized compiled anchored initializer is measured. This finite ladder and published cohort do not establish continuum accuracy, accuracy between requested outputs, or optimality outside the registered methods. Cold activation/compilation records are retained separately; their runtime was already initialized.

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
- **Target names:** `learned_head` without a suffix uses the finest time step among the three learned targets; the configuration table gives every setting. `learned_span64` uses the full learned bank with the original test set. `span_c` is `span_rule_c` with its bank-energy test selection and offline residual compression.
- **Compressed residual rows:** equations retained by the offline singular-value decomposition of the weak residual operator; uncompressed targets retain their original scalar test equations.
- **M / time step / weak residual:** scalar smooth-test count; time between evolution steps; and equation error projected onto smooth tests.
- **Classical / mesh / CNAB2 / RK4:** full-order spectral solver; points in each spatial direction; second-order Crank–Nicolson/Adams–Bashforth; fourth-order Runge–Kutta.
- **Held-out / development:** the published evaluation cohort and the cases allowed for implementation choices and reproduction checks.
- **p04 / c6:** the historical original-fit development cost campaigns; c6 adds the span with the bank-energy test rule.
- **Median / largest / initial error:** middle or largest casewise maximum error at evolved output times, or error at the starting output; percentages are normalized by the original initial-field norm.
- **Selection / confirmation / sentinel / block:** repetitions used to choose comparators; fresh reported repetitions; before/after timing checks; and a group of repetitions.
- **Fixed development ceiling:** the corrected-fit development target’s median and largest errors, used to test transfer of an absolute accuracy contract.
- **Matched / eligible / same mesh / any mesh:** median and largest errors no worse than the target with successful cases; the output grid only, or any candidate grid with timed transforms.
- **Stationarity / tolerance / anchored arithmetic:** normalized gradient at the returned fit; its bound; and equivalent arithmetic designed to reduce cancellation.
- **Numerical pass / drift pass / qualified:** solver, equality and reference checks; timing stability checks; and their conjunction with matching.
- **Within-confirmation / sentinel / selection ratio:** the larger reciprocal ratio of timing medians between halves of the confirmation repetitions, before and after the experiment, or between selection and confirmation. All are tested against the registered bound.
- **Ordinary guard / independent arithmetic audit:** an objective check in ordinary arithmetic that can flag cancellation, and a separate higher-precision evaluation used by the frozen fit API to qualify the result.
- **Outliers / failed calls:** repetitions beyond casewise Tukey fences, all retained; invocations that fail explicit output or numerical checks.
- **GPU-seconds / cold / warm:** allocated GPU count times elapsed scheduler seconds; first activation and compilation; and repeated compiled execution.
- **SHA256 / manifest:** a content checksum and the list of checksums for retained or regenerable files.
