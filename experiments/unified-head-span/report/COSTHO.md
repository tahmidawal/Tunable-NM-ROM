# COSTHO: complete-query cost on held-out Navier–Stokes cases

Status: final. This report measures the frozen corrected fit inside the paper’s complete host-to-host query.

## Scope

Registered held-out cohort: original family, seed 2026112301, 32 cases, output mesh $64^3$.

Warm times include input transfer, frame, projection or fit, evolution, six reconstructed fields, output transfer and diagnostics. The corrected fit API, including its original-fit controls and arithmetic audits, runs anew inside every timed head query. Assembly and compilation are offline. Errors use the same-mesh discrete reference and exclude the initial output from the main metric. All current speed ratios compare methods within one allocation. Historical times are used only for reproduction diagnostics.

The [protocol](../COSTHO-PROTOCOL.md) freezes primary comparator choices on corrected-fit development cases. The held-out run tests those choices and their development error ceilings. A separate descriptive table finds matches on the published held-out cohort using the predeclared rule and independent confirmation repetitions; every candidate is confirmed, and these secondary choices do not imply development-to-held-out transfer.

## Runs and integrity

| Run | Job | GPU | State | Allocated GPU-seconds | GPU preflight | Normal exit |
|---|---|---|---|---:|---|---|
| costho-control | 7946143 | NVIDIA L40S | COMPLETED | 533 | True | True |
| costho-devfreeze | 7946226 | NVIDIA L40S | COMPLETED | 2005 | True | True |
| costho-heldout | 7946393 | NVIDIA L40S | COMPLETED | 5740 | True | True |
| costho-smoke | 7945927 | NVIDIA L40S | FAILED | 35 | True | False |
| costho-smoke2 | 7946030 | NVIDIA L40S | FAILED | 37 | True | False |
| costho-smoke3 | 7946084 | NVIDIA L40S | COMPLETED | 258 | True | True |

Total allocated GPU time: 8608 seconds (2.39111 hours).

Independent CPU evidence replay passed: True. Raw invocations checked: 28296; retained initializer audit files checked: 1920. No timing repetition is discarded.

Cluster namespace removed after checksum-verified pulls: True; COSTHO jobs still queued or running: 0.

## Comparison outcomes

| Comparison set | Total | Numerical pass | Accuracy match | Timing stability pass | Qualified match | Fixed-ceiling contract passes |
|---|---:|---:|---:|---:|---:|---:|
| comparisons | 15 | 15 | 6 | 5 | 2 | 2 |
| descriptive_comparisons | 15 | 14 | 14 | 5 | 5 | 5 |

All-case numerical completion: target 5/5; classical 70/90; pod 9/13.

Fully qualified development-frozen comparisons:

- `learned_span64` versus `pod_span32` (pod): comparator/target time ratio 0.71585.
- `span_rule_c` versus `fom_m64_cnab2_s50` (same_mesh_classical): comparator/target time ratio 1.9254.

Targets failing their own timing-stability gate: `learned_head_m292_dt0.02`, `learned_head_m584_dt0.02`, `learned_head`. Their reported medians and ratios are descriptive; they do not support a qualified timing claim.

## Target configurations

| Target | Representation | Smooth tests before compression | Compressed residual rows | Time step |
|---|---|---:|---:|---:|
| learned_head_m292_dt0.02 | head | 292 | uncompressed | 0.02 |
| learned_head_m584_dt0.02 | head | 584 | uncompressed | 0.02 |
| learned_head | head | 584 | uncompressed | 0.01 |
| learned_span64 | span | 584 | uncompressed | 0.01 |
| span_rule_c | span_c | 35432 | 279 | 0.01 |

## Held-out targets

| Target | Median ms | Median error (%) | Largest error (%) | Largest initial error (%) | Failed timed calls | Outliers | Complete numerical pass |
|---|---:|---:|---:|---:|---:|---:|---|
| learned_head_m292_dt0.02 | 464.143 | 0.0943953 | 0.193628 | 0.0554262 | 0 | 13 | True |
| learned_head_m584_dt0.02 | 463.658 | 0.0980451 | 0.206901 | 0.0554262 | 0 | 12 | True |
| learned_head | 471.956 | 0.0700414 | 0.168628 | 0.0554262 | 0 | 15 | True |
| learned_span64 | 38.0028 | 0.538896 | 0.992734 | 0.0552266 | 0 | 17 | True |
| span_rule_c | 31.1227 | 0.0782202 | 0.191589 | 0.0552266 | 0 | 16 | True |

Finite failed invocations retain descriptive errors and times. Their values do not support a qualified claim.

## Primary comparators frozen on development

| Target | Group | Comparator | Median ms | Median / largest error (%) | Observed ratio | Paired ratio range | Target faster cases | Numerical pass | Accuracy match | Drift pass | Qualified match |
|---|---|---|---:|---|---:|---|---:|---|---|---|---|
| learned_head_m292_dt0.02 | pod | pod_head_m584_dt0.02 | 238.188 | 0.0928039 / 0.212013 | 0.513177 | 0.239317–4.08434 | 14/32 | True | False | False | False |
| learned_head_m292_dt0.02 | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 0.129106 | 0.0612434–0.268079 | 0/32 | True | True | False | False |
| learned_head_m292_dt0.02 | any_mesh_classical | fom_m40_cnab2_s50 | 29.6716 | 0.0574146 / 0.271908 | 0.0639278 | 0.0303367–0.132323 | 0/32 | True | False | False | False |
| learned_head_m584_dt0.02 | pod | pod_head_m584_dt0.02 | 238.188 | 0.0928039 / 0.212013 | 0.513714 | 0.23576–4.051 | 17/32 | True | False | False | False |
| learned_head_m584_dt0.02 | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 0.129241 | 0.059554–0.266061 | 0/32 | True | True | False | False |
| learned_head_m584_dt0.02 | any_mesh_classical | fom_m40_cnab2_s50 | 29.6716 | 0.0574146 / 0.271908 | 0.0639946 | 0.0294282–0.131839 | 0/32 | True | False | False | False |
| learned_head | pod | pod_head_m584_dt0.01 | 241.294 | 0.0502821 / 0.172972 | 0.511265 | 0.249756–3.01733 | 13/32 | True | False | False | False |
| learned_head | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 0.126969 | 0.0633154–0.255205 | 0/32 | True | True | False | False |
| learned_head | any_mesh_classical | fom_m40_cnab2_s60 | 32.8516 | 0.0399685 / 0.257598 | 0.0696075 | 0.0346444–0.140577 | 0/32 | True | False | False | False |
| learned_span64 | pod | pod_span32 | 27.2043 | 0.36582 / 0.875187 | 0.71585 | 0.675345–0.762685 | 0/32 | True | True | True | True |
| learned_span64 | same_mesh_classical | fom_m64_cnab2_s40 | 50.672 | 0.0856415 / 2.0406 | 1.33337 | 1.27807–1.40945 | 32/32 | True | False | True | False |
| learned_span64 | any_mesh_classical | fom_m32_cnab2_s20 | 16.6399 | 0.386734 / 1.46848 | 0.43786 | 0.418622–0.460579 | 0/32 | True | False | True | False |
| span_rule_c | pod | pod_head_m584_dt0.01 | 241.294 | 0.0502821 / 0.172972 | 7.753 | 7.05065–23.9434 | 32/32 | True | True | False | False |
| span_rule_c | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 1.9254 | 1.81227–2.02892 | 32/32 | True | True | True | True |
| span_rule_c | any_mesh_classical | fom_m40_cnab2_s50 | 29.6716 | 0.0574146 / 0.271908 | 0.953376 | 0.887017–1.0052 | 2/32 | True | False | True | False |

## Secondary descriptive matches on held-out cases

| Target | Group | Comparator | Median ms | Median / largest error (%) | Observed ratio | Paired ratio range | Target faster cases | Numerical pass | Accuracy match | Drift pass | Qualified match |
|---|---|---|---:|---|---:|---|---:|---|---|---|---|
| learned_head_m292_dt0.02 | pod | pod_head_m584_dt0.01 | 241.294 | 0.0502821 / 0.172972 | 0.519871 | 0.242469–3.11754 | 17/32 | True | True | False | False |
| learned_head_m292_dt0.02 | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 0.129106 | 0.0612434–0.268079 | 0/32 | True | True | False | False |
| learned_head_m292_dt0.02 | any_mesh_classical | fom_m48_cnab2_s50 | 37.8229 | 0.0552764 / 0.162562 | 0.0814898 | 0.0386225–0.169142 | 0/32 | True | True | False | False |
| learned_head_m584_dt0.02 | pod | pod_head_m584_dt0.01 | 241.294 | 0.0502821 / 0.172972 | 0.520414 | 0.243023–3.08353 | 18/32 | True | True | False | False |
| learned_head_m584_dt0.02 | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 0.129241 | 0.059554–0.266061 | 0/32 | True | True | False | False |
| learned_head_m584_dt0.02 | any_mesh_classical | fom_m44_cnab2_s50 | 36.0054 | 0.0563373 / 0.204552 | 0.0776549 | 0.0357315–0.160003 | 0/32 | True | True | False | False |
| learned_head | pod | none eligible | — | — / — | — | —–— | —/— | False | False | False | False |
| learned_head | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 0.126969 | 0.0633154–0.255205 | 0/32 | True | True | False | False |
| learned_head | any_mesh_classical | fom_m48_cnab2_s50 | 37.8229 | 0.0552764 / 0.162562 | 0.0801408 | 0.0398046–0.160967 | 0/32 | True | True | False | False |
| learned_span64 | pod | pod_span32 | 27.2043 | 0.36582 / 0.875187 | 0.71585 | 0.675345–0.762685 | 0/32 | True | True | True | True |
| learned_span64 | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 1.57682 | 1.51411–1.66651 | 32/32 | True | True | True | True |
| learned_span64 | any_mesh_classical | fom_m32_cnab2_s25 | 17.5349 | 0.238678 / 0.923451 | 0.46141 | 0.443502–0.490155 | 0/32 | True | True | True | True |
| span_rule_c | pod | pod_head_m584_dt0.01 | 241.294 | 0.0502821 / 0.172972 | 7.753 | 7.05065–23.9434 | 32/32 | True | True | False | False |
| span_rule_c | same_mesh_classical | fom_m64_cnab2_s50 | 59.9237 | 0.054622 / 0.114127 | 1.9254 | 1.81227–2.02892 | 32/32 | True | True | True | True |
| span_rule_c | any_mesh_classical | fom_m48_cnab2_s50 | 37.8229 | 0.0552764 / 0.162562 | 1.21528 | 1.14297–1.28294 | 32/32 | True | True | True | True |

## Timing stability of compared methods

| Method | Largest within-confirmation half ratio | Before/after sentinel ratio | Selection/confirmation ratio |
|---|---:|---:|---:|
| fom_m32_cnab2_s20 | 1.05254 | 1.03485 | 1.02767 |
| fom_m32_cnab2_s25 | 1.0381 | 1.02108 | 1.02858 |
| fom_m40_cnab2_s50 | 1.03842 | 1.03616 | 1.01528 |
| fom_m40_cnab2_s60 | 1.02122 | 1.0311 | 1.01818 |
| fom_m44_cnab2_s50 | 1.02242 | 1.02952 | 1.01088 |
| fom_m48_cnab2_s50 | 1.02967 | 1.02368 | 1.01584 |
| fom_m64_cnab2_s40 | 1.03054 | 1.01251 | 1.00698 |
| fom_m64_cnab2_s50 | 1.01162 | 1.01492 | 1.00972 |
| learned_head | 1.45272 | 1.01861 | 1.0465 |
| learned_head_m292_dt0.02 | 1.36272 | 1.00058 | 1.03926 |
| learned_head_m584_dt0.02 | 1.52455 | 1.01176 | 1.03246 |
| learned_span64 | 1.03546 | 1.00927 | 1.01483 |
| pod_head_m584_dt0.01 | 1.29416 | 1.55176 | 1.00399 |
| pod_head_m584_dt0.02 | 1.38786 | 1.06481 | 1.01679 |
| pod_span32 | 1.04403 | 1.04551 | 1.02218 |
| span_rule_c | 1.03371 | 1.02182 | 1.02284 |

Each timing ratio must be at most 1.1. A missing value fails qualification.

## Fixed development error ceilings

| Target | Group | Development median / largest error ceiling (%) | Target meets ceiling | Comparator meets ceiling | Numerics, drift and both ceilings pass |
|---|---|---|---|---|---|
| learned_head_m292_dt0.02 | pod | 0.113308 / 0.1956 | True | False | False |
| learned_head_m292_dt0.02 | same_mesh_classical | 0.113308 / 0.1956 | True | True | False |
| learned_head_m292_dt0.02 | any_mesh_classical | 0.113308 / 0.1956 | True | False | False |
| learned_head_m584_dt0.02 | pod | 0.124681 / 0.200474 | False | False | False |
| learned_head_m584_dt0.02 | same_mesh_classical | 0.124681 / 0.200474 | False | True | False |
| learned_head_m584_dt0.02 | any_mesh_classical | 0.124681 / 0.200474 | False | False | False |
| learned_head | pod | 0.0858665 / 0.185633 | True | True | False |
| learned_head | same_mesh_classical | 0.0858665 / 0.185633 | True | True | False |
| learned_head | any_mesh_classical | 0.0858665 / 0.185633 | True | False | False |
| learned_span64 | pod | 0.673384 / 1.26426 | True | True | True |
| learned_span64 | same_mesh_classical | 0.673384 / 1.26426 | True | False | False |
| learned_span64 | any_mesh_classical | 0.673384 / 1.26426 | True | False | False |
| span_rule_c | pod | 0.0986477 / 0.198367 | True | True | False |
| span_rule_c | same_mesh_classical | 0.0986477 / 0.198367 | True | True | True |
| span_rule_c | any_mesh_classical | 0.0986477 / 0.198367 | True | False | False |

The fixed-ceiling contract requires numerical and timing checks plus both methods meeting the development target’s absolute error ceilings. This is a separate test from matching the target’s observed held-out errors.

Ratios are comparator time divided by target time; above one favors the target. Unqualified ratios are descriptive only. Per-case ratio ranges and all drift values are retained in the aggregates.

## Initial-fit checks

Passed case–head-setting pairs: 384/384. Ordinary and anchored stationarity pass for 384 pairs at primary tolerance 1e-09 and 384 pairs at secondary tolerance 1e-11.

Largest ordinary/anchored normalized gradients: primary 9.36458e-10, secondary 7.98259e-12. Ordinary direct-objective guard flags: 366; independent higher-precision objective-audit failures: 0. The ordinary guard is retained as a cancellation diagnostic; qualification follows the frozen API’s independent audit.

Largest normalized initial-field gaps: between tolerances 6.25371e-14; versus the original compiled query 7.16599e-12; versus the original host fit 7.18514e-12.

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

Held-out pre-timing method/case numerical failures: 329. Detailed failed checks and raw invocations are retained.

| Method with failed checks | Cases | Passed | Primary solver failures | Initial-fit failures | Tighter-trajectory failures | Reference or nonfinite-field failures |
|---|---:|---:|---:|---:|---:|---:|
| pod_head_m292_dt0.02 | 32 | 31 | 0 | 0 | 1 | 0 |
| pod_head_m292_dt0.005 | 32 | 17 | 4 | 0 | 13 | 0 |
| pod_head_m584_dt0.005 | 32 | 22 | 5 | 0 | 8 | 0 |
| pod_head_m1168_dt0.005 | 32 | 29 | 0 | 0 | 3 | 0 |
| fom_m32_rk4_s15 | 32 | 31 | 0 | 0 | 0 | 1 |
| fom_m32_rk4_s20 | 32 | 31 | 0 | 0 | 0 | 1 |
| fom_m40_rk4_s10 | 32 | 24 | 0 | 0 | 0 | 8 |
| fom_m40_rk4_s15 | 32 | 18 | 0 | 0 | 0 | 14 |
| fom_m40_rk4_s20 | 32 | 18 | 0 | 0 | 0 | 14 |
| fom_m48_rk4_s10 | 32 | 23 | 0 | 0 | 0 | 9 |
| fom_m48_rk4_s15 | 32 | 9 | 0 | 0 | 0 | 23 |
| fom_m48_rk4_s20 | 32 | 9 | 0 | 0 | 0 | 23 |
| fom_m64_rk4_s10 | 32 | 17 | 0 | 0 | 0 | 15 |
| fom_m64_rk4_s15 | 32 | 12 | 0 | 0 | 0 | 20 |
| fom_m64_rk4_s20 | 32 | 2 | 0 | 0 | 0 | 30 |
| fom_m42_rk4_s10 | 32 | 24 | 0 | 0 | 0 | 8 |
| fom_m42_rk4_s15 | 32 | 18 | 0 | 0 | 0 | 14 |
| fom_m42_rk4_s20 | 32 | 18 | 0 | 0 | 0 | 14 |
| fom_m44_rk4_s10 | 32 | 23 | 0 | 0 | 0 | 9 |
| fom_m44_rk4_s15 | 32 | 11 | 0 | 0 | 0 | 21 |
| fom_m44_rk4_s20 | 32 | 11 | 0 | 0 | 0 | 21 |
| fom_m46_rk4_s10 | 32 | 23 | 0 | 0 | 0 | 9 |
| fom_m46_rk4_s15 | 32 | 9 | 0 | 0 | 0 | 23 |
| fom_m46_rk4_s20 | 32 | 9 | 0 | 0 | 0 | 23 |

Failure categories can overlap on a case. The reference column also rejects nonfinite physical errors.

- costho-smoke: completion=False; log issues=['Traceback (most recent call last):'].
- costho-smoke2: completion=False; log issues=['Traceback (most recent call last):'].

The initial smoke attempts failed at an offline import collision, which was fixed before the passing smoke. Some detailed smoke initializer files were overwritten because decimal time-step labels were interpreted as filename suffixes. Compact checks and timed records survived; unique audit naming was fixed and enumerated before real runs. No held-out results were used to choose these repairs.

Memory adjustment arrived after start. Slurm RESIZING parent incorrectly starts at submission; completed batch/extern interval is the actual allocation, independently confirmed by recorded StartTime before resizing.

Historical claims remain unchanged. These are costs of the existing audited, host-orchestrated fit API; no optimized compiled anchored initializer is measured. This finite ladder and published cohort do not establish continuum accuracy, accuracy between requested outputs, or optimality outside the registered methods. Cold activation/compilation records are retained separately; their runtime was already initialized.

## All candidate observations

| Subject | Block | Cases | Median ms | Median error (%) | Largest error (%) | Failed calls | Outliers |
|---|---|---:|---:|---:|---:|---:|---:|
| fom_m24_cnab2_s20 | confirmation | 32 | 15.8403 | 0.878386 | 2.76957 | 0 | 19 |
| fom_m24_cnab2_s25 | confirmation | 32 | 16.5525 | 0.840709 | 2.65489 | 0 | 14 |
| fom_m24_cnab2_s40 | confirmation | 32 | 18.6342 | 0.813949 | 2.5651 | 0 | 12 |
| fom_m24_cnab2_s50 | confirmation | 32 | 20.1002 | 0.809995 | 2.54941 | 0 | 20 |
| fom_m24_cnab2_s60 | confirmation | 32 | 21.4595 | 0.808218 | 2.54172 | 0 | 22 |
| fom_m24_cnab2_s80 | confirmation | 32 | 24.2333 | 0.806721 | 2.5347 | 0 | 16 |
| fom_m24_rk4_s10 | confirmation | 32 | 16.5747 | 0.805064 | 2.52099 | 0 | 24 |
| fom_m24_rk4_s15 | confirmation | 32 | 18.3941 | 0.805256 | 2.52604 | 0 | 18 |
| fom_m24_rk4_s20 | confirmation | 32 | 20.2388 | 0.805249 | 2.52662 | 0 | 22 |
| fom_m24_rk4_s5 | confirmation | 32 | 14.6774 | 0.796522 | 2.4232 | 0 | 20 |
| fom_m28_cnab2_s20 | confirmation | 32 | 16.9329 | 0.394515 | 1.42171 | 0 | 26 |
| fom_m28_cnab2_s25 | confirmation | 32 | 17.9427 | 0.30039 | 1.25605 | 0 | 7 |
| fom_m28_cnab2_s40 | confirmation | 32 | 20.7646 | 0.24902 | 1.14358 | 0 | 18 |
| fom_m28_cnab2_s50 | confirmation | 32 | 22.6563 | 0.242317 | 1.12641 | 0 | 13 |
| fom_m28_cnab2_s60 | confirmation | 32 | 24.6244 | 0.239678 | 1.1186 | 0 | 11 |
| fom_m28_cnab2_s80 | confirmation | 32 | 28.4166 | 0.237789 | 1.11194 | 0 | 16 |
| fom_m28_rk4_s10 | confirmation | 32 | 18.6284 | 0.236411 | 1.09803 | 0 | 8 |
| fom_m28_rk4_s15 | confirmation | 32 | 21.4869 | 0.236504 | 1.1043 | 0 | 20 |
| fom_m28_rk4_s20 | confirmation | 32 | 24.2962 | 0.236495 | 1.105 | 0 | 18 |
| fom_m28_rk4_s5 | confirmation | 32 | 15.7618 | 0.402179 | 1.84681 | 0 | 17 |
| fom_m32_cnab2_s20 | confirmation | 32 | 16.6399 | 0.386734 | 1.46848 | 0 | 14 |
| fom_m32_cnab2_s25 | confirmation | 32 | 17.5349 | 0.238678 | 0.923451 | 0 | 15 |
| fom_m32_cnab2_s40 | confirmation | 32 | 20.19 | 0.148167 | 0.787871 | 0 | 25 |
| fom_m32_cnab2_s50 | confirmation | 32 | 21.9793 | 0.137873 | 0.768547 | 0 | 22 |
| fom_m32_cnab2_s60 | confirmation | 32 | 23.7399 | 0.133859 | 0.760142 | 0 | 16 |
| fom_m32_cnab2_s80 | confirmation | 32 | 27.26 | 0.131108 | 0.753324 | 0 | 16 |
| fom_m32_rk4_s10 | confirmation | 32 | 18.4813 | 0.129594 | 0.739869 | 0 | 18 |
| fom_m32_rk4_s15 | confirmation | 32 | 21.2571 | 0.12955 | 0.746103 | 5 | 14 |
| fom_m32_rk4_s20 | confirmation | 32 | 24.0455 | 0.129536 | 0.746817 | 5 | 17 |
| fom_m32_rk4_s5 | confirmation | 32 | 15.6834 | 0.617548 | 25.5291 | 0 | 18 |
| fom_m40_cnab2_s20 | confirmation | 32 | 19.998 | 0.398666 | 31.9217 | 0 | 23 |
| fom_m40_cnab2_s25 | confirmation | 32 | 21.6413 | 0.223563 | 2.3807 | 0 | 18 |
| fom_m40_cnab2_s40 | confirmation | 32 | 26.4456 | 0.0891867 | 0.306626 | 0 | 20 |
| fom_m40_cnab2_s50 | confirmation | 32 | 29.6716 | 0.0574146 | 0.271908 | 0 | 14 |
| fom_m40_cnab2_s60 | confirmation | 32 | 32.8516 | 0.0399685 | 0.257598 | 0 | 20 |
| fom_m40_cnab2_s80 | confirmation | 32 | 39.3287 | 0.0277469 | 0.24725 | 0 | 20 |
| fom_m40_rk4_s10 | confirmation | 32 | 24.3691 | 0.0230375 | 0.23679 | 40 | 18 |
| fom_m40_rk4_s15 | confirmation | 32 | 29.9016 | 0.0219469 | 0.239626 | 70 | 15 |
| fom_m40_rk4_s20 | confirmation | 32 | 35.4692 | 0.0219035 | 0.240274 | 70 | 27 |
| fom_m40_rk4_s5 | confirmation | 32 | 18.7656 | 1119.49 | 2.39102e+23 | 0 | 16 |
| fom_m42_cnab2_s20 | confirmation | 32 | 21.2533 | 0.398666 | 31.9217 | 0 | 11 |
| fom_m42_cnab2_s25 | confirmation | 32 | 23.1449 | 0.223563 | 2.3807 | 0 | 12 |
| fom_m42_cnab2_s40 | confirmation | 32 | 28.8342 | 0.0891867 | 0.306626 | 0 | 19 |
| fom_m42_cnab2_s50 | confirmation | 32 | 32.5233 | 0.0574146 | 0.271908 | 0 | 12 |
| fom_m42_cnab2_s60 | confirmation | 32 | 36.3386 | 0.0399685 | 0.257598 | 0 | 13 |
| fom_m42_cnab2_s80 | confirmation | 32 | 43.8364 | 0.0277469 | 0.24725 | 0 | 23 |
| fom_m42_rk4_s10 | confirmation | 32 | 26.6447 | 0.0230375 | 0.23679 | 40 | 14 |
| fom_m42_rk4_s15 | confirmation | 32 | 33.3318 | 0.0219469 | 0.239626 | 70 | 18 |
| fom_m42_rk4_s20 | confirmation | 32 | 39.9774 | 0.0219035 | 0.240274 | 70 | 24 |
| fom_m42_rk4_s5 | confirmation | 32 | 19.9656 | 1119.49 | 2.39102e+23 | 0 | 18 |
| fom_m44_cnab2_s20 | confirmation | 32 | 22.8701 | 0.49935 | 73.4346 | 0 | 24 |
| fom_m44_cnab2_s25 | confirmation | 32 | 25.0121 | 0.223055 | 7.09276 | 0 | 12 |
| fom_m44_cnab2_s40 | confirmation | 32 | 31.6154 | 0.0866988 | 0.246728 | 0 | 20 |
| fom_m44_cnab2_s50 | confirmation | 32 | 36.0054 | 0.0563373 | 0.204552 | 0 | 21 |
| fom_m44_cnab2_s60 | confirmation | 32 | 40.4316 | 0.0397524 | 0.186593 | 0 | 18 |
| fom_m44_cnab2_s80 | confirmation | 32 | 49.227 | 0.0222951 | 0.173569 | 0 | 26 |
| fom_m44_rk4_s10 | confirmation | 32 | 29.3753 | 0.0273937 | 1.50383 | 45 | 26 |
| fom_m44_rk4_s15 | confirmation | 32 | 37.2905 | 0.0121844 | 0.164979 | 105 | 21 |
| fom_m44_rk4_s20 | confirmation | 32 | 45.2041 | 0.0121106 | 0.165535 | 105 | 17 |
| fom_m44_rk4_s5 | confirmation | 32 | 21.4739 | 160952 | 3.95843e+35 | 0 | 13 |
| fom_m46_cnab2_s20 | confirmation | 32 | 26.827 | 0.710468 | 185.103 | 0 | 13 |
| fom_m46_cnab2_s25 | confirmation | 32 | 29.8285 | 0.222989 | 18.2124 | 0 | 34 |
| fom_m46_cnab2_s40 | confirmation | 32 | 38.8173 | 0.0860474 | 0.21178 | 0 | 12 |
| fom_m46_cnab2_s50 | confirmation | 32 | 44.9437 | 0.0552764 | 0.162562 | 0 | 19 |
| fom_m46_cnab2_s60 | confirmation | 32 | 50.9181 | 0.0384907 | 0.140439 | 0 | 27 |
| fom_m46_cnab2_s80 | confirmation | 32 | 62.9003 | 0.022258 | 0.123867 | 0 | 14 |
| fom_m46_rk4_s10 | confirmation | 32 | 34.8994 | 0.0318289 | 180.812 | 45 | 20 |
| fom_m46_rk4_s15 | confirmation | 32 | 45.2615 | 0.0068157 | 0.113668 | 115 | 19 |
| fom_m46_rk4_s20 | confirmation | 32 | 55.653 | 0.00668607 | 0.114084 | 115 | 21 |
| fom_m46_rk4_s5 | confirmation | 32 | 24.5131 | 1.80793e+08 | 1.74837e+48 | 0 | 13 |
| fom_m48_cnab2_s20 | confirmation | 32 | 23.5226 | 0.710468 | 185.103 | 0 | 22 |
| fom_m48_cnab2_s25 | confirmation | 32 | 25.9267 | 0.222989 | 18.2124 | 0 | 19 |
| fom_m48_cnab2_s40 | confirmation | 32 | 33.0169 | 0.0860474 | 0.21178 | 0 | 16 |
| fom_m48_cnab2_s50 | confirmation | 32 | 37.8229 | 0.0552764 | 0.162562 | 0 | 21 |
| fom_m48_cnab2_s60 | confirmation | 32 | 42.5935 | 0.0384907 | 0.140439 | 0 | 17 |
| fom_m48_cnab2_s80 | confirmation | 32 | 52.054 | 0.022258 | 0.123867 | 0 | 19 |
| fom_m48_rk4_s10 | confirmation | 32 | 28.282 | 0.0318289 | 180.812 | 45 | 20 |
| fom_m48_rk4_s15 | confirmation | 32 | 35.673 | 0.0068157 | 0.113668 | 115 | 16 |
| fom_m48_rk4_s20 | confirmation | 32 | 43.1022 | 0.00668607 | 0.114084 | 115 | 23 |
| fom_m48_rk4_s5 | confirmation | 32 | 20.9046 | 1.80793e+08 | 1.74837e+48 | 0 | 12 |
| fom_m64_cnab2_s20 | confirmation | 32 | 32.2223 | 1.62863 | 64420.3 | 0 | 27 |
| fom_m64_cnab2_s25 | confirmation | 32 | 36.8198 | 0.333206 | 27994 | 0 | 17 |
| fom_m64_cnab2_s40 | confirmation | 32 | 50.672 | 0.0856415 | 2.0406 | 0 | 24 |
| fom_m64_cnab2_s50 | confirmation | 32 | 59.9237 | 0.054622 | 0.114127 | 0 | 20 |
| fom_m64_cnab2_s60 | confirmation | 32 | 69.1525 | 0.0378338 | 0.0789343 | 0 | 18 |
| fom_m64_cnab2_s80 | confirmation | 32 | 87.6778 | 0.0211752 | 0.0441204 | 0 | 17 |
| fom_m64_rk4_s10 | confirmation | 17 | 41.2687 | 188.951 | 1.76859e+67 | 75 | 10 |
| fom_m64_rk4_s15 | confirmation | 28 | 55.4527 | 0.00723857 | 6.40316e+18 | 100 | 17 |
| fom_m64_rk4_s20 | confirmation | 30 | 69.7137 | 0.00112185 | 821.499 | 150 | 17 |
| fom_m64_rk4_s5 | confirmation | 32 | 26.962 | 1.79458e+26 | 5.35674e+100 | 0 | 22 |
| learned_head | confirmation | 32 | 471.956 | 0.0700414 | 0.168628 | 0 | 15 |
| learned_head_m292_dt0.02 | confirmation | 32 | 464.143 | 0.0943953 | 0.193628 | 0 | 13 |
| learned_head_m584_dt0.02 | confirmation | 32 | 463.658 | 0.0980451 | 0.206901 | 0 | 12 |
| learned_span64 | confirmation | 32 | 38.0028 | 0.538896 | 0.992734 | 0 | 17 |
| pod_head_m1168_dt0.005 | confirmation | 32 | 257.142 | 0.0470407 | 0.171442 | 15 | 12 |
| pod_head_m1168_dt0.01 | confirmation | 32 | 242.969 | 0.0510516 | 0.174933 | 0 | 15 |
| pod_head_m1168_dt0.02 | confirmation | 32 | 237.837 | 0.100698 | 0.23154 | 0 | 19 |
| pod_head_m292_dt0.005 | confirmation | 32 | 253.136 | 0.047182 | 0.171467 | 75 | 13 |
| pod_head_m292_dt0.01 | confirmation | 32 | 242.153 | 0.0489571 | 0.173263 | 0 | 12 |
| pod_head_m292_dt0.02 | confirmation | 32 | 239.014 | 0.0810516 | 0.200235 | 5 | 11 |
| pod_head_m584_dt0.005 | confirmation | 32 | 255.714 | 0.0469541 | 0.171089 | 50 | 22 |
| pod_head_m584_dt0.01 | confirmation | 32 | 241.294 | 0.0502821 | 0.172972 | 0 | 23 |
| pod_head_m584_dt0.02 | confirmation | 32 | 238.188 | 0.0928039 | 0.212013 | 0 | 10 |
| pod_span16 | confirmation | 32 | 23.5492 | 1.28673 | 3.14378 | 0 | 25 |
| pod_span32 | confirmation | 32 | 27.2043 | 0.36582 | 0.875187 | 0 | 20 |
| pod_span64 | confirmation | 32 | 35.4635 | 0.147432 | 0.289558 | 0 | 17 |
| pod_span8 | confirmation | 32 | 22.7855 | 2.75172 | 5.35977 | 0 | 16 |
| span_rule_c | confirmation | 32 | 31.1227 | 0.0782202 | 0.191589 | 0 | 16 |

## Cold deployment

| Method | First-call seconds | Status |
|---|---:|---|
| learned_head_m292_dt0.02 | 7.57355 | ok |
| learned_head_m584_dt0.02 | 7.50365 | ok |
| learned_head | 7.36619 | ok |
| learned_span64 | 1.47811 | ok |
| span_rule_c | 1.42219 | ok |
| pod_head_m584_dt0.02 | 7.84655 | ok |
| pod_head_m584_dt0.01 | 8.04627 | ok |
| pod_span32 | 1.50741 | ok |
| fom_m32_cnab2_s20 | 0.725447 | ok |
| fom_m40_cnab2_s50 | 0.87127 | ok |
| fom_m40_cnab2_s60 | 0.843032 | ok |
| fom_m64_cnab2_s40 | 0.823159 | ok |
| fom_m64_cnab2_s50 | 0.721347 | ok |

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
