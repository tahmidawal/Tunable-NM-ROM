# DHEAD: a head trained on the dense-time harder Navier–Stokes bank

Provisional: required runs or accounting are still incomplete.

This report compares the new head with the frozen paper head and both bank spans. All result numbers below are generated from retained run JSONs and Slurm accounting. The registered protocol is `../DHEAD-PROTOCOL.md`.

## Runs and accounting

| Run | Job | GPU | State | Allocated GPU-seconds |
|---|---|---|---|---:|
| dh00-data-smoke | 7945929 | NVIDIA A100 80GB PCIe | COMPLETED | 46 |
| dh01-train-smoke | 7945930 | NVIDIA A100 80GB PCIe | COMPLETED | 43 |
| dh02-eval-smoke | 7946002 | NVIDIA A100-SXM4-40GB | COMPLETED | 322 |
| dh10-data-0 | 7946059 | NVIDIA A100 80GB PCIe | COMPLETED | 1579 |
| dh10-data-1 | 7946060 | NVIDIA A100-PCIE-40GB | COMPLETED | 2074 |
| dh10-data-2 | 7946062 | NVIDIA A100-SXM4-40GB | COMPLETED | 1863 |
| dh10-data-3 | 7946063 | NVIDIA A100-PCIE-40GB | COMPLETED | 2737 |
| dh20-control | 7946071 | NVIDIA A100 80GB PCIe | COMPLETED | 210 |
| dh21-train-dense | 7946334 | NVIDIA A100-PCIE-40GB | COMPLETED | 248 |
| dh30-development | 7946380 | NVIDIA A100 80GB PCIe | COMPLETED | 1571 |
| dh40-heldout | 7946812 | pending | NOT_YET_PULLED | pending |

Pulled-job total: 10693 GPU-seconds (2.970278 GPU-hours). Budget: 144000 GPU-seconds. Pending jobs are not counted until accounting is pulled.

## Training and controls

Every staged cluster input is retained locally with matching SHA256: True. The input retention manifest is `../runs/dhead-inputs/INPUT-RETENTION.json`.

Family B, mesh $64^3$, training-pool seed 2026111111. The head has 8 latent coordinates, hidden width 256, and a linear skip. The fixed training seed is 20260931; 512 trajectories supply 9408 fitting snapshots and 1344 validation snapshots. The full recipe is in the protocol. Regenerated shard hashes match the inputs consumed by training: True.

Validation fits independently reconstruct the withheld training snapshots, before time integration.

| Width | Validation state median % | Validation state maximum % |
|---|---:|---:|
| 96 | 0.087934 | 0.552339 |
| 128 | 0.048184 | 0.409168 |

| Width | Control validation median ratio | Control validation maximum ratio | Within registered tolerance |
|---|---:|---:|---|
| 96 | 1.00009087 | 0.99999942 | True |
| 128 | 1.00015592 | 1.00000213 | True |

GPU preflight, clean exits, checksum transfers and fatal-warning checks passed for all pulled jobs: True.

Regenerated development references agree with the stored output frames: True; largest relative gap 0.000000e+00.

| Width | Frozen-head error reproduction passed | Largest relative gap |
|---|---|---:|
| 96 | True | 7.718357e-13 |
| 128 | True | 1.542497e-12 |

## Development

Development results select settings; they do not establish held-out claims. Selection uses the original rank selector’s cost order: steps times sweeps, then the test count.

| Width | Arm | Output median % | Output maximum % | Dense median % | Dense maximum % | Cases above 1%, output/dense | Nonfinite cases, output/dense |
|---|---|---:|---:|---:|---:|---:|---:|
| 96 | new_head | 0.229112 | 1.098681 | 0.230294 | 1.098681 | 2/2 | 0/0 |
| 96 | frozen_head | 0.187207 | 0.854155 | 0.793456 | 1.217960 | 0/18 | 0/0 |
| 96 | dense_span | 0.208593 | 1.169623 | 0.208593 | 1.169623 | 2/2 | 0/0 |
| 96 | old_span | 0.380636 | 1.067531 | 0.731711 | 1.087581 | 2/6 | 0/0 |
| 128 | new_head | 0.148820 | 0.805816 | 0.150519 | 0.805816 | 0/0 | 0/0 |
| 128 | frozen_head | 0.120354 | 0.671404 | 0.689480 | 1.066292 | 0/4 | 0/0 |
| 128 | dense_span | 0.133863 | 0.883379 | 0.133863 | 0.883379 | 0/0 | 0/0 |
| 128 | old_span | 0.351307 | 0.903396 | 0.683071 | 0.992578 | 0/0 | 0/0 |

| Width | New head compared with / time measure | Paired median ratio | Largest-error ratio | Cases better | Ratios above two | Criterion passed |
|---|---|---:|---:|---:|---:|---|
| 96 | frozen_head_output | 1.228390 | 1.286279 | 5 | 0 | False |
| 96 | frozen_head_dense | 0.300551 | 0.902067 | 63 | 0 | True |
| 96 | dense_span_output | 1.088851 | 0.939346 | 17 | 0 | False |
| 96 | dense_span_dense | 1.094186 | 0.939346 | 17 | 0 | False |
| 128 | frozen_head_output | 1.246412 | 1.200195 | 10 | 1 | False |
| 128 | frozen_head_dense | 0.216553 | 0.755717 | 64 | 0 | True |
| 128 | dense_span_output | 1.072863 | 0.912197 | 18 | 0 | False |
| 128 | dense_span_dense | 1.072863 | 0.912197 | 16 | 0 | False |

| Width | Timed call | Median ms | Maximum ms | Ratio to frozen head | Timing outliers |
|---|---|---:|---:|---:|---:|
| 96 | new_head_output | 13.135420 | 13.583412 | 0.829329 | 0 |
| 96 | new_head_dense | 21.368086 | 21.630452 | 0.910942 | 0 |
| 96 | frozen_head_output | 15.838609 | 16.055948 | 1.000000 | 0 |
| 96 | frozen_head_dense | 23.457133 | 24.371248 | 1.000000 | 0 |
| 96 | dense_span_dense | 34.983503 | 35.261408 | 1.491380 | 0 |
| 96 | dense_span_output | 27.503014 | 27.671943 | 1.736454 | 0 |
| 96 | old_span_dense | 23.450514 | 23.867035 | 0.999718 | 0 |
| 96 | old_span_output | 15.906008 | 16.204084 | 1.004255 | 0 |
| 128 | new_head_output | 16.327181 | 16.837480 | 0.552496 | 0 |
| 128 | new_head_dense | 25.915098 | 26.272626 | 0.668349 | 0 |
| 128 | frozen_head_output | 29.551662 | 30.078193 | 1.000000 | 0 |
| 128 | frozen_head_dense | 38.774774 | 39.043107 | 1.000000 | 0 |
| 128 | dense_span_dense | 46.778089 | 47.138485 | 1.206405 | 0 |
| 128 | dense_span_output | 37.092320 | 37.680992 | 1.255169 | 0 |
| 128 | old_span_dense | 30.815306 | 31.020838 | 0.794726 | 0 |
| 128 | old_span_output | 21.550719 | 21.734173 | 0.729256 | 0 |

Width 96: selected new-head setting `{'M': 292, 'steps': 20, 'iters': 3}`. Maximum relative discrepancy between timed-call and cohort errors: 0.0.


Width 128: selected new-head setting `{'M': 292, 'steps': 20, 'iters': 3}`. Maximum relative discrepancy between timed-call and cohort errors: 0.0.


## Failures, retractions and limits

No failure has been recorded in the pulled runs.

An early mirror-script invocation failed during an overlapping script edit. The pinned-revision, serialized backup script repaired the backup; the retained diagnostic is `../runs/dhead-inputs/MIRROR-RETRY.txt`. Nonfatal CPU-affinity diagnostics are retained in the job logs and aggregates. The evaluation smoke used a mismatched-bank placeholder head solely to exercise code paths; its errors support no scientific claim.

No result has been retracted. This is a fixed training recipe and one bank, at one evaluation mesh. Errors are maxima over sampled times, not over continuous time. Initial errors, per-case arrays, nonfinite counts, error outliers, timing samples, and the individual decisions are retained in the aggregates and source JSONs. The two head systems differ in banks; the span and head systems also differ in test counts and numerical settings. Timing compares arms only within one job and GPU. Unfinished work remains provisional.

## Glossary

| Term or column | Plain-language meaning |
|---|---|
| Bank / POD | Fixed spatial functions obtained by principal-component decomposition of centred training fields. |
| Width | Number of spatial functions retained from the bank. |
| Head / latent code | Network mapping a small set of unknown coordinates into bank coefficients. |
| Centring | Translating a field to place its energy-weighted spatial centre at the same reference location. |
| Hidden width / linear skip | Number of network units in each hidden layer / a direct linear connection from the latent code to the output coefficients. |
| Span | All linear combinations of the bank functions; the solver finds all coefficients. |
| Dense / output | Every sampled time at the finer output interval / the original benchmark output times, excluding the initial time for trajectory errors. |
| Median / maximum error % | Middle / largest case error, expressed as a percentage of the initial field norm. |
| Paired median ratio | Middle value of the per-case new-head error divided by comparator error; below one favours the new head. |
| Largest-error ratio | Largest new-head error divided by largest comparator error. |
| Criterion passed | Paired median ratio below one and largest-error ratio at most one. |
| Cases better / ratios above two | Count with smaller new-head error / count where new-head error exceeds twice comparator error. |
| Nonfinite / cases above 1% | Failed numeric outputs / case errors exceeding one percent of the initial field norm. |
| M / tests | Number of smooth spatial functions used to measure the weak residual of the equations. |
| Weak residual | Mismatch in the differential equations after projecting onto smooth spatial test functions. |
| Steps / sweeps | Time advances / nonlinear solver updates at each advance. |
| Development / validation / held-out | Cases used to choose solver settings / training cases withheld from fitting / fresh cases used once after freezing. |
| Frozen | A model or setting fixed before held-out evaluation. |
| Control ratio | Retrained validation error divided by the stored original validation error. |
| GPU-seconds | Allocated elapsed seconds multiplied by allocated GPU count, including failures. |
| Median ms / maximum ms | Median across the case-level median warm-call runtimes / largest individual repetition, in milliseconds. |
| Timing outlier | A repetition exceeding twice its case median. |
| Warm call | A complete solver call after compilation, repeated warm-ups, and sustained device work to stabilise GPU clocks. |
| SHA256 / checksum | Content fingerprint used to detect changed or corrupted files. |
| f64 / highest | Double-precision arithmetic and the required matrix-multiplication precision setting. |
