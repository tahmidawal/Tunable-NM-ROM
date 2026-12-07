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

Pulled-job total: 8874 GPU-seconds (2.465000 GPU-hours). Budget: 144000 GPU-seconds. Pending jobs are not counted until accounting is pulled.

## Training and controls


| Width | Control validation median ratio | Control validation maximum ratio | Within registered tolerance |
|---|---:|---:|---|
| 96 | 1.00009087 | 0.99999942 | True |
| 128 | 1.00015592 | 1.00000213 | True |

## Failures, retractions and limits

No failure has been recorded in the pulled runs.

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
| Median ms / timing outlier | Middle warm-call runtime in milliseconds / a repetition exceeding twice its case median. |
| Warm call | A complete solver call after compilation, repeated warm-ups, and sustained device work to stabilise GPU clocks. |
| SHA256 / checksum | Content fingerprint used to detect changed or corrupted files. |
| f64 / highest | Double-precision arithmetic and the required matrix-multiplication precision setting. |
