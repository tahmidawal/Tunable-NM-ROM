# HOAT: held-out harder-family Navier–Stokes speed at dense times

Status: **provisional/incomplete**. This report compares the frozen heads with accuracy-matched classical solvers on the published held-out cohort; every result below is generated from retained run JSONs.

**Incomplete scope:** 0 head-accuracy settings and 2 head/grid timing combinations remain unmeasured. The full request requires 72 head settings and 288 matched-statistic rows; 276 rows are currently available.

## Results

Qualified ranges use only timing blocks passing the registered stability and output-agreement checks. Every-0.02 and every-0.01 rows are separate; these sample the trajectory and do not bound its continuous-time error.

| Scope | Error statistic | Output times | Every 0.01 | Every 0.02 |
|---|---|---|---|---|
| table | worst | 3.310–12.313× (54 rows); **provisional: scope incomplete** | 1.130–6.623× (48 rows); **provisional: scope incomplete** | 4.786–4.786× (3 rows); **provisional: scope incomplete** |
| table | median | 2.256–9.790× (54 rows); **provisional: scope incomplete** | 0.325–2.160× (48 rows); **provisional: scope incomplete** | 0.986–0.986× (3 rows); **provisional: scope incomplete** |
| all_requested | worst | 2.271–14.652× (72 rows); **provisional: scope incomplete** | 1.130–6.623× (48 rows); **provisional: scope incomplete** | 1.948–11.193× (18 rows); **provisional: scope incomplete** |
| all_requested | median | 1.815–9.790× (72 rows); **provisional: scope incomplete** | 0.325–2.160× (48 rows); **provisional: scope incomplete** | 0.750–2.997× (18 rows); **provisional: scope incomplete** |

All measured ranges over the active timing panels are retained below, including measurements that failed a registered timing check. Superseded technical runs, if any, are retained separately below. Unqualified rows are descriptive evidence and are not qualified speedup claims.

| Scope | Error statistic | Grid intervals | All measured speedups | Unqualified rows |
|---|---|---:|---|---:|
| table | worst | 5 | 3.310–12.313× (54 rows); **provisional: scope incomplete** | 0 |
| table | worst | 20 | 1.130–6.623× (48 rows); **provisional: scope incomplete** | 0 |
| table | worst | 10 | 4.786–4.786× (3 rows); **provisional: scope incomplete** | 0 |
| table | median | 5 | 2.256–9.790× (54 rows); **provisional: scope incomplete** | 0 |
| table | median | 20 | 0.325–2.160× (48 rows); **provisional: scope incomplete** | 0 |
| table | median | 10 | 0.986–0.986× (3 rows); **provisional: scope incomplete** | 0 |
| all_requested | worst | 5 | 2.271–14.652× (72 rows); **provisional: scope incomplete** | 0 |
| all_requested | worst | 20 | 1.130–6.623× (48 rows); **provisional: scope incomplete** | 0 |
| all_requested | worst | 10 | 1.948–11.193× (18 rows); **provisional: scope incomplete** | 0 |
| all_requested | median | 5 | 1.815–9.790× (72 rows); **provisional: scope incomplete** | 0 |
| all_requested | median | 20 | 0.325–2.160× (48 rows); **provisional: scope incomplete** | 0 |
| all_requested | median | 10 | 0.750–2.997× (18 rows); **provisional: scope incomplete** | 0 |

The table scope contains the six printed head rows. All requested settings also include fast width 64 and fast width 96. Accuracy comes from each model seed; timing always uses the seed-0 head on the same GPU as its comparator. Published speedup ranges instead used seed-specific timings for the two seeds passing all timing gates.

## Width breakdown

The following ranges separate width sixty-four from the larger widths, and give their union. Counts refer to seed–mesh–head rows. **Provisional: measurement coverage is incomplete.**

| Scope | Width subset | Matching statistic | Output times | Every 0.01 | Every 0.02 |
|---|---|---|---|---|---|
| table | width64 | worst | 3.824–7.814× (9 rows) | 5.750–5.750× (3 rows) | 4.786–4.786× (3 rows) |
| table | width64 | median | 2.256–4.597× (9 rows) | 1.393–1.393× (3 rows) | 0.986–0.986× (3 rows) |
| table | without_width64 | worst | 3.310–12.313× (45 rows) | 1.130–6.623× (45 rows) | unavailable |
| table | without_width64 | median | 2.571–9.790× (45 rows) | 0.325–2.160× (45 rows) | unavailable |
| table | all_widths | worst | 3.310–12.313× (54 rows) | 1.130–6.623× (48 rows) | 4.786–4.786× (3 rows) |
| table | all_widths | median | 2.256–9.790× (54 rows) | 0.325–2.160× (48 rows) | 0.986–0.986× (3 rows) |
| all_requested | width64 | worst | 2.271–13.903× (18 rows) | 5.750–5.750× (3 rows) | 4.786–11.193× (9 rows) |
| all_requested | width64 | median | 2.256–8.179× (18 rows) | 1.393–1.393× (3 rows) | 0.986–2.259× (9 rows) |
| all_requested | without_width64 | worst | 3.310–14.652× (54 rows) | 1.130–6.623× (45 rows) | 1.948–8.213× (9 rows) |
| all_requested | without_width64 | median | 1.815–9.790× (54 rows) | 0.325–2.160× (45 rows) | 0.750–2.997× (9 rows) |
| all_requested | all_widths | worst | 2.271–14.652× (72 rows) | 1.130–6.623× (48 rows) | 1.948–11.193× (18 rows) |
| all_requested | all_widths | median | 1.815–9.790× (72 rows) | 0.325–2.160× (48 rows) | 0.750–2.997× (18 rows) |

The mesh breakdown below uses all requested settings with qualified measurements. These ranges remain **provisional because width-64 timing coverage is incomplete**.

| Mesh | Matching statistic | Output times | Every 0.01 | Every 0.02 |
|---:|---|---|---|---|
| 64 | worst | 3.993–14.652× (24 rows) | 2.871–6.623× (18 rows) | 7.463–11.193× (6 rows) |
| 64 | median | 3.585–9.790× (24 rows) | 1.092–2.160× (18 rows) | 2.259–2.997× (6 rows) |
| 96 | worst | 5.138–10.969× (24 rows) | 1.848–3.477× (15 rows) | 3.821–5.551× (9 rows) |
| 96 | median | 3.341–6.185× (24 rows) | 0.541–0.956× (15 rows) | 0.986–1.387× (9 rows) |
| 128 | worst | 2.271–7.008× (24 rows) | 1.130–1.755× (15 rows) | 1.948–2.831× (3 rows) |
| 128 | median | 1.815–3.681× (24 rows) | 0.325–0.475× (15 rows) | 0.750–0.750× (3 rows) |

## Per-setting results

Speedups below include gate-failed measurements explicitly marked `unqualified`; those do not enter qualified ranges. Error columns are percentages. The dense grid is dictated by the frozen head step count.

| Mesh | Seed | Head | Dense Δt | Output worst % | Dense worst % | Output worst-match × | Dense worst-match × | Output median-match × | Dense median-match × | Timing qualification |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | 0 | r96_head | 0.01 | 0.5769 | 1.2275 | 12.313 | 4.753 | 6.865 | 1.768 | qualified |
| 64 | 0 | r96_head_fast | 0.02 | 0.9557 | 1.1720 | 14.652 | 8.213 | 6.124 | 2.997 | qualified |
| 64 | 0 | r128_head | 0.01 | 0.4392 | 1.0740 | 6.685 | 2.959 | 6.002 | 1.092 | qualified |
| 64 | 0 | r128_head_fast | 0.01 | 0.5164 | 1.0791 | 10.904 | 4.164 | 8.840 | 1.536 | qualified |
| 64 | 0 | r192_head | 0.01 | 0.2830 | 0.7455 | 6.005 | 2.871 | 3.585 | 1.237 | qualified |
| 64 | 0 | r192_head_fast | 0.01 | 0.3526 | 0.8052 | 10.480 | 5.011 | 7.723 | 2.160 | qualified |
| 64 | 0 | r64_head | 0.01 | 1.3107 | 1.4167 | 7.814 | 5.750 | 4.597 | 1.393 | qualified |
| 64 | 0 | r64_head_fast | 0.02 | 1.4758 | 1.5579 | 13.903 | 11.193 | 8.179 | 2.259 | qualified |
| 96 | 0 | r96_head | 0.01 | 0.6384 | 1.1982 | 9.458 | 3.477 | 4.255 | 0.809 | qualified |
| 96 | 0 | r96_head_fast | 0.02 | 1.0154 | 1.1293 | 7.813 | 5.551 | 3.341 | 1.387 | qualified |
| 96 | 0 | r128_head | 0.01 | 0.5001 | 0.9994 | 6.884 | 2.324 | 4.223 | 0.541 | qualified |
| 96 | 0 | r128_head_fast | 0.01 | 0.5639 | 1.0518 | 10.969 | 2.957 | 6.068 | 0.688 | qualified |
| 96 | 0 | r192_head | 0.01 | 0.3468 | 0.7722 | 6.132 | 2.199 | 4.555 | 0.720 | qualified |
| 96 | 0 | r192_head_fast | 0.01 | 0.3854 | 0.7947 | 9.958 | 2.456 | 5.157 | 0.956 | qualified |
| 96 | 0 | r64_head | 0.02 | 1.4731 | 1.5615 | 7.072 | 4.786 | 4.176 | 0.986 | qualified |
| 96 | 0 | r64_head_fast | 0.02 | 1.5330 | 1.6032 | 7.174 | 4.862 | 4.236 | 1.001 | qualified |
| 128 | 0 | r96_head | 0.01 | 0.6160 | 1.1990 | 7.008 | 1.755 | 2.622 | 0.430 | qualified |
| 128 | 0 | r96_head_fast | 0.02 | 0.9213 | 1.1110 | 5.337 | 2.831 | 1.815 | 0.750 | qualified |
| 128 | 0 | r128_head | 0.01 | 0.5249 | 1.0755 | 5.430 | 1.326 | 3.267 | 0.325 | qualified |
| 128 | 0 | r128_head_fast | 0.01 | 0.5863 | 1.0688 | 6.179 | 1.451 | 3.606 | 0.355 | qualified |
| 128 | 0 | r192_head | 0.01 | 0.3545 | 0.7367 | 3.452 | 1.130 | 2.571 | 0.361 | qualified |
| 128 | 0 | r192_head_fast | 0.01 | 0.4549 | 0.7879 | 5.180 | 1.193 | 3.080 | 0.475 | qualified |
| 128 | 0 | r64_head | 0.02 | 1.4699 | 1.4827 | 3.824 | pending | 2.256 | pending | unqualified/pending |
| 128 | 0 | r64_head_fast | 0.02 | 1.5700 | 1.5700 | 3.848 | pending | 2.271 | pending | unqualified/pending |
| 64 | 1 | r64_head | 0.01 | 1.1710 | 1.3761 | 7.814 | 5.750 | 4.597 | 1.393 | qualified |
| 64 | 1 | r64_head_fast | 0.02 | 1.3802 | 1.5496 | 13.903 | 11.193 | 8.179 | 2.259 | qualified |
| 64 | 1 | r96_head | 0.01 | 0.6825 | 1.2104 | 11.307 | 4.753 | 6.865 | 1.768 | qualified |
| 64 | 1 | r96_head_fast | 0.02 | 0.9887 | 1.1727 | 14.652 | 8.213 | 6.124 | 2.997 | qualified |
| 64 | 1 | r128_head | 0.01 | 0.4151 | 0.9762 | 6.836 | 4.707 | 6.138 | 1.092 | qualified |
| 64 | 1 | r128_head_fast | 0.01 | 0.4867 | 0.9755 | 10.904 | 6.623 | 9.790 | 1.536 | qualified |
| 64 | 1 | r192_head | 0.01 | 0.3442 | 0.7095 | 4.866 | 2.871 | 3.585 | 1.237 | qualified |
| 64 | 1 | r192_head_fast | 0.01 | 0.3954 | 0.7068 | 8.600 | 5.011 | 7.723 | 2.160 | qualified |
| 96 | 1 | r64_head | 0.02 | 1.4516 | 1.5772 | 7.072 | 4.786 | 4.176 | 0.986 | qualified |
| 96 | 1 | r64_head_fast | 0.02 | 1.5405 | 1.6024 | 7.174 | 4.862 | 4.236 | 1.001 | qualified |
| 96 | 1 | r96_head | 0.01 | 0.6487 | 1.2185 | 9.458 | 3.477 | 6.185 | 0.809 | qualified |
| 96 | 1 | r96_head_fast | 0.02 | 0.9931 | 1.2708 | 8.653 | 3.821 | 3.827 | 1.387 | qualified |
| 96 | 1 | r128_head | 0.01 | 0.4340 | 0.9780 | 8.154 | 2.581 | 4.223 | 0.541 | qualified |
| 96 | 1 | r128_head_fast | 0.01 | 0.5186 | 1.0222 | 10.969 | 2.957 | 6.068 | 0.688 | qualified |
| 96 | 1 | r192_head | 0.01 | 0.3768 | 0.7397 | 5.843 | 2.304 | 4.555 | 0.720 | qualified |
| 96 | 1 | r192_head_fast | 0.01 | 0.4199 | 0.7502 | 9.958 | 3.060 | 5.157 | 0.956 | qualified |
| 128 | 1 | r64_head | 0.02 | 1.4258 | 1.5168 | 3.824 | pending | 2.256 | pending | unqualified/pending |
| 128 | 1 | r64_head_fast | 0.02 | 1.5107 | 1.5337 | 3.848 | pending | 2.271 | pending | unqualified/pending |
| 128 | 1 | r96_head | 0.01 | 0.6826 | 1.2430 | 5.866 | 1.755 | 2.622 | 0.430 | qualified |
| 128 | 1 | r96_head_fast | 0.02 | 1.0158 | 1.2393 | 4.329 | 2.831 | 2.082 | 0.750 | qualified |
| 128 | 1 | r128_head | 0.01 | 0.4451 | 1.0227 | 6.476 | 1.326 | 3.267 | 0.325 | qualified |
| 128 | 1 | r128_head_fast | 0.01 | 0.4659 | 1.0221 | 6.907 | 1.451 | 3.606 | 0.355 | qualified |
| 128 | 1 | r192_head | 0.01 | 0.3573 | 0.7146 | 3.452 | 1.130 | 2.571 | 0.361 | qualified |
| 128 | 1 | r192_head_fast | 0.01 | 0.4333 | 0.7348 | 5.967 | 1.485 | 3.080 | 0.475 | qualified |
| 64 | 2 | r64_head | 0.01 | 1.3562 | 1.4950 | 7.814 | 5.750 | 4.597 | 1.393 | qualified |
| 64 | 2 | r64_head_fast | 0.02 | 1.7041 | 1.7780 | 9.575 | 7.463 | 8.179 | 2.259 | qualified |
| 64 | 2 | r96_head | 0.01 | 0.7466 | 1.1955 | 9.983 | 4.753 | 6.865 | 1.768 | qualified |
| 64 | 2 | r96_head_fast | 0.02 | 1.0579 | 1.1966 | 10.076 | 8.213 | 6.124 | 2.997 | qualified |
| 64 | 2 | r128_head | 0.01 | 0.5995 | 1.0899 | 6.685 | 2.959 | 6.002 | 1.092 | qualified |
| 64 | 2 | r128_head_fast | 0.01 | 0.6675 | 1.0950 | 10.013 | 4.164 | 8.840 | 1.536 | qualified |
| 64 | 2 | r192_head | 0.01 | 0.3867 | 0.7606 | 3.993 | 2.871 | 3.585 | 1.237 | qualified |
| 64 | 2 | r192_head_fast | 0.01 | 0.4792 | 0.7693 | 8.410 | 5.011 | 7.723 | 2.160 | qualified |
| 96 | 2 | r64_head | 0.02 | 1.6116 | 1.6145 | 7.072 | 4.786 | 4.176 | 0.986 | qualified |
| 96 | 2 | r64_head_fast | 0.02 | 1.7484 | 1.7484 | 7.174 | 4.862 | 4.236 | 1.001 | qualified |
| 96 | 2 | r96_head | 0.01 | 0.7847 | 1.2065 | 7.601 | 3.477 | 4.255 | 0.809 | qualified |
| 96 | 2 | r96_head_fast | 0.02 | 1.0382 | 1.2074 | 7.813 | 5.551 | 3.341 | 1.387 | qualified |
| 96 | 2 | r128_head | 0.01 | 0.6214 | 1.0543 | 5.138 | 2.324 | 4.223 | 0.541 | qualified |
| 96 | 2 | r128_head_fast | 0.01 | 0.6766 | 1.0785 | 8.187 | 2.957 | 6.068 | 0.688 | qualified |
| 96 | 2 | r192_head | 0.01 | 0.4143 | 0.7810 | 5.843 | 1.848 | 4.555 | 0.720 | qualified |
| 96 | 2 | r192_head_fast | 0.01 | 0.4659 | 0.8026 | 8.407 | 2.456 | 5.157 | 0.956 | qualified |
| 128 | 2 | r64_head | 0.02 | 1.6941 | 1.6941 | 3.824 | pending | 2.256 | pending | unqualified/pending |
| 128 | 2 | r64_head_fast | 0.02 | 2.0753 | 2.0753 | 2.271 | pending | 2.271 | pending | unqualified/pending |
| 128 | 2 | r96_head | 0.01 | 0.8189 | 1.2051 | 4.704 | 1.755 | 2.622 | 0.430 | qualified |
| 128 | 2 | r96_head_fast | 0.02 | 1.1025 | 1.2562 | 4.329 | 1.948 | 2.065 | 0.750 | qualified |
| 128 | 2 | r128_head | 0.01 | 0.6379 | 1.0633 | 4.074 | 1.326 | 2.997 | 0.325 | qualified |
| 128 | 2 | r128_head_fast | 0.01 | 0.6889 | 1.0618 | 5.005 | 1.451 | 3.681 | 0.355 | qualified |
| 128 | 2 | r192_head | 0.01 | 0.4242 | 0.7531 | 3.310 | 1.130 | 2.571 | 0.361 | qualified |
| 128 | 2 | r192_head_fast | 0.01 | 0.4679 | 0.7817 | 5.180 | 1.419 | 3.080 | 0.475 | qualified |

The aggregates file retains each selected solver, target error, eligible count, complete candidate shortlist, per-case ratios and timing job. Raw summaries retain every timing repetition, all timing attempts and each per-time error.

## Accuracy distributions and exclusions

Error ranges below span the available head settings. Each median or worst error is computed across cases after taking the maximum over scored evolved times. Nonfinite and above-one counts refer to case–head pairs; an infinite error is counted in both columns. The two dense grids contain different subsets of heads.

| Grid intervals | Head settings | Median error range % | Worst error range % | Nonfinite pairs | Above-one pairs |
|---:|---:|---|---|---:|---:|
| 5 | 72 | 0.0642–0.5628 | 0.2830–2.0753 | 0 | 0 |
| 20 | 48 | 0.4370–0.9884 | 0.7068–1.4950 | 0 | 0 |
| 10 | 24 | 0.7432–1.1137 | 1.1110–2.0753 | 0 | 0 |

Classical configurations excluded by the registered stability filter are retained in the raw results. These exclusions are numerical solver failures, separate from technical job failures.

| Evaluation mesh | Grid intervals | Compatible configurations | Stable configurations | Nonfinite configurations | Finite but worst error above one |
|---:|---:|---:|---:|---:|---:|
| 64 | 5 | 450 | 285 | 130 | 35 |
| 64 | 20 | 255 | 206 | 47 | 2 |
| 64 | 10 | 375 | 265 | 92 | 18 |
| 96 | 5 | 450 | 285 | 130 | 35 |
| 96 | 20 | 255 | 206 | 47 | 2 |
| 96 | 10 | 375 | 265 | 92 | 18 |
| 128 | 5 | 450 | 285 | 130 | 35 |
| 128 | 20 | 255 | 206 | 47 | 2 |
| 128 | 10 | 375 | 265 | 92 | 18 |

## Reproduction controls

- Maximum dense-reference reproduction gap: 0 (required below $10^{-8}$).
- Maximum head error-value discrepancy from the published output-time evaluations: $3.843714\times10^{-15}$. Reproduction check on the 72 available settings: True.
- Run provenance, GPU/precision, reference-manifest, normal-exit and warning checks: 51 of 51 available summaries passed.
- Completed coverage: 9 seed/mesh model panels, 450 classical configurations, 16 timing blocks (15 active and 1 superseded).

| Mesh | Seed | Head | Published speedup × | Current output speedup × | Current / published | Published timing gate |
|---:|---:|---|---:|---:|---:|---|
| 64 | 0 | r96_head | 11.716 | 12.313 | 1.051 | True |
| 64 | 0 | r96_head_fast | 13.566 | 14.652 | 1.080 | True |
| 64 | 0 | r128_head | 6.546 | 6.685 | 1.021 | True |
| 64 | 0 | r128_head_fast | 10.441 | 10.904 | 1.044 | True |
| 64 | 0 | r192_head | 5.928 | 6.005 | 1.013 | True |
| 64 | 0 | r192_head_fast | 10.164 | 10.480 | 1.031 | True |
| 64 | 0 | r64_head | 6.930 | 7.814 | 1.128 | True |
| 64 | 0 | r64_head_fast | 11.948 | 13.903 | 1.164 | True |
| 96 | 0 | r96_head | 9.537 | 9.458 | 0.992 | True |
| 96 | 0 | r96_head_fast | 7.677 | 7.813 | 1.018 | True |
| 96 | 0 | r128_head | 6.980 | 6.884 | 0.986 | True |
| 96 | 0 | r128_head_fast | 10.910 | 10.969 | 1.005 | True |
| 96 | 0 | r192_head | 6.164 | 6.132 | 0.995 | True |
| 96 | 0 | r192_head_fast | 10.008 | 9.958 | 0.995 | True |
| 96 | 0 | r64_head | 6.392 | 7.072 | 1.106 | True |
| 96 | 0 | r64_head_fast | 6.496 | 7.174 | 1.104 | True |
| 128 | 0 | r96_head | 6.928 | 7.008 | 1.011 | True |
| 128 | 0 | r96_head_fast | 5.246 | 5.337 | 1.017 | True |
| 128 | 0 | r128_head | 5.345 | 5.430 | 1.016 | True |
| 128 | 0 | r128_head_fast | 6.057 | 6.179 | 1.020 | True |
| 128 | 0 | r192_head | 3.437 | 3.452 | 1.005 | True |
| 128 | 0 | r192_head_fast | 5.123 | 5.180 | 1.011 | True |
| 128 | 0 | r64_head | 3.642 | 3.824 | 1.050 | True |
| 128 | 0 | r64_head_fast | 3.669 | 3.848 | 1.049 | True |
| 64 | 1 | r64_head | 6.612 | 7.814 | 1.182 | False |
| 64 | 1 | r64_head_fast | 11.404 | 13.903 | 1.219 | False |
| 64 | 1 | r96_head | 10.254 | 11.307 | 1.103 | False |
| 64 | 1 | r96_head_fast | 13.074 | 14.652 | 1.121 | False |
| 64 | 1 | r128_head | 6.352 | 6.836 | 1.076 | False |
| 64 | 1 | r128_head_fast | 9.790 | 10.904 | 1.114 | False |
| 64 | 1 | r192_head | 4.698 | 4.866 | 1.036 | False |
| 64 | 1 | r192_head_fast | 8.005 | 8.600 | 1.074 | False |
| 96 | 1 | r64_head | 6.286 | 7.072 | 1.125 | False |
| 96 | 1 | r64_head_fast | 6.375 | 7.174 | 1.125 | False |
| 96 | 1 | r96_head | 9.147 | 9.458 | 1.034 | False |
| 96 | 1 | r96_head_fast | 8.311 | 8.653 | 1.041 | False |
| 96 | 1 | r128_head | 8.109 | 8.154 | 1.006 | False |
| 96 | 1 | r128_head_fast | 10.642 | 10.969 | 1.031 | False |
| 96 | 1 | r192_head | 5.835 | 5.843 | 1.001 | False |
| 96 | 1 | r192_head_fast | 9.786 | 9.958 | 1.018 | False |
| 128 | 1 | r64_head | 3.737 | 3.824 | 1.023 | True |
| 128 | 1 | r64_head_fast | 3.758 | 3.848 | 1.024 | True |
| 128 | 1 | r96_head | 5.744 | 5.866 | 1.021 | True |
| 128 | 1 | r96_head_fast | 4.307 | 4.329 | 1.005 | True |
| 128 | 1 | r128_head | 6.294 | 6.476 | 1.029 | True |
| 128 | 1 | r128_head_fast | 6.857 | 6.907 | 1.007 | True |
| 128 | 1 | r192_head | 3.440 | 3.452 | 1.003 | True |
| 128 | 1 | r192_head_fast | 5.898 | 5.967 | 1.012 | True |
| 64 | 2 | r64_head | 6.868 | 7.814 | 1.138 | True |
| 64 | 2 | r64_head_fast | 8.413 | 9.575 | 1.138 | True |
| 64 | 2 | r96_head | 9.370 | 9.983 | 1.065 | True |
| 64 | 2 | r96_head_fast | 9.259 | 10.076 | 1.088 | True |
| 64 | 2 | r128_head | 6.344 | 6.685 | 1.054 | True |
| 64 | 2 | r128_head_fast | 9.368 | 10.013 | 1.069 | True |
| 64 | 2 | r192_head | 3.899 | 3.993 | 1.024 | True |
| 64 | 2 | r192_head_fast | 7.993 | 8.410 | 1.052 | True |
| 96 | 2 | r64_head | 6.537 | 7.072 | 1.082 | True |
| 96 | 2 | r64_head_fast | 6.605 | 7.174 | 1.086 | True |
| 96 | 2 | r96_head | 7.558 | 7.601 | 1.006 | True |
| 96 | 2 | r96_head_fast | 7.761 | 7.813 | 1.007 | True |
| 96 | 2 | r128_head | 5.155 | 5.138 | 0.997 | True |
| 96 | 2 | r128_head_fast | 8.041 | 8.187 | 1.018 | True |
| 96 | 2 | r192_head | 5.857 | 5.843 | 0.998 | True |
| 96 | 2 | r192_head_fast | 8.336 | 8.407 | 1.009 | True |
| 128 | 2 | r64_head | 3.711 | 3.824 | 1.031 | True |
| 128 | 2 | r64_head_fast | 2.328 | 2.271 | 0.975 | True |
| 128 | 2 | r96_head | 4.652 | 4.704 | 1.011 | True |
| 128 | 2 | r96_head_fast | 4.347 | 4.329 | 0.996 | True |
| 128 | 2 | r128_head | 3.961 | 4.074 | 1.029 | True |
| 128 | 2 | r128_head_fast | 4.880 | 5.005 | 1.026 | True |
| 128 | 2 | r192_head | 3.264 | 3.310 | 1.014 | True |
| 128 | 2 | r192_head_fast | 5.141 | 5.180 | 1.008 | True |

The comparison below uses available qualified printed-table rows. Seed 0 is the direct timing control; the paper-seed set additionally includes seed 2, whose new timing uses the seed-0 head as requested. These are descriptive ratios, with no reproduction pass/fail bar for speedup.

| Control subset | Available rows | Minimum current / published | Median current / published | Maximum current / published |
|---|---:|---:|---:|---:|
| seed0_table | 18 | 0.986 | 1.015 | 1.128 |
| paper_seeds_table | 36 | 0.986 | 1.019 | 1.138 |

Published printed-row worst-matched range from the retained original comparison JSONs: 3.264–11.716× (36 rows). The corresponding current range, including all requested error seeds and using seed-zero timing, is 3.310–12.313× (54 rows). **Provisional: current scope incomplete.**

Classical output-time control: maximum error-value gap on jointly finite cases with error at most one is $1.064245\times10^{-11}$. Unstable/nonfinite configurations are retained in the aggregates rather than treated as matching candidates.

Dense calibration control: 2 complete allocations; 1413 of 1413 stable configuration/evaluation-mesh checks passed. Maximum timed-output error-value discrepancy is $1.504030\times10^{-8}$.

| Timing job | Mesh | Grid intervals | Group | Retained attempts | Callables | Samples per callable | Stability gate | Output agreement | Same-job error gap |
|---:|---:|---:|---|---:|---:|---|---|---|---:|
| 7947698 | 128 | 10 | core | 1 | 14 | 72 | True | True | 0 |
| 7948634 | 128 | 10 | parent (superseded) | 3 | 16 | 72 | False | True | 0 |
| 7947568 | 128 | 20 | core | 1 | 27 | 72 | True | True | 0 |
| 7947138 | 128 | 5 | core | 1 | 45 | 72 | True | True | 0 |
| 7948633 | 128 | 5 | parent | 1 | 12 | 72 | True | True | 0 |
| 7947688 | 64 | 10 | core | 1 | 10 | 72 | True | True | 0 |
| 7948626 | 64 | 10 | parent | 1 | 13 | 72 | True | True | 0 |
| 7947566 | 64 | 20 | core | 1 | 21 | 72 | True | True | 0 |
| 7948629 | 64 | 20 | parent | 1 | 9 | 72 | True | True | 0 |
| 7947136 | 64 | 5 | core | 1 | 32 | 72 | True | True | 0 |
| 7948625 | 64 | 5 | parent | 1 | 11 | 72 | True | True | 0 |
| 7947697 | 96 | 10 | core | 1 | 13 | 72 | True | True | 0 |
| 7948632 | 96 | 10 | parent | 1 | 13 | 72 | True | True | 0 |
| 7947567 | 96 | 20 | core | 1 | 28 | 72 | True | True | 0 |
| 7947137 | 96 | 5 | core | 1 | 44 | 72 | True | True | 0 |
| 7948631 | 96 | 5 | parent | 1 | 13 | 72 | True | True | 0 |

Registered stability checks that rejected timing attempts are listed below. Every repetition and sentinel measurement from those attempts remains in the raw summaries. The driver stops at the first passing attempt, or after the registered maximum; final qualification and speedups use the final retained attempt.

| Job | Attempt | Timing case | Callable | Inside / before | End / before |
|---:|---:|---:|---|---:|---:|
| 7948634 | 1 | 32 | SOLVE|cnab2|64|50 | 1.033380 | 1.265187 |
| 7948634 | 1 | 32 | SOLVE|cnab2|128|140 | 1.011148 | 1.114442 |
| 7948634 | 1 | 48 | SOLVE|cnab2|64|50 | 0.810919 | 1.030027 |
| 7948634 | 1 | 64 | r64_head | 0.985343 | 1.139820 |
| 7948634 | 1 | 64 | SOLVE|cnab2|64|50 | 0.833094 | 0.999954 |
| 7948634 | 1 | 80 | r64_head | 0.931555 | 1.119704 |
| 7948634 | 1 | 80 | SOLVE|cnab2|64|50 | 0.742904 | 0.973694 |
| 7948634 | 1 | 96 | r64_head | 0.985560 | 1.180913 |
| 7948634 | 1 | 96 | SOLVE|cnab2|64|50 | 0.773278 | 1.023521 |
| 7948634 | 1 | 112 | r64_head | 0.972179 | 1.158850 |
| 7948634 | 1 | 112 | SOLVE|cnab2|64|50 | 0.777482 | 0.986714 |
| 7948634 | 2 | 0 | r64_head | 0.977820 | 1.174451 |
| 7948634 | 2 | 0 | SOLVE|cnab2|64|50 | 0.753040 | 1.029843 |
| 7948634 | 2 | 16 | r64_head | 0.955616 | 1.150947 |
| 7948634 | 2 | 16 | SOLVE|cnab2|64|50 | 0.869375 | 1.047227 |
| 7948634 | 2 | 32 | r64_head | 0.957643 | 1.109910 |
| 7948634 | 2 | 32 | SOLVE|cnab2|64|50 | 0.755070 | 0.992269 |
| 7948634 | 2 | 48 | r64_head | 0.971538 | 1.210841 |
| 7948634 | 2 | 48 | SOLVE|cnab2|64|50 | 0.786175 | 1.070806 |
| 7948634 | 2 | 64 | r64_head | 0.967122 | 1.145204 |
| 7948634 | 2 | 64 | SOLVE|cnab2|64|50 | 0.782904 | 1.003918 |
| 7948634 | 2 | 80 | r64_head | 0.972670 | 1.143597 |
| 7948634 | 2 | 80 | SOLVE|cnab2|64|50 | 0.829891 | 1.026817 |
| 7948634 | 2 | 96 | r64_head | 0.952296 | 1.131383 |
| 7948634 | 2 | 96 | SOLVE|cnab2|64|50 | 0.807920 | 0.946961 |
| 7948634 | 2 | 112 | r64_head | 0.955095 | 1.170347 |
| 7948634 | 2 | 112 | SOLVE|cnab2|64|50 | 0.758382 | 1.083757 |
| 7948634 | 3 | 0 | r64_head | 0.956633 | 1.155558 |
| 7948634 | 3 | 0 | SOLVE|cnab2|64|50 | 0.750485 | 1.017176 |
| 7948634 | 3 | 16 | r64_head | 0.963781 | 1.128581 |
| 7948634 | 3 | 16 | SOLVE|cnab2|64|50 | 0.807248 | 1.029065 |
| 7948634 | 3 | 32 | SOLVE|cnab2|64|50 | 0.768511 | 0.950387 |
| 7948634 | 3 | 48 | r64_head | 0.936813 | 1.159694 |
| 7948634 | 3 | 48 | SOLVE|cnab2|64|50 | 0.705226 | 0.974766 |
| 7948634 | 3 | 64 | r64_head | 0.962807 | 1.107637 |
| 7948634 | 3 | 64 | SOLVE|cnab2|64|50 | 0.786626 | 0.987141 |
| 7948634 | 3 | 80 | r64_head | 0.993099 | 1.117066 |
| 7948634 | 3 | 80 | SOLVE|cnab2|64|50 | 0.765313 | 1.005325 |
| 7948634 | 3 | 96 | r64_head | 0.984693 | 1.182125 |
| 7948634 | 3 | 96 | SOLVE|cnab2|64|50 | 0.769340 | 1.037437 |
| 7948634 | 3 | 112 | r64_head | 0.975495 | 1.134702 |
| 7948634 | 3 | 112 | SOLVE|cnab2|64|50 | 0.765379 | 0.963282 |

## Technical timing replacements

The following disposition was committed before its replacement allocation. The replacement retains the exact frozen configuration, error targets, candidate set, cases, repetitions, checks and stopping rule. Primary ranges use the designated replacement; original failed measurements are preserved here and in their complete raw summaries. Selection is by the registered technical disposition, never by the speedup magnitude.

- `hoat-timing-n128-b10-parent` (job 7948634) is superseded by `hoat-timing-n128-b10-parent-retry1`. All 3 registered attempts failed runtime-stability gates while every output-agreement check passed. Amendment 5 preregistered one unchanged-panel replacement on an A100 forty-GB GPU, independently of the speedup magnitude.

| Original job | Mesh | Grid intervals | Error seed | Head | Matching statistic | Measured speedup × | Qualified |
|---:|---:|---:|---:|---|---|---:|---|
| 7948634 | 128 | 10 | 0 | r64_head | worst | 2.499 | False |
| 7948634 | 128 | 10 | 0 | r64_head | median | 0.621 | False |
| 7948634 | 128 | 10 | 0 | r64_head_fast | worst | 2.507 | False |
| 7948634 | 128 | 10 | 0 | r64_head_fast | median | 0.623 | False |
| 7948634 | 128 | 10 | 1 | r64_head | worst | 2.499 | False |
| 7948634 | 128 | 10 | 1 | r64_head | median | 0.621 | False |
| 7948634 | 128 | 10 | 1 | r64_head_fast | worst | 2.507 | False |
| 7948634 | 128 | 10 | 1 | r64_head_fast | median | 0.623 | False |
| 7948634 | 128 | 10 | 2 | r64_head | worst | 2.499 | False |
| 7948634 | 128 | 10 | 2 | r64_head | median | 0.621 | False |
| 7948634 | 128 | 10 | 2 | r64_head_fast | worst | 1.580 | False |
| 7948634 | 128 | 10 | 2 | r64_head_fast | median | 0.623 | False |

## Method and limits

Reference, input hashes, frozen settings, scoring grids and deterministic matching are specified in [the protocol](../HOAT-PROTOCOL.md). The error for each case is the largest relative field error over scored evolved times, normalised by the initial reference norm. Worst matching compares maxima over cases; median matching compares medians over cases and does not require the comparator to match the head’s worst case. Every timing callable returns the complete trajectory at the scored times, with solve-only output left on its native mesh.

Dense-time matching restricts the published step counts to those that hit the requested times exactly. It does not interpolate or retune a solver. The full output-time ladder is retained. As in the paper, a preliminary timing shortlist precedes the final interleaved measurement; therefore “fastest” refers to the measured registered shortlist, not an exhaustive same-job timing of every eligible configuration. Preliminary times never enter the final ratios.

Changes between the output and dense columns combine denser error sampling, the temporal-compatibility filter on the ladder, and the cost of returning more states. They do not isolate the effect of error sampling alone.

The published block additionally contained span controls and end-to-end transfer calls. HOAT times heads and solve-only classical calls. Changes in block composition, seed-0 timing for all accuracy seeds, GPU type and current timing variation can change the output-time speedup control even when errors reproduce. Timings across different jobs are never divided. No new held-out cohort is claimed, no model is retrained, and this descriptive test does not establish physical-reference convergence beyond the given discrete reference.

Amendment 3 registered disjoint core and parent timing groups while access to the original seed-0 width-64 inputs was pending. The user subsequently authorized those exact inputs read-only, and the development parent-model smoke passed before the remaining held-out runs. Each arm and its candidate solvers remain in the same timing allocation. This further changes timing-block composition; all groups and job ids are retained, and missing arms cannot produce a complete coverage status.

Amendment 4 withdraws the initial plan to rank dense-grid candidates using preliminary times from different solver-mesh jobs. Instead, each dense grid has one complete-ladder calibration allocation. The superseded preliminary arrays remain archived and never enter candidate ranking or a reported speedup. Calibration ranks candidates; final ratios still come from the joint head–solver timing allocation.

## Failures and retained evidence

- hoat-smoke: incomplete driver output
- hoat-timing-n128-b10-parent: timing stability gate failed after all retained attempts
- hoat-smoke: JAX rejects a Python list as a multidimensional array index; replace frame_indices with an integer NumPy array. Reference regeneration succeeded; no held-out evaluation occurred.
- hoat-smoke: scheduler FAILED

The following jobs logged a host CPU-affinity warning from `hwloc_set_cpubind`. This is retained as a runtime limitation; the registered GPU-backend, precision, accuracy and timing-gate checks are assessed separately above.

- `hoat-timing-n128-b5-parent`, job 7948633: `E1206 22:33:46.813968  989454 numa_hwloc.cc:121] Call to hwloc_set_cpubind() failed: Invalid argument [22]`
- `hoat-timing-n128-b5-parent`, job 7948633: `E1206 22:33:49.022668  989506 numa_hwloc.cc:121] Call to hwloc_set_cpubind() failed: Invalid argument [22]`
- `hoat-timing-n64-b10-parent`, job 7948626: `E1206 22:25:50.296816  986852 numa_hwloc.cc:121] Call to hwloc_set_cpubind() failed: Invalid argument [22]`
- `hoat-timing-n64-b10-parent`, job 7948626: `E1206 22:25:54.825895  986904 numa_hwloc.cc:121] Call to hwloc_set_cpubind() failed: Invalid argument [22]`
- `hoat-timing-n96-b5-parent`, job 7948631: `E1206 22:29:14.468311  988118 numa_hwloc.cc:121] Call to hwloc_set_cpubind() failed: Invalid argument [22]`
- `hoat-timing-n96-b5-parent`, job 7948631: `E1206 22:29:16.581328  988170 numa_hwloc.cc:121] Call to hwloc_set_cpubind() failed: Invalid argument [22]`

No scientific result has been retracted by this lane. Incomplete or gate-failed results are not promoted to qualified findings.

## GPU accounting

Allocated total: 41200 GPU-seconds (11.444444 GPU-hours); budget 144000 GPU-seconds.

| Run | Job | GPU | State | Allocated GPU-seconds |
|---|---:|---|---|---:|
| hoat-smoke | 7945935 | NVIDIA A100 80GB PCIe, GPU-fe5316fb-35a6-78ef-4c0b-da5c343c936d | FAILED | 39 |
| hoat-smoke-retry1 | 7946081 | NVIDIA H100 PCIe, GPU-10ec25f0-2cb4-3d34-3750-0df3fc71a903 | COMPLETED | 92 |
| hoat-timing-smoke | 7946272 | NVIDIA H200, GPU-93cde72e-530a-28e4-b459-8d7c676b7427 | COMPLETED | 40 |
| hoat-references | 7946273 | NVIDIA A100-PCIE-40GB, GPU-8a572221-60c1-d410-3f70-9d1d435abe8b | COMPLETED | 2540 |
| hoat-ladder-m32 | 7946347 | NVIDIA A100-PCIE-40GB, GPU-fadb6298-2f35-eafe-4e6a-27c8b618b26a | COMPLETED | 569 |
| hoat-ladder-m40 | 7946348 | NVIDIA H200, GPU-93cde72e-530a-28e4-b459-8d7c676b7427 | COMPLETED | 517 |
| hoat-ladder-m48 | 7946349 | NVIDIA A100-PCIE-40GB, GPU-739363f0-b3e6-5b3d-e38a-0e650e0cb013 | COMPLETED | 757 |
| hoat-ladder-m56 | 7946350 | NVIDIA A100-PCIE-40GB, GPU-bb4e19ff-0892-5a5e-3ae1-260b08a89f57 | COMPLETED | 845 |
| hoat-ladder-m64 | 7946351 | NVIDIA A100 80GB PCIe, GPU-c166dee7-f138-fc72-533f-4bfaee778a5c | COMPLETED | 838 |
| hoat-ladder-m72 | 7946352 | NVIDIA A100 80GB PCIe, GPU-4d93df32-aec8-40bc-f107-d8fc98bdf033 | COMPLETED | 938 |
| hoat-ladder-m80 | 7946353 | NVIDIA A100-PCIE-40GB, GPU-2fc936dd-00cf-5e71-6e66-7ab04fc8ac30 | COMPLETED | 1277 |
| hoat-ladder-m88 | 7946354 | NVIDIA H200, GPU-93cde72e-530a-28e4-b459-8d7c676b7427 | COMPLETED | 772 |
| hoat-ladder-m96 | 7946355 | NVIDIA H100 PCIe, GPU-10ec25f0-2cb4-3d34-3750-0df3fc71a903 | COMPLETED | 1421 |
| hoat-ladder-m100 | 7946356 | NVIDIA A100 80GB PCIe, GPU-ef0906da-ee15-780e-c19b-39842e183c5c | COMPLETED | 1716 |
| hoat-ladder-m104 | 7946357 | NVIDIA A100-PCIE-40GB, GPU-a840f593-3e39-4ee0-681d-f3898b49b09b | COMPLETED | 2585 |
| hoat-ladder-m108 | 7946359 | NVIDIA A100-PCIE-40GB, GPU-bb4e19ff-0892-5a5e-3ae1-260b08a89f57 | COMPLETED | 2726 |
| hoat-ladder-m112 | 7946360 | NVIDIA H200, GPU-d946c08a-d430-8330-dba3-53137277b17c | COMPLETED | 1151 |
| hoat-ladder-m120 | 7946362 | NVIDIA A100 80GB PCIe, GPU-c166dee7-f138-fc72-533f-4bfaee778a5c | COMPLETED | 2722 |
| hoat-ladder-m128 | 7946363 | NVIDIA A100 80GB PCIe, GPU-4d93df32-aec8-40bc-f107-d8fc98bdf033 | COMPLETED | 2961 |
| hoat-rom-s0-n64-core | 7946364 | NVIDIA H200, GPU-93cde72e-530a-28e4-b459-8d7c676b7427 | COMPLETED | 105 |
| hoat-rom-s1-n64 | 7946365 | NVIDIA H200, GPU-93cde72e-530a-28e4-b459-8d7c676b7427 | COMPLETED | 110 |
| hoat-rom-s2-n64 | 7946366 | NVIDIA A100 80GB PCIe, GPU-50cc6423-f085-be7f-74d2-8465ab478990 | COMPLETED | 228 |
| hoat-rom-s0-n96-core | 7946367 | NVIDIA H200, GPU-93cde72e-530a-28e4-b459-8d7c676b7427 | COMPLETED | 121 |
| hoat-rom-s1-n96 | 7946369 | NVIDIA A100-PCIE-40GB, GPU-2fc936dd-00cf-5e71-6e66-7ab04fc8ac30 | COMPLETED | 313 |
| hoat-rom-s2-n96 | 7946370 | NVIDIA H200, GPU-93cde72e-530a-28e4-b459-8d7c676b7427 | COMPLETED | 131 |
| hoat-rom-s0-n128-core | 7946371 | NVIDIA A100 80GB PCIe, GPU-fe5316fb-35a6-78ef-4c0b-da5c343c936d | COMPLETED | 329 |
| hoat-rom-s1-n128 | 7946372 | NVIDIA H200, GPU-93cde72e-530a-28e4-b459-8d7c676b7427 | COMPLETED | 164 |
| hoat-rom-s2-n128 | 7946373 | NVIDIA A100 80GB PCIe, GPU-eb7290b8-220f-9aa0-5ebb-01d7b49f2bb5 | COMPLETED | 325 |
| hoat-preliminary-smoke | 7946856 | NVIDIA A100-PCIE-40GB, GPU-2fc936dd-00cf-5e71-6e66-7ab04fc8ac30 | COMPLETED | 16 |
| hoat-preliminary-b10 | 7947029 | NVIDIA A100 80GB PCIe, GPU-fe5316fb-35a6-78ef-4c0b-da5c343c936d | COMPLETED | 3233 |
| hoat-preliminary-b20 | 7947030 | NVIDIA A100 80GB PCIe, GPU-eb7290b8-220f-9aa0-5ebb-01d7b49f2bb5 | COMPLETED | 2524 |
| hoat-timing-n64-b5-core | 7947136 | NVIDIA A100 80GB PCIe, GPU-50cc6423-f085-be7f-74d2-8465ab478990 | COMPLETED | 689 |
| hoat-timing-n96-b5-core | 7947137 | NVIDIA A100 80GB PCIe, GPU-eb7290b8-220f-9aa0-5ebb-01d7b49f2bb5 | COMPLETED | 1156 |
| hoat-timing-n128-b5-core | 7947138 | NVIDIA A100 80GB PCIe, GPU-50cc6423-f085-be7f-74d2-8465ab478990 | COMPLETED | 1246 |
| hoat-timing-n64-b20-core | 7947566 | NVIDIA A100 80GB PCIe, GPU-fe5316fb-35a6-78ef-4c0b-da5c343c936d | COMPLETED | 352 |
| hoat-timing-n96-b20-core | 7947567 | NVIDIA A100 80GB PCIe, GPU-fe5316fb-35a6-78ef-4c0b-da5c343c936d | COMPLETED | 672 |
| hoat-timing-n128-b20-core | 7947568 | NVIDIA A100 80GB PCIe, GPU-eb7290b8-220f-9aa0-5ebb-01d7b49f2bb5 | COMPLETED | 780 |
| hoat-timing-n64-b10-core | 7947688 | NVIDIA A100 80GB PCIe, GPU-50cc6423-f085-be7f-74d2-8465ab478990 | COMPLETED | 163 |
| hoat-timing-n96-b10-core | 7947697 | NVIDIA A100 80GB PCIe, GPU-50cc6423-f085-be7f-74d2-8465ab478990 | COMPLETED | 252 |
| hoat-timing-n128-b10-core | 7947698 | NVIDIA A100 80GB PCIe, GPU-eb7290b8-220f-9aa0-5ebb-01d7b49f2bb5 | COMPLETED | 408 |
| hoat-parent-smoke | 7948393 | NVIDIA A100 80GB PCIe, GPU-ef0906da-ee15-780e-c19b-39842e183c5c | COMPLETED | 75 |
| hoat-rom-s0-n64-parent | 7948470 | NVIDIA A100-PCIE-40GB, GPU-5fdc5e40-0e0d-7891-eceb-5c9038e8e20d | COMPLETED | 209 |
| hoat-rom-s0-n96-parent | 7948471 | NVIDIA A100-PCIE-40GB, GPU-5fdc5e40-0e0d-7891-eceb-5c9038e8e20d | COMPLETED | 163 |
| hoat-rom-s0-n128-parent | 7948472 | NVIDIA A100-PCIE-40GB, GPU-5fdc5e40-0e0d-7891-eceb-5c9038e8e20d | COMPLETED | 157 |
| hoat-timing-n64-b5-parent | 7948625 | NVIDIA A100-PCIE-40GB, GPU-5fdc5e40-0e0d-7891-eceb-5c9038e8e20d | COMPLETED | 190 |
| hoat-timing-n64-b10-parent | 7948626 | NVIDIA A100-PCIE-40GB, GPU-92ca1684-f78e-2bb4-94b2-6992046581d9 | COMPLETED | 203 |
| hoat-timing-n64-b20-parent | 7948629 | NVIDIA A100-PCIE-40GB, GPU-2fc936dd-00cf-5e71-6e66-7ab04fc8ac30 | COMPLETED | 166 |
| hoat-timing-n96-b5-parent | 7948631 | NVIDIA A100-PCIE-40GB, GPU-92ca1684-f78e-2bb4-94b2-6992046581d9 | COMPLETED | 248 |
| hoat-timing-n96-b10-parent | 7948632 | NVIDIA A100-PCIE-40GB, GPU-2fc936dd-00cf-5e71-6e66-7ab04fc8ac30 | COMPLETED | 228 |
| hoat-timing-n128-b5-parent | 7948633 | NVIDIA A100-PCIE-40GB, GPU-92ca1684-f78e-2bb4-94b2-6992046581d9 | COMPLETED | 393 |
| hoat-timing-n128-b10-parent | 7948634 | NVIDIA A100-PCIE-40GB, GPU-bb4e19ff-0892-5a5e-3ae1-260b08a89f57 | COMPLETED | 1345 |

## Remaining work and cluster storage

Storage inventory at `2026-12-07T02:57:21.357942+00:00`: all run results pulled, no live GPU jobs, and all per-job directories removed. Smoke-reference directories were checksum-verified and removed. The shared references remain at `/cluster/tufts/paralab/tawal01/hard-hoat-20261206/references` (135291522726 bytes); their manifest SHA256 is `123cd5b08a234fa6ff298a0e7ae084553365d076dac1818f8f14f3ee30907305`.

Retained for remaining width-64 jobs; read-only authorization for the required original seed-0 models is pending. The namespace has therefore not been deleted. After those remaining consumers finish and their results are pulled, remove the shared references and the namespace.

To complete the request after access is authorized, run the pending seed-zero width-sixty-four accuracy configurations, then generate the disjoint `parent` timing group with `report/hoat_plan.py timing --group parent`. The completed `core` accuracy and timing panels need no rerun. Retained output agreement and full-cohort error arrays remain in the raw run JSONs.

## Glossary

- **Head / width / seed:** the trained nonlinear coefficient map, its POD bank size, and the independently redrawn training replicate. Fast means the separate development-frozen setting with fewer steps or tests.
- **POD bank:** a fixed collection of spatial basis fields. Mesh is the number of grid points per side of the three-dimensional periodic cube.
- **Reference / relative field error:** the finely resolved numerical trajectory used as the comparison target; the Euclidean norm of the difference in fields divided by the initial reference norm.
- **Classical / reduced / frozen:** a solver evolving the full spatial grid, a model evolving a small coefficient vector, and a setting selected earlier on development cases and left unchanged here.
- **Held-out cohort:** the published collection of cases not used to fit or choose these heads; it is reused here for descriptive remeasurement.
- **Output times / dense Δt:** the benchmark’s original evolved output times, or the spacing between the more frequently sampled states. Initial time is excluded from matching.
- **Grid intervals:** the number of equal intervals across the full time horizon; every scored grid also includes its initial frame.
- **Worst / median error:** respectively the largest or median across cases of each case’s maximum error over the scored times. Percent columns multiply relative errors by one hundred.
- **Ladder / configuration / matched:** the candidate classical solvers; one choice of solver mesh, integrator and step count; the fastest shortlisted candidate at least as accurate by the named statistic.
- **CNAB2 / RK4:** the semi-implicit second-order and explicit fourth-order time integrators in the classical ladder.
- **Speedup / × / current-to-published:** classical median runtime divided by head median runtime, or the ratio of the new and published speedups. A speedup above one favours the head.
- **Timing gate / sentinel / qualified:** a stability check, a callable timed before and after an interleaved block, and a result passing stability plus timed-output agreement.
- **Interleaved / pooled median:** randomly alternating callables in each repetition; taking the median over all recorded timing cases and repetitions.
- **Calibration:** preliminary classical runtime measurements covering a compatible ladder on one GPU, used only to select candidates for final joint timing.
- **Host CPU affinity / hwloc:** binding the host process to particular CPU cores, and the system library attempting that binding. A failed binding may affect host scheduling; the numerical backend and paired timing checks are recorded independently.
- **Callable / sample / retained attempt:** one head or classical solve being timed, one recorded runtime, and one complete timing block preserved whether its stability check passed or failed.
- **Core / parent group:** disjoint timing groups for widths above sixty-four and for width sixty-four, whose original seed-zero inputs require additional read-only access.
- **Active / superseded timing panel:** the designated measurement used in the primary ranges, or a failed technical allocation preserved separately with an explicitly registered replacement.
- **Table / all_requested / seed0_table / paper_seeds_table:** the printed head rows, all requested accurate and fast settings, the printed rows using the original seed-zero timing control, and the printed rows for the seeds whose original timing blocks passed.
- **Width64 / without_width64 / all_widths:** only the width-sixty-four heads, only the widths above sixty-four, and the union of both groups. Dense-time subsets differ because some settings have only ten time steps.
- **Reproduction gap / error-value discrepancy:** difference between regenerated and stored reference fields, or between recomputed and published numerical errors.
- **Nonfinite / above-one case:** an error that is infinite or undefined, or a relative error exceeding one. Such failures remain visible.
- **Case–head pair / compatible / stable configuration:** one held-out case evaluated by one head; a solver whose step count hits every requested time; and a solver with finite errors on every case and worst relative error at most one.
- **GPU-seconds / source commit / SHA256:** scheduler elapsed seconds multiplied by allocated GPUs, the exact code revision, and a content checksum used to verify data integrity.
