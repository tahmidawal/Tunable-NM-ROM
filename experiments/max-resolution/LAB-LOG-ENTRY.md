### 2026-12-20 · Maximum resolution, guarded development and sealed evaluation

The lane is `experiments/max-resolution/`. The new study used 11 Tufts H200 allocations (8494963, 8495298, 8494959, 8495297, 8494964, 8494958, 8494960, 8495253, 8494962, 8495300, 8494961) for 9.4944 GPU-hours. All 42 attempts together used 36.9183 of 60 GPU-hours, leaving 23.0817. Times come from Slurm elapsed seconds, including failed attempts. Each job ran under `/cluster/tufts/paralab/tawal01/max-resolution/`. Checksums and deletion receipts are archived.

The blind test requires median and worst sampled error at or below 1%. Each family has 16 development cases and 16 fresh evaluation cases. Accuracy results are provisional because they use finite references.

For single requests and batches of 16, both methods qualified in **4 of 8** comparisons. The model led on Landau and two-stream. The standard solver led on vortex pair and double shear. For batches of 64, both methods qualified in **3 of 8** comparisons. The model led on two-stream. The standard solver led on vortex pair. The methods tied on double shear.

Times are milliseconds per query. Read **M / S** as model / standard. Read each **error** as median / worst on sealed single queries. B gives the number processed together. Each verdict compares time through the common grid, including each method’s conversion. Output is the remaining identical operation, timed separately on single queries. Each batch is scored after that operation. The family tables give its own error. Where the standard solver is slower in a batch, **S min** also gives the cheaper single-request time and the resulting ratio if both sides qualify. The first line and figures keep the measured batch comparison. Ratios divide standard time by model time. A ratio above one favors the model outside the timing band. “Only” identifies the sole qualifying method. A dash means no value is available.

Only settings with development median ≤ 0.7% and worst ≤ 1% entered the test. The blind choice is the fastest of these on development. There is no replacement. The same model and standard settings are used at every batch size.

| Comparison | Model error | Standard error | Output ms M / S | B1 ms M / S | B1 verdict | B16 ms M / S | B16 verdict | B64 ms M / S | B64 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | — | — / — | — / — | neither | — / — | neither | — / — | neither |
| Burgers 3D | — | 0.3408% / 1.099% | — / 0.41811 | — / 48.38 | neither | — / 47.902 | neither | — / 41.765 | neither |
| Vortex pair | 0.546% / 0.8992% | 0.2415% / 0.87% | 0.20015 / 0.20082 | 4.4148 / 1.7937 | standard 0.40629× | 0.52506 / 0.1996 | standard 0.38015× | 0.12221 / 0.048084 | standard 0.39346× |
| Double shear | 0.4282% / 0.7069% | 0.4392% / 0.7451% | 0.82357 / 0.84243 | 4.1205 / 1.7894 | standard 0.43426× | 0.6574 / 0.432 | standard 0.65712× | 0.29757 / 0.33147 | tie 1.1139× |
| NS 3D span | 0.4783% / 1.587% | 0.3066% / 1.145% | 5.6116 / 5.6078 | 12.564 / 72.468 | neither | 3.0087 / 80.608<br>S min 72.468 | neither | 1.9417 / 84.27<br>S min 72.468 | neither |
| NS 3D head | 0.1652% / 1.573% | 0.3066% / 1.145% | 5.6244 / 5.6078 | 23.858 / 72.468 | neither | 6.2827 / 80.608<br>S min 72.468 | neither | 5.4079 / 84.27<br>S min 72.468 | neither |
| Landau | 0.6035% / 0.7303% | 0.6744% / 0.7813% | 10.208 / 10.215 | 20.867 / 44.823 | model 2.1481× | 5.0043 / 46.444<br>S min 44.823 | model 9.2808×<br>S min 8.96× | — / — | memory limit |
| Two-stream | 0.6987% / 0.7817% | 0.7764% / 0.9346% | 8.8437 / 8.8439 | 15.719 / 23.338 | model 1.4847× | 1.8057 / 13.982 | model 7.7431× | 0.98514 / 13.304 | model 13.504× |

**One case out of 16 exceeded 1% for each failed setting below.** Development and sealed cohorts each have 16 cases. Case indices start at zero within each cohort. If a side had no pass, its row shows the smallest worst error in the failed phase for diagnosis. The excess is in percentage points (pp). $\nu$ is viscosity.

| No paired time at target | Model | Standard |
| --- | --- | --- |
| Burgers 2D | no development pass · Bank R384 64/50 · development case 10 ($\nu=0.010718$) · 1.633% (+0.633 pp) | no development pass · CC 96/30 · development case 14 ($\nu=0.013799$) · 1.075% (+0.075 pp) |
| Burgers 3D | no development pass · Bank R640 40/50 · development case 7 ($\nu=0.014773$) · 1.206% (+0.206 pp) | accuracy miss · CC 56/25 · sealed case 1 ($\nu=0.011057$) · 1.099% (+0.099 pp) |
| NS 3D span | accuracy miss · Span R112 64/20 · sealed case 1 ($\nu=0.00050085$) · 1.587% (+0.587 pp) | accuracy miss · Spectral 96/90 · sealed case 1 ($\nu=0.00050085$) · 1.145% (+0.145 pp) |
| NS 3D head | accuracy miss · Head R96 128/30 · sealed case 1 ($\nu=0.00050085$) · 1.573% (+0.573 pp) | accuracy miss · Spectral 96/90 · sealed case 1 ($\nu=0.00050085$) · 1.145% (+0.145 pp) |

The primary misses were 0.075–0.633 pp over the limit. In NS 3D, sealed case 1 had the lowest drawn viscosity, $\nu\approx 5.0\times 10^{-4}$, near the family minimum. Bank-only, learned head and spectral errors on that same case were 1.587% / 1.573% / 1.145%. The blind bank-only and head fits at time zero were 0.09648% and 0.1598%. On the difficult draws, initial errors for the full-width Burgers square, primary Burgers cube and widest NS span were 0.03% / 0.04% / 0.07%, respectively. The bank already fit the initial fields well below the target. The misses arose at later times. These measurements cannot separate the growth of initial error from error introduced during evolution.

On Landau the model’s advantage grew from 2.1481× for single requests to **8.96×** at batch 16. The model took 5.0043 ms per request. The standard solver was faster running one request at a time (44.823 ms) than in batches (46.444 ms). Batching both gives 9.2808×.

**Optimistic.** This table selects again using the evaluation measurements. Of 584 development settings, 187 passed. All 187 were evaluated, followed by 32 batch timings of selected settings. The oracle uses the fastest qualifying measured single-query time on the evaluation cases, even if a different setting passed earlier. It only searches the development passes. Timing noise can also favor a chosen minimum. Batched results retain the selected single-query settings.

**NS 3D’s “standard only” result depends on where the model menu ended.** The oracle searched only the 187 primary development passes across all families. Spectral 104/100 passed at 121.3 ms. The sealed worst for the bank-only model fell from 1.587% at width 112 and 20 steps to 1.289% at the upper limits of width 128 and 30 steps. The search ended while that error was still falling. Performance beyond those limits is unknown.

For single requests, both methods qualified in **4 of 8** comparisons. The model led on Landau and two-stream. The standard solver led on vortex pair and double shear. For batches of 16, both methods qualified in **4 of 8** comparisons. The model led on Landau and two-stream. The standard solver led on vortex pair. The methods tied on double shear. For batches of 64, both methods qualified in **3 of 8** comparisons. The model led on double shear and two-stream. The standard solver led on vortex pair.

| Comparison | Model error | Standard error | Output ms M / S | B1 ms M / S | B1 verdict | B16 ms M / S | B16 verdict | B64 ms M / S | B64 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | — | — / — | — / — | neither | — / — | neither | — / — | neither |
| Burgers 3D | — | 0.3044% / 0.9204% | — / 0.44585 | — / 53.77 | standard only | — / 71.027<br>S min 53.77 | standard only | — / 65.867<br>S min 53.77 | standard only |
| Vortex pair | 0.54% / 0.8493% | 0.2754% / 0.982% | 0.20066 / 0.19939 | 4.3919 / 1.7523 | standard 0.39899× | 0.47522 / 0.20566 | standard 0.43277× | 0.12441 / 0.046546 | standard 0.37414× |
| Double shear | 0.393% / 0.6765% | 0.4392% / 0.7451% | 0.8401 / 0.84243 | 3.8316 / 1.7894 | standard 0.467× | 0.41316 / 0.432 | tie 1.0456× | 0.13973 / 0.33147 | model 2.3723× |
| NS 3D span | — | 0.1968% / 0.7275% | — / 5.6223 | — / 121.3 | standard only | — / 134.31<br>S min 121.3 | standard only | — / 138.07<br>S min 121.3 | standard only |
| NS 3D head | — | 0.1968% / 0.7275% | — / 5.6223 | — / 121.3 | standard only | — / 134.31<br>S min 121.3 | standard only | — / 138.07<br>S min 121.3 | standard only |
| Landau | 0.6035% / 0.7303% | 0.6744% / 0.7813% | 10.208 / 10.215 | 20.867 / 44.823 | model 2.1481× | 5.0043 / 46.444<br>S min 44.823 | model 9.2808×<br>S min 8.96× | — / — | memory limit |
| Two-stream | 0.6987% / 0.7817% | 0.7764% / 0.9346% | 8.8437 / 8.8439 | 15.719 / 23.338 | model 1.4847× | 1.8057 / 13.982 | model 7.7431× | 0.98514 / 13.304 | model 13.504× |

**One case out of 16 exceeded 1% for each failed setting below.** Development and sealed cohorts each have 16 cases. Case indices start at zero within each cohort. If a side had no pass, its row shows the smallest worst error in the failed phase for diagnosis. The excess is in percentage points (pp). $\nu$ is viscosity.

| No paired time at target | Model | Standard |
| --- | --- | --- |
| Burgers 2D | no development pass · Bank R384 64/50 · development case 10 ($\nu=0.010718$) · 1.633% (+0.633 pp) | no development pass · CC 96/30 · development case 14 ($\nu=0.013799$) · 1.075% (+0.075 pp) |
| Burgers 3D | no development pass · Bank R640 40/50 · development case 7 ($\nu=0.014773$) · 1.206% (+0.206 pp) | pass |
| NS 3D span | no evaluation pass · Span R128 128/30 · sealed case 1 ($\nu=0.00050085$) · 1.289% (+0.289 pp) | pass |
| NS 3D head | no evaluation pass · Head R96 128/30 · sealed case 1 ($\nu=0.00050085$) · 1.573% (+0.573 pp) | pass |

#### Worst-guarded selection, median-scored

Both sides still had to pass the 16-case development screen (median ≤ 0.7% and worst ≤ 1%). Only the sealed scoring rule changes. The NS 3D single-query ratios of 5.77× for bank-only and 3.04× for the head, and the raw batch-16 bank-only ratio of 26.8×, use Spectral 96/90. Keeping the median margin alone would have selected Spectral 72/55. With just the 1% median target, Spectral 64/45 took 12.9 ms on development but reached 32.89% on its worst draw. The worst-case guard forced the more expensive comparator.

#### Median-only selection and scoring

**In-sample on the 16 development cases, not run on sealed cases.** On each side choose the fastest numerically accepted setting with development median ≤ 1%. Drop both the 0.7% margin and the worst-case guard. These single-query times through the common grid and errors come from the same development runs. The selection rule has no sealed test, even where a setting also appeared in the guarded study.

| Problem | Model | Model ms | Median / worst | Standard | Standard ms | Median / worst | Standard / model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | Bank R128 24/10 | 8.1607 | 0.7491% / 5.032% | CC 40/20 | 22.558 | 0.8771% / 10.51% | 2.76× |
| Burgers 3D | Bank R128 16/15 | 16.543 | 0.7732% / 6.278% | CC 28/20 | 25.396 | 0.8671% / 2.473% | 1.54× |
| Vortex pair | Bank R12 16/5 | 4.1656 | 0.8935% / 1.428% | Spectral 22/12 | 1.5979 | 0.3654% / 1.014% | 0.38× |
| Double shear | Bank R12 336/5 | 3.746 | 0.5262% / 0.8098% | Strip 640/10 | 1.7125 | 0.8029% / 1.336% | 0.46× |
| NS 3D span | Span R96 64/15 | 9.0174 | 0.5172% / 1.226% | Spectral 64/45 | 12.886 | 0.9253% / 32.89% | 1.43× |
| NS 3D head | Head R96 128/10 | 16.91 | 0.3607% / 1.069% | Spectral 64/45 | 12.886 | 0.9253% / 32.89% | 0.76× |
| Landau | Bank R16 64/192 | 18.445 | 0.773% / 0.9079% | Spectral Strang 44/56 | 39.679 | 0.8674% / 0.9876% | 2.15× |
| Two-stream | Bank R12 32/128 | 13.057 | 0.8628% / 1.52% | Spectral Strang 32/80 | 18.47 | 0.9211% / 1.188% | 1.41× |

**Why the earlier NS 3D results differ.** For each model, keep development settings that improve median error over every faster setting. For each one, find the fastest spectral solver with the same or lower median error. Across this full range, including medians above 1%, the bank-only model was 1.6–3.2× faster and the head 2.0–2.4× faster before shared output. This is consistent in scale with the [earlier NS 3D study](../conv-ns3d/v2/MATCHES.md), which reported a provisional 2.4–2.9× for the accurate width-128 head at output spacing 0.04, including delivery. Matching typical errors asks a different question from requiring every case to stay within 1%.

#### Earlier results and boundary checks

A7’s replacement search could skip cheaper passes. Its large three-dimensional flow ratios depended on an incomplete spectral search. The new protocol expands the menus, increases both cohorts, requires headroom during development and tests every development pass. The oracle is separate from the locked choices. We also separate reconstruction fidelity from reference accuracy in the earlier float32 probes.

The earlier float32 direct decoder ran at highest matmul precision. In the paired A7 probes, switching only the decoder to default precision reduced direct-query time by factors of 3.0× and 5.1× in the square and cube, respectively. The largest absolute shift in the median score was 0.01018 percentage points. The default results exceeded the 3e-05 reconstruction-fidelity limit by 22.3× to 63.2×. This gate checks agreement with a double-precision reconstruction. Its failure says nothing by itself about accuracy against the physical reference. Both precision settings missed the median accuracy target in the primary probes. These are measured diagnostic times for the full direct queries, including casts, solve and float64 return. They do not enter selection.

| Study and family | Job | n | Width | Highest ms | Median / worst | Default ms | Median / worst | Time ratio | Change in pp | Fidelity gap / limit | Default gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A7 · Burgers 2D | 8494256 | 1024 | 128 | 76.435 | 1.22% / 2.93% | 25.752 | 1.23% / 2.934% | 2.9681× | +0.01018 | 63.223× | audit failed |
| A7 · Burgers 3D | 8494258 | 128 | 128 | 830.97 | 1.339% / 3.085% | 161.77 | 1.339% / 3.083% | 5.1368× | +0.00036 | 22.302× | audit failed |
| A8 · Burgers 2D | 8494295 | 1024 | 128 | 75.201 | 1.22% / 2.93% | 25.025 | 1.23% / 2.934% | 3.005× | +0.01018 | 63.223× | audit failed |

**Post-data sensitivity.** A12 keeps the 16 difficult development draws from each of these families. It uses 16 new sealed evaluation cases per family. The Burgers menus extend to the full frozen bank widths. The shear menu reaches beyond the original strip choice. Each new job retests every previous development pass and includes larger sources. Every setting now pays a nonzero conversion to its common grid. The menus respond to the first screens and the grid conversion cost has changed. Use these as separate comparisons. They cannot replace a blank in the primary table. See the [registered schedules](edge12.json), [measurements](boundary-points.csv) and [paired rows](boundary-comparisons.csv).

**Burgers 2D.** The frozen bank missed the strict rule at every tested width. Even at full width 512, development case 10 reached 1.34%. The other 15 cases at this setting passed. Only CC 108/25 among the blind choices passed on the new evaluation draw.

**Burgers 3D.** The first tested width to clear development was 896. Bank R896 32/25 and CC 56/25 both passed on the sealed draw. The model took 9.13× as long as CC for single requests and 8.19× as long per query at batch 16.

The CC slowdown between phases is unexplained. Across the 15 primary cube schedules retested, evaluation times were 21%–31% higher than development times. In the separate boundary job, CC 56/25 rose from 36.529 to 43.18 ms (18.2%). On development clocks for both methods, the model took 10.8× as long as CC. The phases used different draws, so timing drift and case difficulty are confounded.

**Double shear.** The model led at batch 64 by 1.2546× with the new grid and evaluation draw. The primary comparison tied there. Several settings still touch a tested limit.

#### A12 blind

| Comparison | Model error | Standard error | Output ms M / S | B1 ms M / S | B1 verdict | B16 ms M / S | B16 verdict | B64 ms M / S | B64 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | 0.4669% / 0.9093% | — / 0.11136 | — / 29.678 | standard only | — / 6.1318 | standard only | — / 3.5441 | standard only |
| Burgers 3D | 0.1406% / 0.716% | 0.3911% / 0.7332% | 0.5329 / 0.51492 | 394.39 / 43.18 | standard 0.10949× | 339.7 / 41.466 | standard 0.12207× | 336.41 / 36.297 | standard 0.1079× |
| Double shear | 0.3199% / 0.7477% | 0.5338% / 0.9395% | 1.1151 / 1.1164 | 4.5072 / 2.2036 | standard 0.4889× | 0.84261 / 0.68841 | standard 0.81699× | 0.44653 / 0.56023 | model 1.2546× |

#### A12 oracle

| Comparison | Model error | Standard error | Output ms M / S | B1 ms M / S | B1 verdict | B16 ms M / S | B16 verdict | B64 ms M / S | B64 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | 0.4595% / 0.8043% | — / 0.11412 | — / 29.558 | standard only | — / 7.0912 | standard only | — / 4.8452 | standard only |
| Burgers 3D | 0.1406% / 0.716% | 0.3911% / 0.7332% | 0.5329 / 0.51492 | 394.39 / 43.18 | standard 0.10949× | 339.7 / 41.466 | standard 0.12207× | 336.41 / 36.297 | standard 0.1079× |
| Double shear | 0.414% / 0.9161% | 0.5338% / 0.9395% | 1.1108 / 1.1164 | 4.2332 / 2.2036 | standard 0.52054× | 0.78647 / 0.68841 | tie 0.87532× | 0.42208 / 0.56023 | model 1.3273× |

Landau job 8494960 exhausted memory during warm-up of the vectorized conversion. Autotuning a float64 transpose of shape 64 × 2 × 80 × 80 × 80 × 80 needed another 41.94304 GB. We excluded the entire allocation, including its completed single requests. Amendment A11 reserves 3 common-grid buffers for that conversion. Job 8495253 repeated the full study with new disjoint development and evaluation draws. Only that job contributes to the primary Landau comparisons.

**Corroboration only.** Before the memory failure, [job 8494960](runs/landaup_1/archive/output/result.json) completed its sealed single requests with the same blind choices as the replacement. Bank R16 64/224 took 20.813 ms (0.5957% / 0.7489% median / worst) and Spectral Strang 44/64 took 44.801 ms (0.6958% / 0.7939%), a **2.153×** model advantage. The jobs used different draws. These earlier times are excluded from the rankings, paired results and verification totals.

Numerical checks admitted 1,128 cells and rejected 36. On 18,048 saved returns, the largest reconstruction discrepancy was 2.59e-11. Independent local scoring differed by at most 1.67e-16. Deliberately swapping cases or shifting times changed scores by at least 0.00736 and 0.0745, respectively, above the required 1e-07. The maximum accepted stage-sum gap was 3.309%.

Every job regenerated its cases from recorded seeds. Training seeds differ from both new seeds in all 7 families. Regenerating training parameters found no common draw. The development and evaluation cohorts are also disjoint from each other and the previous A7 cases. Distances are minimum pairwise maximum coordinate differences. The training column takes the minimum across both new cohorts. Seeds are public for reproducibility. Program order enforces the separation.

| Family | Job | K | n | Aligned side | Reference side / steps | Dev seed | Eval seed | Training seeds | Min training distance | Min cohort distance | Dev reference gap | Eval reference gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | [8494963](runs/b2p_1/archive/output/result.json) | 96 | 256 | 128 | 2048 / 200 | 20261220801 | 20261220901 | 0, 1000 | 0.01898 | 0.1046 | — | — |
| Burgers 3D | [8494959](runs/b3p_1/archive/output/result.json) | 64 | 128 | 64 | 256 / 100 | 20261220802 | 20261220902 | 923701 | 0.195 | 0.3096 | — | — |
| Navier–Stokes 2D · vortex pair | [8494964](runs/easyp_1/archive/output/result.json) | 80 | 256† | 128 | 128 / 1600 | 20261220803 | 20261220903 | 2026121801 | 0.02898 | 0.1081 | — | — |
| Navier–Stokes 2D · double shear | [8494962](runs/shearp_1/archive/output/result.json) | 640 | 1024 | 256 | 2048 / 1600 | 20261220804 | 20261220904 | 2026121901 | 0.006683 | 0.01318 | — | — |
| Navier–Stokes 3D · family B | [8494958](runs/hardp_1/archive/output/result.json) | 128 | 256† | 32 | 256 / 800 | 20261220805 | 20261220905 | 2026111111, 2026111131, 2026111141 | 0.01937 | 0.07147 | — | — |
| Vlasov–Poisson 4D · Landau | [8495253](runs/landaup_2/archive/output/result.json) | 80 | 128† | 32 | 128 / 1024 | 20261220816 | 20261220916 | 2026121801 | 8.753e-05 | 5.384e-05 | 5.774e-05% | 5.9e-05% |
| Vlasov–Poisson 4D · two-stream | [8494961](runs/streamp_1/archive/output/result.json) | 64 | 128† | 32 | 128 / 1024 | 20261220807 | 20261220907 | 2026121811 | 0.0001344 | 0.0002331 | 7.889e-06% | 7.767e-06% |

For each case take the maximum over positive output times $j$ and both sampled lattices $\ell$.
$$e=\max_{j,\ell}\frac{\|y_{j,\ell}-r_{j,\ell}\|_2}{D_{j,\ell}}.$$
Here $y$ is the delivered field and $r$ is the numerical reference. For fluids $D_{j,\ell}=\|r_{0,\ell}\|_2$. For Vlasov–Poisson $D_{j,\ell}=\|r_{j,\ell}-F_\ell\|_2$ uses the analytic equilibrium $F$. The aligned lattice includes both wall endpoints for Burgers. The displaced lattice has half the nominal side, shifted along each axis to sample between source nodes. Aligned and displaced columns show separate medians. The combined score takes the larger error within each case before aggregating.

† marks a delivery with no finer spatial reference. A kinetic reference of side 128 is checked against side 96 at the same step count. The largest evaluation discrepancy is 5.9e-05%. An exclamation mark flags disagreement above 0.25%. These checks cannot exclude shared time-step bias. Prior Landau scores above the earlier reference side could not resolve an accuracy claim there. We withdraw the first study’s aligned-only coarse-source kinetic errors as evidence about the interpolated field. Sampling a finite reference shows consistency at those nodes. It cannot certify the entire larger grid.

With 16 evaluation cases, a single difficult draw can remove a strict comparison. An empty development pool leaves that side untested on the sealed cohort. The finite search does not establish the global optimum. The batch experiment holds settings fixed, so optimal throughput and the isolated dispatch cost remain open. Larger grids still lack independent finer truth.
