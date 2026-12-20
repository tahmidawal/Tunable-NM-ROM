# Which method reaches the accuracy target sooner?

For single requests and batches of 16, both methods qualified in **4 of 8** comparisons. The model led on Landau and two-stream. The standard solver led on vortex pair and double shear. For batches of 64, both methods qualified in **3 of 8** comparisons. The model led on two-stream. The standard solver led on vortex pair. The methods tied on double shear.

The blind test requires median and worst sampled error at or below 1%. Each family has 16 development cases and 16 fresh evaluation cases. Accuracy results are provisional because they use finite references.

On Landau the model’s advantage grew from 2.1481× for single requests to **8.96×** at batch 16. The model took 5.0043 ms per request. The standard solver was faster running one request at a time (44.823 ms) than in batches (46.444 ms). Batching both gives 9.2808×. Landau exceeded the batch-64 memory budget. On two-stream, batching both sides in groups of 16 increased the model’s advantage from 1.4847× to 7.7431×.

Neither Burgers model cleared the development screen. In three-dimensional Navier–Stokes flow both models and the standard choice missed the worst-case limit on evaluation. The separate search over evaluation results found qualifying standard settings for both three-dimensional problems.

Times are milliseconds per query. Read **M / S** as model / standard. Read each **error** as median / worst on sealed single queries. B gives the number processed together. Each verdict compares time through the common grid, including each method’s conversion. Output is the remaining identical operation, timed separately on single queries. Each batch is scored after that operation. The family tables give its own error. Where the standard solver is slower in a batch, **S min** also gives the cheaper single-request time and the resulting ratio if both sides qualify. The first line and figures keep the measured batch comparison. Ratios divide standard time by model time. A ratio above one favors the model outside the timing band. “Only” identifies the sole qualifying method. A dash means no value is available.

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

Only settings with development median ≤ 0.7% and worst ≤ 1% entered the test. The blind choice is the fastest of these on development. There is no replacement. The same model and standard settings are used at every batch size.

These are 8 comparisons across 7 families. The two Navier–Stokes models in the cube share their cases and standard solver. Changing the requested size on a ladder repeats the same choice. This pass uses one requested grid per family. The [earlier size ladders](DELIVERY.md) show how the common output cost grows.

### What changes when requests are batched?

| Changed comparison | Batch size | Single | At batch size | Batch model error | Batch standard error |
| --- | --- | --- | --- | --- | --- |
| Double shear | 64 | standard 0.43426× | tie 1.1139× | 0.4282% / 0.7069% | 0.4392% / 0.7451% |
| Landau | 64 | model 2.1481× | memory limit | — | — |

### How much does returning the requested grid add?

The blind single-request times below include misses for diagnosis. Each method produces a small grid, pays to reach the common side $K$, then pays for the same final interpolation to side $n$. A larger requested side mainly adds common work. Read the sampled errors in the blind table above.

| Comparison | K | n | Before output ms M / S | Output ms M / S | Total ms M / S | Output share M / S |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 96 | 256 | — / — | — / — | — / — | — / — |
| Burgers 3D | 64 | 128 | — / 48.38 | — / 0.41811 | — / 48.8 | — / 0.8568% |
| Vortex pair | 80 | 256† | 4.4148 / 1.7937 | 0.20015 / 0.20082 | 4.6336 / 1.9977 | 4.32% / 10.05% |
| Double shear | 640 | 1024 | 4.1205 / 1.7894 | 0.82357 / 0.84243 | 4.937 / 2.6249 | 16.68% / 32.09% |
| NS 3D span | 128 | 256† | 12.564 / 72.468 | 5.6116 / 5.6078 | 18.179 / 78.072 | 30.87% / 7.183% |
| NS 3D head | 128 | 256† | 23.858 / 72.468 | 5.6244 / 5.6078 | 29.485 / 78.072 | 19.08% / 7.183% |
| Landau | 80 | 128† | 20.867 / 44.823 | 10.208 / 10.215 | 31.071 / 55.038 | 32.86% / 18.56% |
| Two-stream | 64 | 128† | 15.719 / 23.338 | 8.8437 / 8.8439 | 24.562 / 32.182 | 36.01% / 27.48% |

## Oracle on the same evaluation cases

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

| Changed comparison | Batch size | Single | At batch size | Batch model error | Batch standard error |
| --- | --- | --- | --- | --- | --- |
| Double shear | 16 | standard 0.467× | tie 1.0456× | 0.393% / 0.6765% | 0.4392% / 0.7451% |
| Double shear | 64 | standard 0.467× | model 2.3723× | 0.393% / 0.6765% | 0.4392% / 0.7451% |
| Landau | 64 | model 2.1481× | memory limit | — | — |

![Blind and oracle timing ratios, median and worst rule](figures/a10-strict.png)

## Worst-guarded selection, median-scored

Both sides still had to pass the 16-case development screen (median ≤ 0.7% and worst ≤ 1%). Only the sealed scoring rule changes. The NS 3D single-query ratios of 5.77× for bank-only and 3.04× for the head, and the raw batch-16 bank-only ratio of 26.8×, use Spectral 96/90. Keeping the median margin alone would have selected Spectral 72/55. With just the 1% median target, Spectral 64/45 took 12.9 ms on development but reached 32.89% on its worst draw. The worst-case guard forced the more expensive comparator.

### Blind

For single requests and batches of 16, both methods qualified in **6 of 8** comparisons. The model led on NS 3D span, NS 3D head, Landau, and two-stream. The standard solver led on vortex pair and double shear. For batches of 64, both methods qualified in **5 of 8** comparisons. The model led on NS 3D span, NS 3D head, and two-stream. The standard solver led on vortex pair. The methods tied on double shear.

| Comparison | Model error | Standard error | Output ms M / S | B1 ms M / S | B1 verdict | B16 ms M / S | B16 verdict | B64 ms M / S | B64 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | — | — / — | — / — | neither | — / — | neither | — / — | neither |
| Burgers 3D | — | 0.3408% / 1.099% | — / 0.41811 | — / 48.38 | standard only | — / 47.902 | standard only | — / 41.765 | standard only |
| Vortex pair | 0.546% / 0.8992% | 0.2415% / 0.87% | 0.20015 / 0.20082 | 4.4148 / 1.7937 | standard 0.40629× | 0.52506 / 0.1996 | standard 0.38015× | 0.12221 / 0.048084 | standard 0.39346× |
| Double shear | 0.4282% / 0.7069% | 0.4392% / 0.7451% | 0.82357 / 0.84243 | 4.1205 / 1.7894 | standard 0.43426× | 0.6574 / 0.432 | standard 0.65712× | 0.29757 / 0.33147 | tie 1.1139× |
| NS 3D span | 0.4783% / 1.587% | 0.3066% / 1.145% | 5.6116 / 5.6078 | 12.564 / 72.468 | model 5.7678× | 3.0087 / 80.608<br>S min 72.468 | model 26.791×<br>S min 24.09× | 1.9417 / 84.27<br>S min 72.468 | model 43.401×<br>S min 37.32× |
| NS 3D head | 0.1652% / 1.573% | 0.3066% / 1.145% | 5.6244 / 5.6078 | 23.858 / 72.468 | model 3.0375× | 6.2827 / 80.608<br>S min 72.468 | model 12.83×<br>S min 11.53× | 5.4079 / 84.27<br>S min 72.468 | model 15.583×<br>S min 13.40× |
| Landau | 0.6035% / 0.7303% | 0.6744% / 0.7813% | 10.208 / 10.215 | 20.867 / 44.823 | model 2.1481× | 5.0043 / 46.444<br>S min 44.823 | model 9.2808×<br>S min 8.96× | — / — | memory limit |
| Two-stream | 0.6987% / 0.7817% | 0.7764% / 0.9346% | 8.8437 / 8.8439 | 15.719 / 23.338 | model 1.4847× | 1.8057 / 13.982 | model 7.7431× | 0.98514 / 13.304 | model 13.504× |

**One case out of 16 exceeded 1% for each failed setting below.** Development and sealed cohorts each have 16 cases. Case indices start at zero within each cohort. If a side had no pass, its row shows the smallest worst error in the failed phase for diagnosis. The excess is in percentage points (pp). $\nu$ is viscosity.

| No paired time at target | Model | Standard |
| --- | --- | --- |
| Burgers 2D | no development pass · Bank R384 64/50 · development case 10 ($\nu=0.010718$) · 1.633% (+0.633 pp) | no development pass · CC 96/30 · development case 14 ($\nu=0.013799$) · 1.075% (+0.075 pp) |
| Burgers 3D | no development pass · Bank R640 40/50 · development case 7 ($\nu=0.014773$) · 1.206% (+0.206 pp) | pass |

### Oracle · optimistic

For single requests, both methods qualified in **6 of 8** comparisons. The model led on NS 3D span, NS 3D head, Landau, and two-stream. The standard solver led on vortex pair and double shear. For batches of 16, both methods qualified in **6 of 8** comparisons. The model led on NS 3D span, NS 3D head, Landau, and two-stream. The standard solver led on vortex pair. The methods tied on double shear. For batches of 64, both methods qualified in **5 of 8** comparisons. The model led on double shear, NS 3D span, NS 3D head, and two-stream. The standard solver led on vortex pair.

| Comparison | Model error | Standard error | Output ms M / S | B1 ms M / S | B1 verdict | B16 ms M / S | B16 verdict | B64 ms M / S | B64 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | — | — / — | — / — | neither | — / — | neither | — / — | neither |
| Burgers 3D | — | 0.3408% / 1.099% | — / 0.41811 | — / 48.38 | standard only | — / 47.902 | standard only | — / 41.765 | standard only |
| Vortex pair | 0.54% / 0.8493% | 0.2754% / 0.982% | 0.20066 / 0.19939 | 4.3919 / 1.7523 | standard 0.39899× | 0.47522 / 0.20566 | standard 0.43277× | 0.12441 / 0.046546 | standard 0.37414× |
| Double shear | 0.393% / 0.6765% | 0.4392% / 0.7451% | 0.8401 / 0.84243 | 3.8316 / 1.7894 | standard 0.467× | 0.41316 / 0.432 | tie 1.0456× | 0.13973 / 0.33147 | model 2.3723× |
| NS 3D span | 0.4783% / 1.587% | 0.3066% / 1.145% | 5.6116 / 5.6078 | 12.564 / 72.468 | model 5.7678× | 3.0087 / 80.608<br>S min 72.468 | model 26.791×<br>S min 24.09× | 1.9417 / 84.27<br>S min 72.468 | model 43.401×<br>S min 37.32× |
| NS 3D head | 0.1652% / 1.573% | 0.3066% / 1.145% | 5.6244 / 5.6078 | 23.858 / 72.468 | model 3.0375× | 6.2827 / 80.608<br>S min 72.468 | model 12.83×<br>S min 11.53× | 5.4079 / 84.27<br>S min 72.468 | model 15.583×<br>S min 13.40× |
| Landau | 0.6035% / 0.7303% | 0.6744% / 0.7813% | 10.208 / 10.215 | 20.867 / 44.823 | model 2.1481× | 5.0043 / 46.444<br>S min 44.823 | model 9.2808×<br>S min 8.96× | — / — | memory limit |
| Two-stream | 0.6987% / 0.7817% | 0.7764% / 0.9346% | 8.8437 / 8.8439 | 15.719 / 23.338 | model 1.4847× | 1.8057 / 13.982 | model 7.7431× | 0.98514 / 13.304 | model 13.504× |

**One case out of 16 exceeded 1% for each failed setting below.** Development and sealed cohorts each have 16 cases. Case indices start at zero within each cohort. If a side had no pass, its row shows the smallest worst error in the failed phase for diagnosis. The excess is in percentage points (pp). $\nu$ is viscosity.

| No paired time at target | Model | Standard |
| --- | --- | --- |
| Burgers 2D | no development pass · Bank R384 64/50 · development case 10 ($\nu=0.010718$) · 1.633% (+0.633 pp) | no development pass · CC 96/30 · development case 14 ($\nu=0.013799$) · 1.075% (+0.075 pp) |
| Burgers 3D | no development pass · Bank R640 40/50 · development case 7 ($\nu=0.014773$) · 1.206% (+0.206 pp) | pass |

![Worst-guarded selection, median-scored](figures/a10-median.png)

## Median-only selection and scoring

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

## How much of single-request time can batching recover?

Batch 16 at least doubled throughput on 8 of 12 measured blind paths. These single-query timings are sensitive to dispatch overhead or low GPU utilization. A batch also changes kernel efficiency and iterative work, so the test cannot isolate dispatch time. The table marks these paths with ↑. The common three-dimensional flow comparator is counted once. Accuracy misses are included in this engineering check.

### Blind choices

| Problem | Setting | Single ms | B16 ms | Gain | B64 ms | Gain |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers 3D | CC 56/25 | 48.38 | 47.902 | 1.01× | 41.765 | 1.1584× |
| Vortex pair | Bank R16 16/5 | 4.4148 | 0.52506 | 8.4083× ↑ | 0.12221 | 36.126× ↑ |
| Navier–Stokes 2D · vortex pair | Spectral 22/14 | 1.7937 | 0.1996 | 8.9865× ↑ | 0.048084 | 37.304× ↑ |
| Double shear | Bank R12 336/5 | 4.1205 | 0.6574 | 6.2678× ↑ | 0.29757 | 13.847× ↑ |
| Navier–Stokes 2D · double shear | Strip 640/12 | 1.7894 | 0.432 | 4.1421× ↑ | 0.33147 | 5.3982× ↑ |
| NS 3D span | Span R112 64/20 | 12.564 | 3.0087 | 4.176× ↑ | 1.9417 | 6.471× ↑ |
| NS 3D head | Head R96 128/30 | 23.858 | 6.2827 | 3.7974× ↑ | 5.4079 | 4.4117× ↑ |
| Navier–Stokes 3D · family B | Spectral 96/90 | 72.468 | 80.608 | 0.89903× | 84.27 | 0.85995× |
| Landau | Bank R16 64/224 | 20.867 | 5.0043 | 4.1698× ↑ | — | — |
| Vlasov–Poisson 4D · Landau | Spectral Strang 44/64 | 44.823 | 46.444 | 0.96511× | — | — |
| Two-stream | Bank R16 32/144 | 15.719 | 1.8057 | 8.7052× ↑ | 0.98514 | 15.956× ↑ |
| Vlasov–Poisson 4D · two-stream | Spectral Strang 32/104 | 23.338 | 13.982 | 1.6692× | 13.304 | 1.7543× |

### Strict oracle choices

| Problem | Setting | Single ms | B16 ms | Gain | B64 ms | Gain |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers 3D | CC 64/25 | 53.77 | 71.027 | 0.75704× | 65.867 | 0.81635× |
| Vortex pair | Bank R16 32/5 | 4.3919 | 0.47522 | 9.2418× ↑ | 0.12441 | 35.303× ↑ |
| Navier–Stokes 2D · vortex pair | Spectral 22/13 | 1.7523 | 0.20566 | 8.5205× ↑ | 0.046546 | 37.648× ↑ |
| Double shear | Bank R12 640/5 | 3.8316 | 0.41316 | 9.2739× ↑ | 0.13973 | 27.422× ↑ |
| Navier–Stokes 2D · double shear | Strip 640/12 | 1.7894 | 0.432 | 4.1421× ↑ | 0.33147 | 5.3982× ↑ |
| Navier–Stokes 3D · family B | Spectral 104/100 | 121.3 | 134.31 | 0.90312× | 138.07 | 0.8785× |
| Landau | Bank R16 64/224 | 20.867 | 5.0043 | 4.1698× ↑ | — | — |
| Vlasov–Poisson 4D · Landau | Spectral Strang 44/64 | 44.823 | 46.444 | 0.96511× | — | — |
| Two-stream | Bank R16 32/144 | 15.719 | 1.8057 | 8.7052× ↑ | 0.98514 | 15.956× ↑ |
| Vlasov–Poisson 4D · two-stream | Spectral Strang 32/104 | 23.338 | 13.982 | 1.6692× | 13.304 | 1.7543× |

## Timing uncertainty in the strict comparisons

Spread gives the typical range of repeats. Band gives the tolerance for calling a tie. Margin is the fraction of standard time saved by the model, including negative values when the model takes longer.

### Blind

| Comparison | B1 spread M / S | B1 band | B1 margin | B16 spread M / S | B16 band | B16 margin | B64 spread M / S | B64 band | B64 margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — / — | — | — | — / — | — | — | — / — | — | — |
| Burgers 3D | — / 0.5251% | — | — | — / 0.9179% | — | — | — / 0.2336% | — | — |
| Vortex pair | 15.16% / 7.795% | 45.47% | -146.1% | 17.62% / 12.96% | 52.86% | -163.1% | 18.57% / 6.084% | 55.7% | -154.2% |
| Double shear | 14.92% / 8.723% | 44.75% | -130.3% | 15.42% / 4.067% | 46.27% | -52.18% | 5.218% / 1.729% | 15.65% | +10.23% |
| NS 3D span | 1.336% / 0.3737% | 5% | — | 2.257% / 0.1684% | 6.772% | — | 0.593% / 0.09891% | 5% | — |
| NS 3D head | 0.4972% / 0.3737% | 5% | — | 0.4411% / 0.1684% | 5% | — | 0.05063% / 0.09891% | 5% | — |
| Landau | 1.842% / 0.6101% | 5.525% | +53.45% | 1.61% / 0.1329% | 5% | +89.23% | — / — | — | — |
| Two-stream | 2.426% / 0.8255% | 7.278% | +32.65% | 3.482% / 0.09716% | 10.45% | +87.09% | 1.723% / 0.04408% | 5.168% | +92.59% |

### Oracle

| Comparison | B1 spread M / S | B1 band | B1 margin | B16 spread M / S | B16 band | B16 margin | B64 spread M / S | B64 band | B64 margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — / — | — | — | — / — | — | — | — / — | — | — |
| Burgers 3D | — / 0.4531% | — | — | — / 0.4694% | — | — | — / 0.005992% | — | — |
| Vortex pair | 13.6% / 5.348% | 40.8% | -150.6% | 18.75% / 7.502% | 56.25% | -131.1% | 18.15% / 50.48% | 151.4% | -167.3% |
| Double shear | 5.243% / 8.723% | 26.17% | -114.1% | 12% / 4.067% | 36.01% | +4.36% | 6.662% / 1.729% | 19.99% | +57.85% |
| NS 3D span | — / 0.1842% | — | — | — / 0.2199% | — | — | — / 0.05229% | — | — |
| NS 3D head | — / 0.1842% | — | — | — / 0.2199% | — | — | — / 0.05229% | — | — |
| Landau | 1.842% / 0.6101% | 5.525% | +53.45% | 1.61% / 0.1329% | 5% | +89.23% | — / — | — | — |
| Two-stream | 2.426% / 0.8255% | 7.278% | +32.65% | 3.482% / 0.09716% | 10.45% | +87.09% | 1.723% / 0.04408% | 5.168% | +92.59% |

## Selection record

Of 584 development settings, 187 passed. All 187 were evaluated, followed by 32 batch timings of selected settings. The oracle uses the fastest qualifying measured single-query time on the evaluation cases, even if a different setting passed earlier. It only searches the development passes.

| Family | Side | Screened | Dev passes | Evaluated | Both pass | Median passes | Blind | Strict oracle | Guarded median oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | Model | 25 | 0 | 0 | 0 | 0 | — | — | — |
| Burgers 2D | Standard | 61 | 0 | 0 | 0 | 0 | — | — | — |
| Burgers 3D | Model | 25 | 0 | 0 | 0 | 0 | — | — | — |
| Burgers 3D | Standard | 34 | 15 | 15 | 9 | 15 | cell0049 · CC 56/25 | cell0054 · CC 64/25 | cell0049 · CC 56/25 |
| Navier–Stokes 2D · vortex pair | Model | 23 | 18 | 18 | 18 | 18 | cell0005 · Bank R16 16/5 | cell0008 · Bank R16 32/5 | cell0008 · Bank R16 32/5 |
| Navier–Stokes 2D · vortex pair | Standard | 94 | 44 | 44 | 39 | 44 | cell0047 · Spectral 22/14 | cell0046 · Spectral 22/13 | cell0046 · Spectral 22/13 |
| Navier–Stokes 2D · double shear | Model | 25 | 19 | 19 | 19 | 19 | cell0008 · Bank R12 336/5 | cell0013 · Bank R12 640/5 | cell0013 · Bank R12 640/5 |
| Navier–Stokes 2D · double shear | Standard | 66 | 20 | 20 | 20 | 20 | cell0087 · Strip 640/12 | cell0087 · Strip 640/12 | cell0087 · Strip 640/12 |
| Navier–Stokes 3D · family B | Span | 28 | 9 | 9 | 0 | 9 | cell0019 · Span R112 64/20 | — | cell0019 · Span R112 64/20 |
| Navier–Stokes 3D · family B | Head | 15 | 1 | 1 | 0 | 1 | cell0042 · Head R96 128/30 | — | cell0042 · Head R96 128/30 |
| Navier–Stokes 3D · family B | Standard | 117 | 12 | 12 | 8 | 12 | cell0129 · Spectral 96/90 | cell0139 · Spectral 104/100 | cell0129 · Spectral 96/90 |
| Vlasov–Poisson 4D · Landau | Model | 14 | 6 | 6 | 6 | 6 | cell0003 · Bank R16 64/224 | cell0003 · Bank R16 64/224 | cell0003 · Bank R16 64/224 |
| Vlasov–Poisson 4D · Landau | Standard | 20 | 15 | 15 | 15 | 15 | cell0017 · Spectral Strang 44/64 | cell0017 · Spectral Strang 44/64 | cell0017 · Spectral Strang 44/64 |
| Vlasov–Poisson 4D · two-stream | Model | 16 | 13 | 13 | 13 | 13 | cell0003 · Bank R16 32/144 | cell0003 · Bank R16 32/144 | cell0003 · Bank R16 32/144 |
| Vlasov–Poisson 4D · two-stream | Standard | 21 | 15 | 15 | 15 | 15 | cell0020 · Spectral Strang 32/104 | cell0020 · Spectral Strang 32/104 | cell0020 · Spectral Strang 32/104 |

The next table checks the change in error between cohorts. When no development setting passed, “dev only” identifies the closest numerical pass by the larger of median / median limit and worst / worst limit. It stays outside evaluation. Menu limits refer to each method’s tested range along each axis. Interior coordinates do not guarantee that every combination was tested.

| Problem | Side | Dev cases | Use | Setting | Dev error | Menu limits | Eval error | Eval / dev median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | Model | 16 | dev only | Bank R384 64/50 | 0.05553% / 1.633% | width max, mesh max, steps max | — | — |
| Burgers 2D | Standard | 16 | dev only | CC 96/30 | 0.3043% / 1.075% | mesh max | — | — |
| Burgers 3D | Model | 16 | dev only | Bank R640 40/50 | 0.06982% / 1.206% | width max, mesh max, steps max | — | — |
| Burgers 3D | Standard | 16 | blind | CC 56/25 | 0.3422% / 0.6997% | inside | 0.3408% / 1.099% | 0.99582× |
| Navier–Stokes 2D · vortex pair | Model | 16 | blind | Bank R16 16/5 | 0.5416% / 0.9573% | inside | 0.546% / 0.8992% | 1.0082× |
| Navier–Stokes 2D · vortex pair | Standard | 16 | blind | Spectral 22/14 | 0.2609% / 0.8063% | inside | 0.2415% / 0.87% | 0.92558× |
| Navier–Stokes 2D · double shear | Model | 16 | blind | Bank R12 336/5 | 0.5262% / 0.8098% | inside | 0.4282% / 0.7069% | 0.81376× |
| Navier–Stokes 2D · double shear | Standard | 16 | blind | Strip 640/12 | 0.5474% / 0.9568% | mesh max | 0.4392% / 0.7451% | 0.80235× |
| Navier–Stokes 3D · family B | Span | 16 | blind | Span R112 64/20 | 0.4082% / 0.9409% | inside | 0.4783% / 1.587% | 1.1718× |
| Navier–Stokes 3D · family B | Head | 16 | blind | Head R96 128/30 | 0.2164% / 0.992% | width fixed, mesh max, steps max | 0.1652% / 1.573% | 0.76362× |
| Navier–Stokes 3D · family B | Standard | 16 | blind | Spectral 96/90 | 0.1563% / 0.8591% | inside | 0.3066% / 1.145% | 1.9609× |
| Vlasov–Poisson 4D · Landau | Model | 16 | blind | Bank R16 64/224 | 0.5981% / 0.7567% | inside | 0.6035% / 0.7303% | 1.0091× |
| Vlasov–Poisson 4D · Landau | Standard | 16 | blind | Spectral Strang 44/64 | 0.682% / 0.7951% | inside | 0.6744% / 0.7813% | 0.98897× |
| Vlasov–Poisson 4D · two-stream | Model | 16 | blind | Bank R16 32/144 | 0.5965% / 0.7987% | mesh min | 0.6987% / 0.7817% | 1.1713× |
| Vlasov–Poisson 4D · two-stream | Standard | 16 | blind | Spectral Strang 32/104 | 0.6511% / 0.9339% | inside | 0.7764% / 0.9346% | 1.1926× |

### Which draws drove the worst-case exclusions?

Among settings meeting the 0.7% median limit, the worst-case guard can reject many settings because of the same draw. The development column lists the most frequent case indices and the number of settings they ruled out. A setting can miss multiple cases. Indices start at zero and refer to the local cohort. No case was dropped.

| Problem | Side | Dev median passes | Rejected by worst | Dev case (settings) | Blind eval cases over target |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D | Model | 19 | 19 | 10 (19), 14 (16), 15 (9) | — |
| Burgers 2D | Standard | 40 | 40 | 14 (40), 10 (31), 1 (15) | — |
| Burgers 3D | Model | 23 | 23 | 7 (23), 2 (22), 3 (6) | — |
| Burgers 3D | Standard | 29 | 14 | 2 (13), 7 (13) | 1 |
| Navier–Stokes 2D · vortex pair | Model | 20 | 2 | 15 (2) | 0 |
| Navier–Stokes 2D · vortex pair | Standard | 64 | 20 | 15 (19), 5 (12), 11 (3) | 0 |
| Navier–Stokes 2D · double shear | Model | 21 | 2 | 11 (2) | 0 |
| Navier–Stokes 2D · double shear | Standard | 22 | 2 | 11 (2), 6 (1) | 0 |
| Navier–Stokes 3D · family B | Span | 19 | 10 | 3 (8), 7 (8), 12 (8) | 1 |
| Navier–Stokes 3D · family B | Head | 14 | 13 | 12 (13), 3 (1), 7 (1) | 1 |
| Navier–Stokes 3D · family B | Standard | 55 | 43 | 7 (43), 8 (29), 3 (27) | 1 |
| Vlasov–Poisson 4D · Landau | Model | 6 | 0 | — | 0 |
| Vlasov–Poisson 4D · Landau | Standard | 15 | 0 | — | 0 |
| Vlasov–Poisson 4D · two-stream | Model | 13 | 0 | — | 0 |
| Vlasov–Poisson 4D · two-stream | Standard | 15 | 0 | — | 0 |

### What happened in the spectral gap?

The original timing gap mattered because a cheaper passing solver could have changed both flow comparisons. On the 16 new development cases, no spectral grid through side 88 qualified. The first qualifying side was 96. The fastest guarded choice was Spectral 96/90. Each row gives the errors at the smallest observed worst case and the fastest passing development setting, if any. Numerical rejections stay in the number tested.

| Side | Tested | Rejected | Steps minimizing worst | Median / worst | Dev passes | Fastest pass | Core ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 56 | 5 | 0 | 80 | 1.48% / 5.049% | 0 | — | — |
| 60 | 5 | 0 | 80 | 1.232% / 4.057% | 0 | — | — |
| 64 | 16 | 0 | 120 | 0.8053% / 3.118% | 0 | — | — |
| 72 | 16 | 2 | 120 | 0.5181% / 2.296% | 0 | — | — |
| 80 | 16 | 3 | 120 | 0.2981% / 1.539% | 0 | — | — |
| 88 | 23 | 9 | 120 | 0.1716% / 1.05% | 0 | — | — |
| 96 | 9 | 4 | 160 | 0.1141% / 0.817% | 4 | Spectral 96/90 | 72.491 |
| 104 | 9 | 5 | 160 | 0.06365% / 0.5421% | 3 | Spectral 104/100 | 121.49 |
| 112 | 9 | 6 | 160 | 0.04773% / 0.3565% | 3 | Spectral 112/100 | 122.89 |
| 128 | 9 | 7 | 160 | 0.04105% / 0.2075% | 2 | Spectral 128/120 | 194.09 |

## Measurement protocol

The [registered amendment](DESIGN.md) and [search menu](selection10.json) fix the cases, methods and timing rules. The Burgers cube uses widths 128, 192, 256, 320, 384, 448, 512, 640. Spectral flow in the cube uses sides 56, 60, 64, 72, 80, 88, 96, 104, 112, 128. At side 88 it tests 45, 50, 55, 60, 64, 65, 66, 67, 68, 69, 70, 71, 72, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120 nominal steps. Off-schedule output times incur linear interpolation. The bank is frozen. The narrow gaps in its stored Burgers coefficient spreads use adjacent-width averages for the trust radius. Both sides start with inputs on their own working grids or, for the kinetic problems, with parameters.

Each family runs in one isolated H200 job. Every setting runs on the same 16 development cases. Require numerical acceptance, median error ≤ 0.7% and worst error ≤ 1%. Rank by the single-request median through the common grid, pooling standard methods for that problem. Exact ties follow menu order. Record the ordered lists and first choices in `frozen.json` and log its hash before generating any evaluation references. Run all development passes once, in development time order, on 16 fresh paired cases. Each setting gets its own clock repetitions within that run. No cases are discarded. The two flow models in the cube share the exact same standard run.

~~~mermaid
flowchart LR
    A[Screen both sides on development cases] --> B[Freeze order and first choices]
    B --> C[Generate fresh evaluation cases]
    C --> D[Run every eligible setting once]
    D --> E[Report frozen choices including misses]
    D --> F[Find the fastest observed passes]
    E --> G[Measure fixed choices in batches]
    F --> G
    classDef blind fill:#d6f0ef,stroke:#16635f
    classDef optimistic fill:#fff0d6,stroke:#9a5f0c
    class B,E blind
    class F optimistic
~~~

Each method pays to convert its computed field to the same intermediate grid of side $K$. Output measures exactly the same interpolation from that grid to the requested side $n$, separately for each method. Burgers uses cubic interpolation with one-sided wall stencils. Other problems use periodic Fourier interpolation with the Nyquist mode split. The single-query total includes both parts. Medians of components can differ from the median total.

Compile and warm up each shape. Burn for 0.2 seconds before each timed block. Use float64, highest matrix multiplication precision and 3 synchronized repetitions. Take the median over repetitions then cases. Check the sum of encode, solve and decode through delivery against the independent total clock. Suppress stage splits if the discrepancy exceeds 20%. Exclude initialization of fixed geometry, compilation, score checks and copies to the host.

Batch 16 processes the full evaluation cohort. Batch 64 repeats those inputs 4 times, adding no independent cases. Divide synchronized vectorized time by the batch count. Each member undergoes the same delivery and scoring outside this clock. Skip a larger batch if the [workspace estimate](menu10.py) exceeds 115 decimal GB.

| Family | ID | Setting | Omitted batch | Estimated GB |
| --- | --- | --- | --- | --- |
| Vlasov–Poisson 4D · Landau | cell0003 | Bank R16 64/224 | 64 | 168.19 |
| Vlasov–Poisson 4D · Landau | cell0017 | Spectral Strang 44/64 | 64 | 172.21 |

Spread is the median over cases of $(\max t-\min t)/\mathrm{median}(t)$ across repetitions. The tie factor is one plus the larger of 5% and 3 times the higher of the two spreads. Times within that factor in either direction are tied. A batch shares one clock across its members. The band describes observed timing variation. It does not quantify population uncertainty.

## Cases and reference limits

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

## How to read the family measurements

[All 803 timed settings](points.csv) and [all 96 paired rows](comparisons.csv) give the numbers behind the comparisons. Use job and cell to join them. Each job link below opens its JSON with settings, inputs and synchronized repetitions. The [reproduction instructions](README.md) cover both reports and all 71 figures.

R is the retained bank width. A setting ends with source side / nominal steps. The first table lists distinct selections. The next separates source production and conversion, then reports the combined core clock and the single-query return. The last table divides model work into encoding, solving and evaluating the bank. All errors apply to delivered fields.

## Burgers 2D

Job [8494963](runs/b2p_1/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 96 and the requested side was 256. All times are milliseconds per request. IDs link the selected settings to development cells.

No setting passed on 16 development cases. The evaluation draw was generated and no solver ran on it.

![Burgers 2D timing and accuracy](figures/a10-b2-model.png)

## Burgers 3D

Job [8494959](runs/b3p_1/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 64 and the requested side was 128. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | cell0049 | blind, guarded median oracle | CC 56/25 | — | 56 | 36.86 | 0.3422% / 0.6997% | 48.38 | 0.3408% / 1.099% | 0.3408% / 0.3401% | newton 2, bicgstab 9.96 |
| Standard | cell0054 | strict oracle | CC 64/25 | — | 64 | 41.399 | 0.315% / 0.6824% | 53.77 | 0.3044% / 0.9204% | 0.3042% / 0.3042% | newton 2, bicgstab 10.1 |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | cell0049 | cell0059 | 1 | 48.176 | 0.19542 | 48.38 | 0.5251% | 0.3408% / 1.099% | 0.41811 | 48.8 | 0.8568% | newton 2, bicgstab 9.96 |
| Standard | cell0049 | cell0074 | 16 | 47.76 | 0.13763 | 47.902 | 0.9179% | 0.3408% / 1.099% | — | — | — | newton 2, bicgstab 9.96 |
| Standard | cell0049 | cell0075 | 64 | 41.652 | 0.1135 | 41.765 | 0.2336% | 0.3408% / 1.099% | — | — | — | newton 2, bicgstab 9.96 |
| Standard | cell0054 | cell0063 | 1 | 53.77 | 0 | 53.77 | 0.4531% | 0.3044% / 0.9204% | 0.44585 | 54.214 | 0.8224% | newton 2, bicgstab 10.1 |
| Standard | cell0054 | cell0076 | 16 | 71.027 | 0 | 71.027 | 0.4694% | 0.3044% / 0.9204% | — | — | — | newton 2, bicgstab 10.1 |
| Standard | cell0054 | cell0077 | 64 | 65.867 | 0 | 65.867 | 0.005992% | 0.3044% / 0.9204% | — | — | — | newton 2, bicgstab 10.1 |

![Burgers 3D timing and accuracy](figures/a10-b3-model.png)

## Navier–Stokes 2D · vortex pair

Job [8494964](runs/easyp_1/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 80 and the requested side was 256†. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0005 | blind | Bank R16 16/5 | 96 | 64 | 4.1787 | 0.5416% / 0.9573% | 4.4148 | 0.546% / 0.8992% | 0.546% / 0.546% | model 3.7 |
| Model | cell0008 | strict oracle, guarded median oracle | Bank R16 32/5 | 96 | 64 | 4.3401 | 0.5257% / 0.8548% | 4.3919 | 0.54% / 0.8493% | 0.54% / 0.54% | model 3.7 |
| Standard | cell0047 | blind | Spectral 22/14 | — | 22 | 1.6345 | 0.2609% / 0.8063% | 1.7937 | 0.2415% / 0.87% | 0.2415% / 0.2415% | direct |
| Standard | cell0046 | strict oracle, guarded median oracle | Spectral 22/13 | — | 22 | 1.6527 | 0.3048% / 0.8861% | 1.7523 | 0.2754% / 0.982% | 0.2754% / 0.2754% | direct |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0005 | cell0161 | 1 | 4.2407 | 0.17584 | 4.4148 | 15.16% | 0.546% / 0.8992% | 0.20015 | 4.6336 | 4.32% | model 3.7 |
| Model | cell0005 | cell0179 | 16 | 0.48637 | 0.031481 | 0.52506 | 17.62% | 0.546% / 0.8992% | — | — | — | model 3.7 |
| Model | cell0005 | cell0180 | 64 | 0.11349 | 0.0087161 | 0.12221 | 18.57% | 0.546% / 0.8992% | — | — | — | model 3.7 |
| Model | cell0008 | cell0162 | 1 | 4.2061 | 0.18387 | 4.3919 | 13.6% | 0.54% / 0.8493% | 0.20066 | 4.5963 | 4.366% | model 3.7 |
| Model | cell0008 | cell0181 | 16 | 0.44539 | 0.030358 | 0.47522 | 18.75% | 0.54% / 0.8493% | — | — | — | model 3.7 |
| Model | cell0008 | cell0182 | 64 | 0.11563 | 0.0088884 | 0.12441 | 18.15% | 0.54% / 0.8493% | — | — | — | model 3.7 |
| Standard | cell0047 | cell0117 | 1 | 1.604 | 0.18989 | 1.7937 | 7.795% | 0.2415% / 0.87% | 0.20082 | 1.9977 | 10.05% | direct |
| Standard | cell0047 | cell0183 | 16 | 0.16422 | 0.031187 | 0.1996 | 12.96% | 0.2415% / 0.87% | — | — | — | direct |
| Standard | cell0047 | cell0184 | 64 | 0.039549 | 0.008608 | 0.048084 | 6.084% | 0.2415% / 0.87% | — | — | — | direct |
| Standard | cell0046 | cell0118 | 1 | 1.5611 | 0.18636 | 1.7523 | 5.348% | 0.2754% / 0.982% | 0.19939 | 1.9602 | 10.17% | direct |
| Standard | cell0046 | cell0185 | 16 | 0.17342 | 0.032236 | 0.20566 | 7.502% | 0.2754% / 0.982% | — | — | — | direct |
| Standard | cell0046 | cell0186 | 64 | 0.03743 | 0.0090033 | 0.046546 | 50.48% | 0.2754% / 0.982% | — | — | — | direct |

| ID | Model | Encode | Solve | Evaluate bank | Native | Full-query split gap |
| --- | --- | --- | --- | --- | --- | --- |
| cell0005 | Bank R16 16/5 | 0.88161 | 3.2916 | 0.14138 | 4.2407 | 1.256% |
| cell0008 | Bank R16 32/5 | 0.80297 | 3.2856 | 0.1428 | 4.2061 | 0.4581% |

![Vortex pair timing and accuracy](figures/a10-easy-model.png)

## Navier–Stokes 2D · double shear

Job [8494962](runs/shearp_1/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 640 and the requested side was 1024. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0008 | blind | Bank R12 336/5 | 1024 | 1024 | 3.746 | 0.5262% / 0.8098% | 4.1205 | 0.4282% / 0.7069% | 0.4189% / 0.4089% | model 3.4 |
| Model | cell0013 | strict oracle, guarded median oracle | Bank R12 640/5 | 1024 | 1024 | 3.8011 | 0.5058% / 0.787% | 3.8316 | 0.393% / 0.6765% | 0.3921% / 0.3802% | model 3.4 |
| Standard | cell0087 | blind, strict oracle, guarded median oracle | Strip 640/12 | — | 640 | 1.9185 | 0.5474% / 0.9568% | 1.7894 | 0.4392% / 0.7451% | 0.433% / 0.4366% | direct |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0008 | cell0109 | 1 | 3.7691 | 0.35217 | 4.1205 | 14.92% | 0.4282% / 0.7069% | 0.82357 | 4.937 | 16.68% | model 3.4 |
| Model | cell0008 | cell0130 | 16 | 0.43546 | 0.21133 | 0.6574 | 15.42% | 0.4282% / 0.7069% | — | — | — | model 3.4 |
| Model | cell0008 | cell0131 | 64 | 0.1187 | 0.17845 | 0.29757 | 5.218% | 0.4282% / 0.7069% | — | — | — | model 3.4 |
| Model | cell0013 | cell0113 | 1 | 3.8316 | 0 | 3.8316 | 5.243% | 0.393% / 0.6765% | 0.8401 | 4.6734 | 17.98% | model 3.4 |
| Model | cell0013 | cell0132 | 16 | 0.41316 | 0 | 0.41316 | 12% | 0.393% / 0.6765% | — | — | — | model 3.4 |
| Model | cell0013 | cell0133 | 64 | 0.13973 | 0 | 0.13973 | 6.662% | 0.393% / 0.6765% | — | — | — | model 3.4 |
| Standard | cell0087 | cell0091 | 1 | 1.7894 | 0 | 1.7894 | 8.723% | 0.4392% / 0.7451% | 0.84243 | 2.6249 | 32.09% | direct |
| Standard | cell0087 | cell0134 | 16 | 0.432 | 0 | 0.432 | 4.067% | 0.4392% / 0.7451% | — | — | — | direct |
| Standard | cell0087 | cell0135 | 64 | 0.33147 | 0 | 0.33147 | 1.729% | 0.4392% / 0.7451% | — | — | — | direct |

| ID | Model | Encode | Solve | Evaluate bank | Native | Full-query split gap |
| --- | --- | --- | --- | --- | --- | --- |
| cell0008 | Bank R12 336/5 | 0.097509 | 3.5838 | 0.17728 | 3.7691 | 1.977% |
| cell0013 | Bank R12 640/5 | 0.096863 | 3.5938 | 0.20122 | 3.8316 | 1.316% |

![Double shear timing and accuracy](figures/a10-shear-model.png)

## Navier–Stokes 3D · family B

Job [8494958](runs/hardp_1/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 128 and the requested side was 256†. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Span | cell0019 | blind, guarded median oracle | Span R112 64/20 | 0.98 | 64 | 12.591 | 0.4082% / 0.9409% | 12.564 | 0.4783% / 1.587% | 0.4478% / 0.4564% | model 3 |
| Head | cell0042 | blind, guarded median oracle | Head R96 128/30 | 584 | 128 | 24.073 | 0.2164% / 0.992% | 23.858 | 0.1652% / 1.573% | 0.1579% / 0.1652% | model 3 |
| Standard | cell0129 | blind, guarded median oracle | Spectral 96/90 | — | 96 | 72.491 | 0.1563% / 0.8591% | 72.468 | 0.3066% / 1.145% | 0.2843% / 0.2882% | direct |
| Standard | cell0139 | strict oracle | Spectral 104/100 | — | 104 | 121.49 | 0.1131% / 0.5713% | 121.3 | 0.1968% / 0.7275% | 0.1893% / 0.1923% | direct |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Span | cell0019 | cell0160 | 1 | 11.674 | 0.8826 | 12.564 | 1.336% | 0.4783% / 1.587% | 5.6116 | 18.179 | 30.87% | model 3 |
| Span | cell0019 | cell0182 | 16 | 2.125 | 0.88373 | 3.0087 | 2.257% | 0.4783% / 1.587% | — | — | — | model 3 |
| Span | cell0019 | cell0183 | 64 | 1.0214 | 0.92026 | 1.9417 | 0.593% | 0.4783% / 1.587% | — | — | — | model 3 |
| Head | cell0042 | cell0169 | 1 | 23.858 | 0 | 23.858 | 0.4972% | 0.1652% / 1.573% | 5.6244 | 29.485 | 19.08% | model 3 |
| Head | cell0042 | cell0184 | 16 | 6.2827 | 0 | 6.2827 | 0.4411% | 0.1652% / 1.573% | — | — | — | model 3 |
| Head | cell0042 | cell0185 | 64 | 5.4079 | 0 | 5.4079 | 0.05063% | 0.1652% / 1.573% | — | — | — | model 3 |
| Standard | cell0129 | cell0170 | 1 | 71.375 | 1.0628 | 72.468 | 0.3737% | 0.3066% / 1.145% | 5.6078 | 78.072 | 7.183% | direct |
| Standard | cell0129 | cell0186 | 16 | 79.323 | 1.2696 | 80.608 | 0.1684% | 0.3066% / 1.145% | — | — | — | direct |
| Standard | cell0129 | cell0187 | 64 | 82.968 | 1.302 | 84.27 | 0.09891% | 0.3066% / 1.145% | — | — | — | direct |
| Standard | cell0139 | cell0173 | 1 | 120.11 | 1.1837 | 121.3 | 0.1842% | 0.1968% / 0.7275% | 5.6223 | 126.93 | 4.43% | direct |
| Standard | cell0139 | cell0188 | 16 | 132.87 | 1.4315 | 134.31 | 0.2199% | 0.1968% / 0.7275% | — | — | — | direct |
| Standard | cell0139 | cell0189 | 64 | 136.58 | 1.4943 | 138.07 | 0.05229% | 0.1968% / 0.7275% | — | — | — | direct |

| ID | Model | Encode | Solve | Evaluate bank | Native | Full-query split gap |
| --- | --- | --- | --- | --- | --- | --- |
| cell0019 | Span R112 64/20 | 1.157 | 9.1057 | 1.8082 | 11.674 | 2.071% |
| cell0042 | Head R96 128/30 | 3.3646 | 10.683 | 10.213 | 23.858 | 1.319% |

![NS 3D span timing and accuracy](figures/a10-hard-span.png)

![NS 3D head timing and accuracy](figures/a10-hard-head.png)

## Vlasov–Poisson 4D · Landau

Job [8495253](runs/landaup_2/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 80 and the requested side was 128†. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0003 | blind, strict oracle, guarded median oracle | Bank R16 64/224 | 96 | parameters | 20.876 | 0.5981% / 0.7567% | 20.867 | 0.6035% / 0.7303% | 0.5501% / 0.6035% | model 2 |
| Standard | cell0017 | blind, strict oracle, guarded median oracle | Spectral Strang 44/64 | — | 44 | 44.886 | 0.682% / 0.7951% | 44.823 | 0.6744% / 0.7813% | 0.6478% / 0.6744% | direct |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0003 | cell0034 | 1 | 18.759 | 2.1153 | 20.867 | 1.842% | 0.6035% / 0.7303% | 10.208 | 31.071 | 32.86% | model 2 |
| Model | cell0003 | cell0055 | 16 | 1.7608 | 3.2435 | 5.0043 | 1.61% | 0.6035% / 0.7303% | — | — | — | model 2 |
| Standard | cell0017 | cell0040 | 1 | 43.273 | 1.5545 | 44.823 | 0.6101% | 0.6744% / 0.7813% | 10.215 | 55.038 | 18.56% | direct |
| Standard | cell0017 | cell0056 | 16 | 44.287 | 2.1504 | 46.444 | 0.1329% | 0.6744% / 0.7813% | — | — | — | direct |

| ID | Model | Encode | Solve | Evaluate bank | Native | Full-query split gap |
| --- | --- | --- | --- | --- | --- | --- |
| cell0003 | Bank R16 64/224 | 0.06783 | 17.398 | 1.3371 | 18.759 | 0.1442% |

![Landau timing and accuracy](figures/a10-landau-model.png)

## Vlasov–Poisson 4D · two-stream

Job [8494961](runs/streamp_1/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 64 and the requested side was 128†. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0003 | blind, strict oracle, guarded median oracle | Bank R16 32/144 | 96 | parameters | 15.583 | 0.5965% / 0.7987% | 15.719 | 0.6987% / 0.7817% | 0.6987% / 0.678% | model 2.93 |
| Standard | cell0020 | blind, strict oracle, guarded median oracle | Spectral Strang 32/104 | — | 32 | 23.348 | 0.6511% / 0.9339% | 23.338 | 0.7764% / 0.9346% | 0.5077% / 0.7764% | direct |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0003 | cell0037 | 1 | 15.139 | 0.57521 | 15.719 | 2.426% | 0.6987% / 0.7817% | 8.8437 | 24.562 | 36.01% | model 2.93 |
| Model | cell0003 | cell0065 | 16 | 1.0983 | 0.70245 | 1.8057 | 3.482% | 0.6987% / 0.7817% | — | — | — | model 2.93 |
| Model | cell0003 | cell0066 | 64 | 0.2919 | 0.6928 | 0.98514 | 1.723% | 0.6987% / 0.7817% | — | — | — | model 2.93 |
| Standard | cell0020 | cell0045 | 1 | 22.739 | 0.58506 | 23.338 | 0.8255% | 0.7764% / 0.9346% | 8.8439 | 32.182 | 27.48% | direct |
| Standard | cell0020 | cell0067 | 16 | 13.277 | 0.70749 | 13.982 | 0.09716% | 0.7764% / 0.9346% | — | — | — | direct |
| Standard | cell0020 | cell0068 | 64 | 12.609 | 0.69501 | 13.304 | 0.04408% | 0.7764% / 0.9346% | — | — | — | direct |

| ID | Model | Encode | Solve | Evaluate bank | Native | Full-query split gap |
| --- | --- | --- | --- | --- | --- | --- |
| cell0003 | Bank R16 32/144 | 0.067106 | 14.664 | 0.5308 | 15.139 | 0.514% |

![Two-stream timing and accuracy](figures/a10-stream-model.png)

## Do the newly exposed menu limits matter?

**Post-data sensitivity.** A12 keeps the 16 difficult development draws from each of these families. It uses 16 new sealed evaluation cases per family. The Burgers menus extend to the full frozen bank widths. The shear menu reaches beyond the original strip choice. Each new job retests every previous development pass and includes larger sources. Every setting now pays a nonzero conversion to its common grid. The menus respond to the first screens and the grid conversion cost has changed. Use these as separate comparisons. They cannot replace a blank in the primary table. See the [registered schedules](edge12.json), [measurements](boundary-points.csv) and [paired rows](boundary-comparisons.csv).

**Burgers 2D.** The frozen bank missed the strict rule at every tested width. Even at full width 512, development case 10 reached 1.34%. The other 15 cases at this setting passed. Only CC 108/25 among the blind choices passed on the new evaluation draw.

**Burgers 3D.** The first tested width to clear development was 896. Bank R896 32/25 and CC 56/25 both passed on the sealed draw. The model took 9.13× as long as CC for single requests and 8.19× as long per query at batch 16.

The CC slowdown between phases is unexplained. Across the 15 primary cube schedules retested, evaluation times were 21%–31% higher than development times. In the separate boundary job, CC 56/25 rose from 36.529 to 43.18 ms (18.2%). On development clocks for both methods, the model took 10.8× as long as CC. The phases used different draws, so timing drift and case difficulty are confounded.

**Double shear.** The model led at batch 64 by 1.2546× with the new grid and evaluation draw. The primary comparison tied there. Several settings still touch a tested limit.

Of 208 development settings, 139 passed. All 139 were evaluated, followed by 14 batch timings of selected settings. The oracle uses the fastest qualifying measured single-query time on the evaluation cases, even if a different setting passed earlier. It only searches the development passes.

### A12 blind, median and worst

| Comparison | Model error | Standard error | Output ms M / S | B1 ms M / S | B1 verdict | B16 ms M / S | B16 verdict | B64 ms M / S | B64 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | 0.4669% / 0.9093% | — / 0.11136 | — / 29.678 | standard only | — / 6.1318 | standard only | — / 3.5441 | standard only |
| Burgers 3D | 0.1406% / 0.716% | 0.3911% / 0.7332% | 0.5329 / 0.51492 | 394.39 / 43.18 | standard 0.10949× | 339.7 / 41.466 | standard 0.12207× | 336.41 / 36.297 | standard 0.1079× |
| Double shear | 0.3199% / 0.7477% | 0.5338% / 0.9395% | 1.1151 / 1.1164 | 4.5072 / 2.2036 | standard 0.4889× | 0.84261 / 0.68841 | standard 0.81699× | 0.44653 / 0.56023 | model 1.2546× |

**One case out of 16 exceeded 1% for each failed setting below.** Development and sealed cohorts each have 16 cases. Case indices start at zero within each cohort. If a side had no pass, its row shows the smallest worst error in the failed phase for diagnosis. The excess is in percentage points (pp). $\nu$ is viscosity.

| No paired time at target | Model | Standard |
| --- | --- | --- |
| Burgers 2D | no development pass · Bank R512 48/25 · development case 10 ($\nu=0.010718$) · 1.34% (+0.340 pp) | pass |

### A12 oracle, median and worst

| Comparison | Model error | Standard error | Output ms M / S | B1 ms M / S | B1 verdict | B16 ms M / S | B16 verdict | B64 ms M / S | B64 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | 0.4595% / 0.8043% | — / 0.11412 | — / 29.558 | standard only | — / 7.0912 | standard only | — / 4.8452 | standard only |
| Burgers 3D | 0.1406% / 0.716% | 0.3911% / 0.7332% | 0.5329 / 0.51492 | 394.39 / 43.18 | standard 0.10949× | 339.7 / 41.466 | standard 0.12207× | 336.41 / 36.297 | standard 0.1079× |
| Double shear | 0.414% / 0.9161% | 0.5338% / 0.9395% | 1.1108 / 1.1164 | 4.2332 / 2.2036 | standard 0.52054× | 0.78647 / 0.68841 | tie 0.87532× | 0.42208 / 0.56023 | model 1.3273× |

**One case out of 16 exceeded 1% for each failed setting below.** Development and sealed cohorts each have 16 cases. Case indices start at zero within each cohort. If a side had no pass, its row shows the smallest worst error in the failed phase for diagnosis. The excess is in percentage points (pp). $\nu$ is viscosity.

| No paired time at target | Model | Standard |
| --- | --- | --- |
| Burgers 2D | no development pass · Bank R512 48/25 · development case 10 ($\nu=0.010718$) · 1.34% (+0.340 pp) | pass |

| Family | Side | Screened | Dev passes | Evaluated | Both pass | Median passes | Blind | Strict oracle | Guarded median oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | Model | 21 | 0 | 0 | 0 | 0 | — | — | — |
| Burgers 2D | Standard | 56 | 40 | 40 | 40 | 40 | cell0040 · CC 108/25 | cell0058 · CC 128/25 | cell0058 · CC 128/25 |
| Burgers 3D | Model | 14 | 9 | 9 | 9 | 9 | cell0005 · Bank R896 32/25 | cell0005 · Bank R896 32/25 | cell0005 · Bank R896 32/25 |
| Burgers 3D | Standard | 27 | 23 | 23 | 23 | 23 | cell0019 · CC 56/25 | cell0019 · CC 56/25 | cell0019 · CC 56/25 |
| Navier–Stokes 2D · double shear | Model | 21 | 21 | 21 | 21 | 21 | cell0011 · Bank R16 384/5 | cell0002 · Bank R12 336/5 | cell0002 · Bank R12 336/5 |
| Navier–Stokes 2D · double shear | Standard | 69 | 46 | 46 | 30 | 46 | cell0033 · Strip 448/12 | cell0033 · Strip 448/12 | cell0033 · Strip 448/12 |

| Problem | Side | Dev cases | Use | Setting | Dev error | Menu limits | Eval error | Eval / dev median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | Model | 16 | dev only | Bank R512 48/25 | 0.2024% / 1.34% | width max, mesh min | — | — |
| Burgers 2D | Standard | 16 | blind | CC 108/25 | 0.3942% / 0.9925% | inside | 0.4669% / 0.9093% | 1.1844× |
| Burgers 3D | Model | 16 | blind | Bank R896 32/25 | 0.125% / 0.8628% | mesh min | 0.1406% / 0.716% | 1.1251× |
| Burgers 3D | Standard | 16 | blind | CC 56/25 | 0.3421% / 0.6981% | inside | 0.3911% / 0.7332% | 1.1434× |
| Navier–Stokes 2D · double shear | Model | 16 | blind | Bank R16 384/5 | 0.4292% / 0.6668% | steps min | 0.3199% / 0.7477% | 0.74531× |
| Navier–Stokes 2D · double shear | Standard | 16 | blind | Strip 448/12 | 0.6389% / 0.9194% | mesh min | 0.5338% / 0.9395% | 0.8355× |

Among settings meeting the 0.7% median limit, the worst-case guard can reject many settings because of the same draw. The development column lists the most frequent case indices and the number of settings they ruled out. A setting can miss multiple cases. Indices start at zero and refer to the local cohort. No case was dropped.

| Problem | Side | Dev median passes | Rejected by worst | Dev case (settings) | Blind eval cases over target |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D | Model | 21 | 21 | 10 (21) | — |
| Burgers 2D | Standard | 56 | 16 | 10 (12), 1 (9), 14 (6) | 0 |
| Burgers 3D | Model | 14 | 5 | 7 (5) | 0 |
| Burgers 3D | Standard | 27 | 4 | 2 (4) | 0 |
| Navier–Stokes 2D · double shear | Model | 21 | 0 | — | 0 |
| Navier–Stokes 2D · double shear | Standard | 60 | 14 | 11 (14), 3 (13), 6 (6) | 0 |

| Family | Job | K | n | Aligned side | Reference side / steps | Dev seed | Eval seed | Training seeds | Min training distance | Min cohort distance | Dev reference gap | Eval reference gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | [8495298](runs/b2p_2/archive/output/result.json) | 192 | 256 | 128 | 2048 / 200 | 20261220801 | 20261221001 | 0, 1000 | 0.02174 | 0.08482 | — | — |
| Burgers 3D | [8495297](runs/b3p_2/archive/output/result.json) | 80 | 128 | 64 | 256 / 100 | 20261220802 | 20261221002 | 923701 | 0.168 | 0.3273 | — | — |
| Navier–Stokes 2D · double shear | [8495300](runs/shearp_2/archive/output/result.json) | 896 | 1024 | 256 | 2048 / 1600 | 20261220804 | 20261221004 | 2026121901 | 0.006289 | 0.009918 | — | — |

Every selected setting fit both vectorized batches.

### A12 · Burgers 2D

Job [8495298](runs/b2p_2/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 192 and the requested side was 256. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | cell0040 | blind | CC 108/25 | — | 108 | 27.87 | 0.3942% / 0.9925% | 29.678 | 0.4669% / 0.9093% | 0.4669% / 0.4669% | newton 2.04, bicgstab 9.17 |
| Standard | cell0058 | strict oracle, guarded median oracle | CC 128/25 | — | 128 | 28.29 | 0.3768% / 0.9726% | 29.558 | 0.4595% / 0.8043% | 0.4595% / 0.4595% | newton 2.06, bicgstab 9.15 |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | cell0040 | cell0077 | 1 | 29.537 | 0.13667 | 29.678 | 0.905% | 0.4669% / 0.9093% | 0.11136 | 29.805 | 0.3736% | newton 2.04, bicgstab 9.17 |
| Standard | cell0040 | cell0117 | 16 | 6.0939 | 0.037951 | 6.1318 | 6.195% | 0.4669% / 0.9093% | — | — | — | newton 2.04, bicgstab 9.17 |
| Standard | cell0040 | cell0118 | 64 | 3.5309 | 0.012877 | 3.5441 | 3.142% | 0.4669% / 0.9093% | — | — | — | newton 2.04, bicgstab 9.17 |
| Standard | cell0058 | cell0078 | 1 | 29.424 | 0.13805 | 29.558 | 0.8671% | 0.4595% / 0.8043% | 0.11412 | 29.669 | 0.3847% | newton 2.06, bicgstab 9.15 |
| Standard | cell0058 | cell0119 | 16 | 7.045 | 0.039008 | 7.0912 | 5.122% | 0.4595% / 0.8043% | — | — | — | newton 2.06, bicgstab 9.15 |
| Standard | cell0058 | cell0120 | 64 | 4.8306 | 0.01413 | 4.8452 | 2.272% | 0.4595% / 0.8043% | — | — | — | newton 2.06, bicgstab 9.15 |

### A12 · Burgers 3D

Job [8495297](runs/b3p_2/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 80 and the requested side was 128. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0005 | blind, strict oracle, guarded median oracle | Bank R896 32/25 | lat32768 | 128 | 393.75 | 0.125% / 0.8628% | 394.39 | 0.1406% / 0.716% | 0.1406% / 0.1397% | model 2.04 |
| Standard | cell0019 | blind, strict oracle, guarded median oracle | CC 56/25 | — | 56 | 36.529 | 0.3421% / 0.6981% | 43.18 | 0.3911% / 0.7332% | 0.3911% / 0.391% | newton 2, bicgstab 8.78 |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0005 | cell0064 | 1 | 394.2 | 0.1909 | 394.39 | 0.494% | 0.1406% / 0.716% | 0.5329 | 394.91 | 0.1349% | model 2.04 |
| Model | cell0005 | cell0073 | 16 | 339.56 | 0.13594 | 339.7 | 0.7767% | 0.1406% / 0.716% | — | — | — | model 2.04 |
| Model | cell0005 | cell0074 | 64 | 336.3 | 0.10877 | 336.41 | 0.1665% | 0.1406% / 0.716% | — | — | — | model 2.04 |
| Standard | cell0019 | cell0041 | 1 | 42.937 | 0.24224 | 43.18 | 1.609% | 0.3911% / 0.7332% | 0.51492 | 43.697 | 1.178% | newton 2, bicgstab 8.78 |
| Standard | cell0019 | cell0075 | 16 | 41.265 | 0.20119 | 41.466 | 0.9709% | 0.3911% / 0.7332% | — | — | — | newton 2, bicgstab 8.78 |
| Standard | cell0019 | cell0076 | 64 | 36.126 | 0.1711 | 36.297 | 0.2535% | 0.3911% / 0.7332% | — | — | — | newton 2, bicgstab 8.78 |

| ID | Model | Encode | Solve | Evaluate bank | Native | Full-query split gap |
| --- | --- | --- | --- | --- | --- | --- |
| cell0005 | Bank R896 32/25 | 0.66881 | 371.12 | 22.295 | 394.2 | 0.02597% |

### A12 · Navier–Stokes 2D · double shear

Job [8495300](runs/shearp_2/archive/output/result.json) used 16 development and 16 evaluation cases. The common side was 896 and the requested side was 1024. All times are milliseconds per request. IDs link the selected settings to development cells.

| Side | ID | Selection | Setting | Quadrature | Input | Dev ms | Dev error | Eval ms | Eval error | Aligned / displaced | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0011 | blind | Bank R16 384/5 | 1024 | 1024 | 4.0313 | 0.4292% / 0.6668% | 4.5072 | 0.3199% / 0.7477% | 0.3087% / 0.3078% | model 3.3 |
| Model | cell0002 | strict oracle, guarded median oracle | Bank R12 336/5 | 1024 | 1024 | 4.3685 | 0.5262% / 0.8098% | 4.2332 | 0.414% / 0.9161% | 0.4108% / 0.4139% | model 3.4 |
| Standard | cell0033 | blind, strict oracle, guarded median oracle | Strip 448/12 | — | 448 | 2.214 | 0.6389% / 0.9194% | 2.2036 | 0.5338% / 0.9395% | 0.5022% / 0.514% | direct |

| Side | ID | Cell | Batch | Native | Convert | Core | Spread | Error | Output | Total | Share | Iterations per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | cell0011 | cell0130 | 1 | 4.0132 | 0.49636 | 4.5072 | 6.872% | 0.3199% / 0.7477% | 1.1151 | 5.6268 | 19.82% | model 3.3 |
| Model | cell0011 | cell0157 | 16 | 0.46344 | 0.37054 | 0.84261 | 6.936% | 0.3199% / 0.7477% | — | — | — | model 3.3 |
| Model | cell0011 | cell0158 | 64 | 0.11263 | 0.3339 | 0.44653 | 4.538% | 0.3199% / 0.7477% | — | — | — | model 3.3 |
| Model | cell0002 | cell0135 | 1 | 3.7418 | 0.48591 | 4.2332 | 5.87% | 0.414% / 0.9161% | 1.1108 | 5.3514 | 20.76% | model 3.4 |
| Model | cell0002 | cell0159 | 16 | 0.4427 | 0.33145 | 0.78647 | 10.91% | 0.414% / 0.9161% | — | — | — | model 3.4 |
| Model | cell0002 | cell0160 | 64 | 0.11942 | 0.30242 | 0.42208 | 4.355% | 0.414% / 0.9161% | — | — | — | model 3.4 |
| Standard | cell0033 | cell0090 | 1 | 1.6653 | 0.5377 | 2.2036 | 4.516% | 0.5338% / 0.9395% | 1.1164 | 3.3151 | 33.68% | direct |
| Standard | cell0033 | cell0161 | 16 | 0.26382 | 0.41463 | 0.68841 | 3.185% | 0.5338% / 0.9395% | — | — | — | direct |
| Standard | cell0033 | cell0162 | 64 | 0.17681 | 0.38343 | 0.56023 | 0.9508% | 0.5338% / 0.9395% | — | — | — | direct |

| ID | Model | Encode | Solve | Evaluate bank | Native | Full-query split gap |
| --- | --- | --- | --- | --- | --- | --- |
| cell0011 | Bank R16 384/5 | 0.10848 | 3.8041 | 0.17924 | 4.0132 | 1.432% |
| cell0002 | Bank R12 336/5 | 0.10476 | 3.5693 | 0.17897 | 3.7418 | 1.83% |

## What changed from the previous report

A7’s replacement search could skip cheaper passes. Its large three-dimensional flow ratios depended on an incomplete spectral search. The new protocol expands the menus, increases both cohorts, requires headroom during development and tests every development pass. The oracle is separate from the locked choices. We also separate reconstruction fidelity from reference accuracy in the earlier float32 probes.

The previous A7 study used 4 development cases and 8 evaluation cases. Of 15 distinct median selections, 13 had development medians between 0.8% and 0.9995%. A setting just inside the target can miss on a second draw. Adding more expensive settings alone cannot address that variation.

The old replacement rule skipped to a low-error setting after a few attempts. We withdraw its interpretation as the cheapest way to reach the target. The table instead searches every single-query setting actually evaluated in A7 at the selection grid, requiring a passing evaluation median. This retrospective check changes the Burgers square verdict and narrows the double-shear gap. It cannot recover unmeasured settings.

| A7 comparison | Model | ms | Median / worst | Standard | ms | Median / worst | Cheapest observed ratio | Old replacement ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | Bank R192 16/15 | 14.084 | 0.8936% / 2.843% | CC 72/20 | 20.94 | 0.9087% / 1.175% | 1.4868× | 0.3576× |
| Burgers 3D | Bank R192 12/15 | 23.071 | 0.9136% / 2.604% | CC 28/20 | 24.355 | 0.8732% / 1.149% | 1.0557× | 1.0557× |
| Vortex pair | Bank R12 24/5 | 4.3235 | 0.7683% / 1.142% | Spectral 20/10 | 1.7188 | 0.7774% / 2.385% | 0.39756× | 0.39756× |
| Double shear | Bank R12 336/5 | 4.1657 | 0.4828% / 0.7325% | Strip 512/9 | 1.5875 | 0.9493% / 1.372% | 0.38109× | 0.1843× |
| NS 3D span | Span R96 64/15 | 8.3585 | 0.6548% / 1.148% | Spectral 80/120 | 54.083 | 0.5999% / 1.348% | 6.4704× (upper bound) | 4.3974× (upper bound) |
| NS 3D head | Head R96 80/10 | 18.697 | 0.4413% / 0.6307% | Spectral 80/120 | 54.083 | 0.5999% / 1.348% | 2.8926× (upper bound) | 2.8926× (upper bound) |
| Landau | Bank R16 80/256 | 21.48 | 0.8818% / 0.9304% | Spectral Strang 44/56 | 39.342 | 0.8418% / 0.918% | 1.8315× | 1.8315× |
| Two-stream | Bank R16 32/128 | 15.111 | 0.7714% / 0.8969% | Spectral Strang 32/88 | 20.767 | 0.822% / 0.9776% | 1.3742× | 1.3742× |

The A7 flow cube search left a gap between the measured spectral choices. Its ratios are upper bounds for the displayed models against a potentially cheaper standard. The later A9 replacement ratios of 19.131×, 15.262× used Spectral 128/160. We withdraw those as evidence of an intrinsic model advantage. A9 was a post-data check on the same cases. A10 fills the gap.

Restricting A7 to settings also timed at batch 16 changes some eligible settings. Both ratios in each row below use exactly the same pair. The Burgers square lead reverses when requests are processed together.

| A7 paired subset | Model | Standard | Single ratio | Batch ratio | Batch model median / worst | Batch standard median / worst |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | Bank R192 28/15 | CC 64/20 | 1.5114× | 0.45567× | 0.5055% / 1.357% | 0.946% / 1.222% |
| Burgers 3D | Bank R192 12/15 | CC 28/20 | 1.0557× | 0.61088× | 0.9136% / 2.604% | 0.8732% / 1.149% |
| Vortex pair | Bank R12 24/5 | Spectral 20/10 | 0.39756× | 0.32525× | 0.7683% / 1.142% | 0.7774% / 2.385% |
| Double shear | Bank R12 336/5 | Strip 512/9 | 0.38109× | 0.40948× | 0.4828% / 0.7325% | 0.9493% / 1.372% |
| NS 3D span | Span R96 80/15 | Spectral 80/120 | 6.3645× (upper bound) | 23.836× (upper bound) | 0.6548% / 1.148% | 0.5999% / 1.348% |
| NS 3D head | Head R96 80/10 | Spectral 80/120 | 2.8926× (upper bound) | 8.1403× (upper bound) | 0.4413% / 0.6307% | 0.5999% / 1.348% |
| Landau | Bank R16 80/256 | Spectral Strang 44/56 | 1.8315× | 15.33× | 0.8818% / 0.9304% | 0.8418% / 0.918% |
| Two-stream | Bank R16 32/128 | Spectral Strang 32/88 | 1.3742× | 4.8071× | 0.7714% / 0.8969% | 0.822% / 0.9776% |

### Direct float32 probes

The earlier float32 direct decoder ran at highest matmul precision. In the paired A7 probes, switching only the decoder to default precision reduced direct-query time by factors of 3.0× and 5.1× in the square and cube, respectively. The largest absolute shift in the median score was 0.01018 percentage points. The default results exceeded the 3e-05 reconstruction-fidelity limit by 22.3× to 63.2×. This gate checks agreement with a double-precision reconstruction. Its failure says nothing by itself about accuracy against the physical reference. Both precision settings missed the median accuracy target in the primary probes. These are measured diagnostic times for the full direct queries, including casts, solve and float64 return. They do not enter selection.

| Study and family | Job | n | Width | Highest ms | Median / worst | Default ms | Median / worst | Time ratio | Change in pp | Fidelity gap / limit | Default gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A7 · Burgers 2D | 8494256 | 1024 | 128 | 76.435 | 1.22% / 2.93% | 25.752 | 1.23% / 2.934% | 2.9681× | +0.01018 | 63.223× | audit failed |
| A7 · Burgers 3D | 8494258 | 128 | 128 | 830.97 | 1.339% / 3.085% | 161.77 | 1.339% / 3.083% | 5.1368× | +0.00036 | 22.302× | audit failed |
| A8 · Burgers 2D | 8494295 | 1024 | 128 | 75.201 | 1.22% / 2.93% | 25.025 | 1.23% / 2.934% | 3.005× | +0.01018 | 63.223× | audit failed |

## Provenance and checks

The new study used 11 Tufts H200 allocations (8494963, 8495298, 8494959, 8495297, 8494964, 8494958, 8494960, 8495253, 8494962, 8495300, 8494961) for 9.4944 GPU-hours. All 42 attempts together used 36.9183 of 60 GPU-hours, leaving 23.0817. Times come from Slurm elapsed seconds, including failed attempts. Each job ran under `/cluster/tufts/paralab/tawal01/max-resolution/`. Checksums and deletion receipts are archived.

Landau job 8494960 exhausted memory during warm-up of the vectorized conversion. Autotuning a float64 transpose of shape 64 × 2 × 80 × 80 × 80 × 80 needed another 41.94304 GB. We excluded the entire allocation, including its completed single requests. Amendment A11 reserves 3 common-grid buffers for that conversion. Job 8495253 repeated the full study with new disjoint development and evaluation draws. Only that job contributes to the primary Landau comparisons.

**Corroboration only.** Before the memory failure, [job 8494960](runs/landaup_1/archive/output/result.json) completed its sealed single requests with the same blind choices as the replacement. Bank R16 64/224 took 20.813 ms (0.5957% / 0.7489% median / worst) and Spectral Strang 44/64 took 44.801 ms (0.6958% / 0.7939%), a **2.153×** model advantage. The jobs used different draws. These earlier times are excluded from the rankings, paired results and verification totals.

| Attempt | Job | State | GPU seconds | Use | Commit | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [b2p_1](runs/b2p_1/verified.json) | 8494963 | COMPLETED | 1433 | used | [96e32c030d](runs/b2p_1/archive/MANIFEST.sha256) | [logs](runs/b2p_1/archive/logs) |
| [b2p_2](runs/b2p_2/verified.json) | 8495298 | COMPLETED | 1989 | used | [7099771a60](runs/b2p_2/archive/MANIFEST.sha256) | [logs](runs/b2p_2/archive/logs) |
| [b3p_1](runs/b3p_1/verified.json) | 8494959 | COMPLETED | 2316 | used | [96e32c030d](runs/b3p_1/archive/MANIFEST.sha256) | [logs](runs/b3p_1/archive/logs) |
| [b3p_2](runs/b3p_2/verified.json) | 8495297 | COMPLETED | 3499 | used | [7099771a60](runs/b3p_2/archive/MANIFEST.sha256) | [logs](runs/b3p_2/archive/logs) |
| [easyp_1](runs/easyp_1/verified.json) | 8494964 | COMPLETED | 2781 | used | [96e32c030d](runs/easyp_1/archive/MANIFEST.sha256) | [logs](runs/easyp_1/archive/logs) |
| [hardp_1](runs/hardp_1/verified.json) | 8494958 | COMPLETED | 7182 | used | [96e32c030d](runs/hardp_1/archive/MANIFEST.sha256) | [logs](runs/hardp_1/archive/logs) |
| [landaup_1](runs/landaup_1/verified.json) | 8494960 | FAILED | 3172 | A11 · Landau transpose | [96e32c030d](runs/landaup_1/archive/MANIFEST.sha256) | [logs](runs/landaup_1/archive/logs) |
| [landaup_2](runs/landaup_2/verified.json) | 8495253 | COMPLETED | 3140 | used | [d2af4953ce](runs/landaup_2/archive/MANIFEST.sha256) | [logs](runs/landaup_2/archive/logs) |
| [shearp_1](runs/shearp_1/verified.json) | 8494962 | COMPLETED | 2393 | used | [96e32c030d](runs/shearp_1/archive/MANIFEST.sha256) | [logs](runs/shearp_1/archive/logs) |
| [shearp_2](runs/shearp_2/verified.json) | 8495300 | COMPLETED | 2844 | used | [7099771a60](runs/shearp_2/archive/MANIFEST.sha256) | [logs](runs/shearp_2/archive/logs) |
| [streamp_1](runs/streamp_1/verified.json) | 8494961 | COMPLETED | 3431 | used | [96e32c030d](runs/streamp_1/archive/MANIFEST.sha256) | [logs](runs/streamp_1/archive/logs) |

Numerical checks admitted 1,128 cells and rejected 36. On 18,048 saved returns, the largest reconstruction discrepancy was 2.59e-11. Independent local scoring differed by at most 1.67e-16. Deliberately swapping cases or shifting times changed scores by at least 0.00736 and 0.0745, respectively, above the required 1e-07. The maximum accepted stage-sum gap was 3.309%.

| Attempt | Admitted | Rejected | Samples | Double replay maximum | Local maximum | Swap minimum | Shift minimum | Affinity warnings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b2p_1 | 86 | 0 | 1376 | 1.3e-14 | 5.55e-17 | 0.576 | 0.265 | 0 |
| b2p_2 | 121 | 0 | 1936 | 1.79e-14 | 2.78e-17 | 0.577 | 0.27 | 0 |
| b3p_1 | 78 | 0 | 1248 | 3.06e-15 | 1.39e-17 | 0.584 | 0.303 | 0 |
| b3p_2 | 77 | 0 | 1232 | 5.55e-15 | 3.47e-18 | 0.491 | 0.307 | 0 |
| easyp_1 | 187 | 0 | 2992 | 7.99e-15 | 2.78e-17 | 0.789 | 0.166 | 0 |
| hardp_1 | 154 | 36 | 2464 | 3.15e-14 | 1.67e-16 | 1.21 | 0.575 | 0 |
| landaup_2 | 57 | 0 | 912 | 2.59e-11 | 2.78e-17 | 0.00736 | 1.4 | 0 |
| shearp_1 | 136 | 0 | 2176 | 7.88e-14 | 6.94e-18 | 0.088 | 0.0745 | 0 |
| shearp_2 | 163 | 0 | 2608 | 1.24e-13 | 3.47e-18 | 0.0994 | 0.0768 | 0 |
| streamp_1 | 69 | 0 | 1104 | 3.73e-12 | 6.94e-18 | 0.0346 | 9.89 | 0 |

Reconstruct the model from saved coefficients and independently score every distinct stored return on the local CPU. For the negative controls, assign a different case or rotate the output times. Each must change the measured error. Numerical rejection and exceeding the accuracy target are recorded separately. A failed split suppresses the component times only.

### Primary jobs

| Family | Block | Cells | Rejected | Reason | Splits above tolerance |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D | development | 86 | 0 | — | — |
| Burgers 2D | evaluation and batching | 0 | 0 | — | — |
| Burgers 3D | development | 59 | 0 | — | — |
| Burgers 3D | evaluation and batching | 19 | 0 | — | — |
| Navier–Stokes 2D · vortex pair | development | 117 | 0 | — | — |
| Navier–Stokes 2D · vortex pair | evaluation and batching | 70 | 0 | — | — |
| Navier–Stokes 2D · double shear | development | 91 | 0 | — | — |
| Navier–Stokes 2D · double shear | evaluation and batching | 45 | 0 | — | — |
| Navier–Stokes 3D · family B | development | 160 | 36 | nonfinite (34), error above unity (2) | — |
| Navier–Stokes 3D · family B | evaluation and batching | 30 | 0 | — | — |
| Vlasov–Poisson 4D · Landau | development | 34 | 0 | — | — |
| Vlasov–Poisson 4D · Landau | evaluation and batching | 23 | 0 | — | — |
| Vlasov–Poisson 4D · two-stream | development | 37 | 0 | — | — |
| Vlasov–Poisson 4D · two-stream | evaluation and batching | 32 | 0 | — | — |

### Boundary checks

| Family | Block | Cells | Rejected | Reason | Splits above tolerance |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D | development | 77 | 0 | — | — |
| Burgers 2D | evaluation and batching | 44 | 0 | — | — |
| Burgers 3D | development | 41 | 0 | — | — |
| Burgers 3D | evaluation and batching | 36 | 0 | — | — |
| Navier–Stokes 2D · double shear | development | 90 | 0 | — | — |
| Navier–Stokes 2D · double shear | evaluation and batching | 73 | 0 | — | — |

## What remains open

With 16 evaluation cases, a single difficult draw can remove a strict comparison. An empty development pool leaves that side untested on the sealed cohort. The finite search does not establish the global optimum. The batch experiment holds settings fixed, so optimal throughput and the isolated dispatch cost remain open. Larger grids still lack independent finer truth.

## Glossary

- **Model, M, bank and R** mean the learned solver, its table abbreviation, its fixed set of basis functions and the number retained. Span fits coefficients from the equations. Head uses a learned coefficient map. Encode prepares the starting coefficients. Solve advances them. Bank evaluation turns coefficients into field values.
- **Standard, S and NS** mean the grid solver, its table abbreviation and Navier–Stokes flow. CC uses centered differences and Crank–Nicolson stepping, with shorter startup steps. Spectral or CN/AB2 evolves Fourier modes. Strip uses the repeated part of a shear flow. FD-FFT uses finite differences and a Fourier transform. Strang alternates particle transport and field updates.
- **Setting, mesh, quadrature and input** identify the method, width when applicable, source side / nominal steps, integration rule and initial grid side. Source means where the answer first becomes a grid. Iterations count solver updates per actual advance. Direct means no iterative linear solve.
- **Native, convert, core and output** measure producing the source field, converting to the common grid, their combined time and the final common interpolation. Share divides output by total. Total times the full delivery. Gap measures disagreement between the separate stage sum and the independently timed full call.
- **Dev, eval and blind** refer to choosing settings on development cases, testing on fresh evaluation cases and retaining the first choices even if they miss. The oracle picks the fastest evaluation pass among the development passes. Strict requires both median and maximum to qualify. Guarded median keeps the worst-case screen during development and scores only the median on evaluation. Median-only selection drops the guard and uses development data throughout. Both pass counts strict successes for a single side.
- **S min** uses the faster of single and batched standard time per request at the same setting. Its ratio uses the batched model time. The paired plots show the original measurements with both sides batched.
- **B, ms, spread and gain** specify requests per batch, milliseconds per request, relative repeat range and single time divided by batch time per query. ↑ flags at least a doubling of throughput. The band is the fractional tolerance used for a timing tie. Ratio divides standard time by model time. Margin divides the time saved by the model by standard time.
- **Error, median, worst and pp** denote relative discrepancy, the middle of the case scores, the largest case score and percentage points. Reference gap compares independent spatial resolutions. A dash marks missing or inapplicable data. A fidelity gate checks whether saved coefficients reconstruct the computed field.
- **ID, cell, job and commit** locate the development choice, a timed setting, the isolated allocation and the source revision. A seed generates the input cases. Admitted and rejected count numerical checks, independent of the accuracy target. Samples count distinct saved returns. Replay and local maxima measure discrepancies upon reconstruction and rescoring. Swap and shift minima measure effects of wrong case and time assignments. An affinity warning concerns CPU thread placement. GB uses decimal bytes.
