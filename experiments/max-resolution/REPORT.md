# How long does each solver take before returning the requested grid?

At the 1% target every problem uses small working grids. Most of the extra cost at large sizes comes from returning the fields. We count one comparison for each family and model. The two models for the same flow share cases and a comparator.

**Both methods qualified in 3 of 8 comparisons** at the selection grid. The model was faster before output for Landau and two-stream. The standard solver was faster for the vortex pair. The other comparisons have no speed verdict at the target.

**Blind evaluation on 8 fresh cases per family.** The primary rule uses median error ≤ 1%. A second selection requires every case to pass. All errors are provisional, measured at sampled locations. A failure on either side prevents a speed claim. The same settings recur across output sizes.

## Blind comparison before the shared output step

The model advances coefficients of a fixed set of learned fields, the bank. The standard solver advances fields on a grid. Times are milliseconds per query. A setting shows bank width R when applicable, then source grid side / nominal steps. Each side pays for its own computation and conversion to the common grid K. Spread is the typical range of repeats as a percentage of their median. Accuracy for this clock is measured after delivering the selection grid. Each requested size is scored again. The ratio is standard time divided by model time. Above one favors the model, subject to the timing band. Error pairs give median / worst. “Only” reports accuracy eligibility, without a speed verdict.

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 96 | Bank R128 28/10 | 8.8723 | 5.698% | 1.187% / 2.758% | CC 32/25 | 20.407 | 2.363% | 1.236% / 2.698% | 17.09% | — | neither |
| Burgers 3D | 48 | Bank R128 16/15 | 17.805 | 2.287% | 1.351% / 3.193% | CC 24/20 | 23.878 | 5.252% | 1.082% / 1.322% | 15.75% | — | neither |
| Vortex pair | 64 | Bank R12 24/5 | 4.3235 | 8.931% | 0.7683% / 1.142% | Spectral 20/10 | 1.7188 | 16.81% | 0.7774% / 2.385% | 50.44% | 0.39756× | standard |
| Double shear | 512 | Bank R8 512/3 | 3.1021 | 21.07% | 1.087% / 1.703% | Strip 512/9 | 1.5875 | 14.44% | 0.9493% / 1.372% | 63.2% | — | standard only |
| NS 3D span | 80 | Span R64 44/10 | 6.26 | 3.261% | 1.715% / 2.522% | Spectral 60/40 | 10.712 | 2.098% | 2.165% / 6.165% | 9.783% | — | neither |
| NS 3D head | 80 | Head R96 80/10 | 18.697 | 1.38% | 0.4413% / 0.6307% | Spectral 60/40 | 10.712 | 2.098% | 2.165% / 6.165% | 6.295% | — | model only |
| Landau | 80 | Bank R16 80/256 | 21.48 | 2.13% | 0.8818% / 0.9304% | Spectral Strang 44/56 | 39.342 | 0.7246% | 0.8418% / 0.918% | 6.389% | 1.8315× | model |
| Two-stream | 80 | Bank R16 32/128 | 15.111 | 3.842% | 0.7714% / 0.8969% | Spectral Strang 32/88 | 20.767 | 1.276% | 0.822% / 0.9776% | 11.53% | 1.3742× | model |

**A timing lead at the selection grid does not guarantee accuracy at every output.** On Landau, both sides pass at $n=128$. The same model misses the median target at $n=64, 160, 256, 288$. Strang passes throughout. At $n=64$ the model median is 0.4928% on the original nodes and 1.078% on the displaced nodes. The displaced nodes change with the requested grid. Variation across those samples limits any claim about the entire field.

Before output the blind median choices have 3.626% median repeat spread and 23.34% at the 90th percentile. These summaries count each side of each comparison. The two three-dimensional flow models share the same standard measurements.

For each case use $(\max t-\min t)/\mathrm{median}(t)$ over repeats. The multiplicative tie band is one plus the larger of 5% and 3 times the higher of the two median spreads. Spreads are computed separately for each clock and size. Tie bands describe repeatability on this GPU. They are not population confidence intervals.

### What each method pays to reach the common grid

Model native time includes encoding, solving and evaluating the bank on its own source grid. Standard solve stops on the standard source. Here each spread refers to that time before conversion. Convert is the extra time each method pays to reach K. The anchor is the requested side used for selection. Stage medians can differ from the median of full calls.

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 256 | 0.12182 | 8.4304 | 0.20774 | 8.7523 | 5.707% | 0.12318 | 0.0797% | model 2.55 | 20.262 | 2.355% | 0.14207 | newton 2.07, bicgstab 6.94 |
| Burgers 3D | 128 | 0.21104 | 15.769 | 1.7984 | 17.649 | 2.269% | 0.14399 | 0.7024% | model 2.43 | 23.707 | 5.248% | 0.17372 | newton 2.05, bicgstab 7.55 |
| Vortex pair | 256 | 0.94515 | 3.1049 | 0.14535 | 4.1376 | 9.349% | 0.18646 | 1.245% | model 3.6 | 1.5173 | 18.72% | 0.19494 | direct |
| Double shear | 1024 | 0.09959 | 2.9453 | 0.18328 | 3.1021 | 21.07% | 0 | 3.388% | model 4.33 | 1.5875 | 14.44% | 0 | direct |
| NS 3D span | 128 | 1.0973 | 3.2255 | 1.7879 | 5.7584 | 3.612% | 0.49554 | 4.598% | model 3 | 10.168 | 2.173% | 0.54086 | direct |
| NS 3D head | 128 | 3.3465 | 3.7056 | 12.022 | 18.697 | 1.38% | 0 | 1.86% | model 3 | 10.168 | 2.173% | 0.54086 | direct |
| Landau | 128 | 0.065556 | 19.558 | 1.9294 | 21.48 | 2.13% | 0 | 0.2221% | model 2 | 37.779 | 0.7285% | 1.5643 | direct |
| Two-stream | 128 | 0.065133 | 13.286 | 0.51949 | 13.907 | 4.041% | 1.2033 | 0.1681% | model 2.98 | 19.555 | 1.356% | 1.2154 | direct |

## What the common output step costs

At the largest returned grids, the identical final interpolation accounts for 64.36% to 99.48% of measured total time across the blind median choices. Differences in grid conversion before that step remain charged to each method.

Both methods now return the same shape to the final interpolation. Each executes exactly the same operation from that grid to the requested side. Using a fixed intermediate grid isolates the final cost. A direct transfer from a smaller source could be cheaper. Share is median interpolation time divided by median full-query time. Margin is the percentage of standard time saved by the model. A negative margin means the model took longer.

† marks outputs with no finer reference. Above the reference side the aligned nodes repeat. The displaced nodes use the interpolated finite reference. These scores measure consistency with that reference. They cannot establish that all scales on the larger grid are resolved.

| Comparison | n | Model output | Share | Total | Median / worst | Standard output | Share | Total | Median / worst | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 32768† | 45.739 | 82.99% | 55.115 | 1.187% / 2.759% | 45.741 | 67.56% | 67.701 | 1.236% / 2.698% | — | — | neither |
| Burgers 3D | 1024† | 56.686 | 76.01% | 74.572 | 1.35% / 3.196% | 56.657 | 70.49% | 80.381 | 1.083% / 1.323% | — | — | neither |
| Vortex pair | 32768† | 161.14 | 97.49% | 165.28 | 0.7683% / 1.142% | 161.79 | 99% | 163.43 | 0.7774% / 2.385% | 0.98883× | -1.129% | tie |
| Double shear | 32768† | 340.49 | 99.11% | 343.54 | 1.086% / 1.67% | 340.81 | 99.48% | 342.6 | 0.9487% / 1.372% | — | — | standard only |
| NS 3D span | 512† | 33.65 | 84.33% | 39.903 | 1.708% / 2.522% | 33.643 | 75.85% | 44.353 | 2.172% / 6.165% | — | — | neither |
| NS 3D head | 512† | 33.684 | 64.36% | 52.334 | 0.4375% / 0.6307% | 33.643 | 75.85% | 44.353 | 2.172% / 6.165% | — | — | model only |
| Landau | 288† | 127.63 | 85.58% | 149.13 | 1.063% / 1.074% | 128.4 | 76.6% | 167.63 | 0.865% / 0.9142% | — | — | standard only |
| Two-stream | 288† | 127.87 | 89.63% | 142.67 | 0.7714% / 0.9353% | 128.14 | 86.01% | 148.98 | 0.9423% / 1.167% | 1.0442× | +4.236% | tie |

![Blind comparison before output and full times by size](figures/overview.png)

| Comparison | Model faster | Standard faster | Tie | Model only | Standard only | Neither passes |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | — | — | — | — | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| Burgers 3D | — | — | — | — | — | 128, 256, 512, 1024 |
| Vortex pair | — | 256, 512, 1024, 2048, 4096, 8192, 16384 | 32768 | — | — | — |
| Double shear | — | — | — | — | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | — |
| NS 3D span | — | — | — | — | — | 128, 256, 512 |
| NS 3D head | — | — | — | 128, 256, 512 | — | — |
| Landau | 32, 96, 128, 192, 224 | — | — | — | 64, 160, 256, 288 | — |
| Two-stream | 32, 64, 96, 128, 160, 192, 224, 256 | — | 288 | — | — | — |

## Blind selection with both median and worst at target

**Both methods qualified in 4 of 8 comparisons** at the selection grid. The model was faster before output for Landau and two-stream. The standard solver was faster for Burgers 3D and the vortex pair. The other comparisons have no speed verdict at the target.

Neither flow cube comparison has a qualifying spectral setting on the primary development menu. Its displayed time is diagnostic. The separate larger-source check tests this limit.

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 96 | Bank R192 28/15 | 14.104 | 5.988% | 0.5055% / 1.357% | CC 64/20 | 21.317 | 4.553% | 0.946% / 1.222% | 17.96% | — | neither |
| Burgers 3D | 48 | Bank R512 16/50 | 238.84 | 0.7234% | 0.2156% / 0.7639% | CC 36/30 | 34.389 | 1.866% | 0.4685% / 0.5788% | 5.599% | 0.14398× | standard |
| Vortex pair | 64 | Bank R16 32/5 | 4.525 | 3.953% | 0.5093% / 0.6132% | Spectral 24/15 | 1.8131 | 19.79% | 0.3057% / 0.6646% | 59.38% | 0.40069× | standard |
| Double shear | 512 | Bank R12 336/5 | 4.1657 | 7.901% | 0.4828% / 0.7325% | Strip 512/9 | 1.5875 | 14.44% | 0.9493% / 1.372% | 43.31% | — | model only |
| NS 3D span | 80 | Span R96 80/15 | 8.4976 | 2.354% | 0.6548% / 1.148% | Spectral 80/120 | 54.083 | 0.6498% | 0.5999% / 1.348% | 7.063% | — | neither |
| NS 3D head | 80 | Head R96 80/10 | 18.697 | 1.38% | 0.4413% / 0.6307% | Spectral 80/120 | 54.083 | 0.6498% | 0.5999% / 1.348% | 5% | — | model only |
| Landau | 80 | Bank R16 80/256 | 21.48 | 2.13% | 0.8818% / 0.9304% | Spectral Strang 44/56 | 39.342 | 0.7246% | 0.8418% / 0.918% | 6.389% | 1.8315× | model |
| Two-stream | 80 | Bank R16 32/128 | 15.111 | 3.842% | 0.7714% / 0.8969% | Spectral Strang 32/96 | 22.479 | 1.067% | 0.736% / 0.895% | 11.53% | 1.4875× | model |

| Comparison | n | Model output | Share | Total | Median / worst | Standard output | Share | Total | Median / worst | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 32768† | 45.748 | 75.76% | 60.386 | 0.5057% / 1.358% | 45.74 | 68.25% | 67.018 | 0.946% / 1.222% | — | — | neither |
| Burgers 3D | 1024† | 57.042 | 19.33% | 295.09 | 0.2149% / 0.761% | 56.659 | 62.51% | 90.642 | 0.4686% / 0.579% | 0.30717× | -225.6% | standard |
| Vortex pair | 32768† | 161.15 | 97.25% | 165.71 | 0.5093% / 0.6132% | 161.79 | 98.87% | 163.64 | 0.3057% / 0.6646% | 0.98753× | -1.263% | tie |
| Double shear | 32768† | 343.55 | 98.8% | 347.71 | 0.4834% / 0.7313% | 340.81 | 99.48% | 342.6 | 0.9487% / 1.372% | — | — | model only |
| NS 3D span | 512† | 33.67 | 79.82% | 42.184 | 0.6398% / 1.153% | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | — | — | neither |
| NS 3D head | 512† | 33.684 | 64.36% | 52.334 | 0.4375% / 0.6307% | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | — | — | model only |
| Landau | 288† | 127.63 | 85.58% | 149.13 | 1.063% / 1.074% | 128.4 | 76.6% | 167.63 | 0.865% / 0.9142% | — | — | standard only |
| Two-stream | 288† | 127.87 | 89.63% | 142.67 | 0.7714% / 0.9353% | 128.06 | 85.06% | 150.56 | 0.8678% / 1.099% | — | — | model only |

![Blind worst-case selection](figures/strict-overview.png)

| Comparison | Model faster | Standard faster | Tie | Model only | Standard only | Neither passes |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | — | — | — | — | — | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| Burgers 3D | — | 128, 256, 512, 1024 | — | — | — | — |
| Vortex pair | — | 256, 512, 1024, 2048, 4096, 8192, 16384 | 32768 | — | — | — |
| Double shear | — | — | — | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | — | — |
| NS 3D span | — | — | — | — | — | 128, 256, 512 |
| NS 3D head | — | — | — | 128, 256, 512 | — | — |
| Landau | 32, 96, 128, 192, 224 | — | — | — | 64, 160, 256, 288 | — |
| Two-stream | 32, 128, 192, 224 | — | — | 64, 96, 160, 256, 288 | — | — |

### Double shear and the bank-only flow

Double shear uses a common grid of side 512. Under the blind median rule, only the standard solver qualifies before output. At $n=32768$, only the standard solver qualifies after output. The same return operation took 340.49 ms for the model and 340.81 ms for the standard solver. The bank-only flow uses a common grid of side 80. Under the blind median rule, both methods miss the target before output. At $n=512$, both methods miss the target after output. The same return operation took 33.65 ms for the model and 33.643 ms for the standard solver.

| Blind comparison | Rule | Before output | n | Model total | Median / worst | Standard total | Median / worst | Band | Margin | Delivered outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Double shear | Median | standard only | 32768† | 343.54 | 1.086% / 1.67% | 342.6 | 0.9487% / 1.372% | 5% | — | standard only |
| Double shear | Median and worst | model only | 32768† | 347.71 | 0.4834% / 0.7313% | 342.6 | 0.9487% / 1.372% | 5% | — | model only |
| NS 3D span | Median | neither | 512† | 39.903 | 1.708% / 2.522% | 44.353 | 2.172% / 6.165% | 5% | — | neither |
| NS 3D span | Median and worst | neither | 512† | 42.184 | 0.6398% / 1.153% | 87.709 | 0.5999% / 1.326% | 5% | — | neither |

## What happens when queries are batched?

Time a vectorized batch of 16 requests containing two copies of the 8 cases. Divide by batch size. The repeated cases add no statistical information. Each returned field is separately interpolated and scored outside this batch clock. An upward arrow marks at least a doubling of throughput, evidence that dispatch overhead or low utilization matters for the single-query latency. It does not measure how much of that time is dispatch. Batching also changes kernel efficiency and iterative work. The choices were selected for single queries.

On the blind median choices, 12 of 15 distinct paths show this sensitivity, counting the shared flow comparator once. The paths below the threshold are Spectral on Navier–Stokes 3D · family B (1.2544×), Spectral Strang on Vlasov–Poisson 4D · Landau (0.96701×), Spectral Strang on Vlasov–Poisson 4D · two-stream (1.5817×).

### Median · blind

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 8.8723 | 2.4596 | 3.6072× ↑ | 1.187% / 2.758% | 20.407 | 1.9455 | 10.49× ↑ | 1.236% / 2.698% | 49.59% | — | neither |
| Burgers 3D | 17.805 | 5.5446 | 3.2112× ↑ | 1.351% / 3.193% | 23.878 | 4.0142 | 5.9485× ↑ | 1.082% / 1.322% | 21.91% | — | neither |
| Vortex pair | 4.3235 | 0.50592 | 8.5457× ↑ | 0.7683% / 1.142% | 1.7188 | 0.16455 | 10.445× ↑ | 0.7774% / 2.385% | 63.85% | 0.32525× | standard |
| Double shear | 3.1021 | 0.43268 | 7.1695× ↑ | 1.087% / 1.703% | 1.5875 | 0.26014 | 6.1026× ↑ | 0.9493% / 1.372% | 32.35% | — | standard only |
| NS 3D span | 6.26 | 1.6806 | 3.725× ↑ | 1.715% / 2.522% | 10.712 | 8.5395 | 1.2544× | 2.165% / 6.165% | 8.65% | — | neither |
| NS 3D head | 18.697 | 6.7725 | 2.7607× ↑ | 0.4413% / 0.6307% | 10.712 | 8.5395 | 1.2544× | 2.165% / 6.165% | 5% | — | model only |
| Landau | 21.48 | 2.6538 | 8.0941× ↑ | 0.8818% / 0.9304% | 39.342 | 40.684 | 0.96701× | 0.8418% / 0.918% | 5.681% | 15.33× | model |
| Two-stream | 15.111 | 2.7313 | 5.5326× ↑ | 0.7714% / 0.8969% | 20.767 | 13.13 | 1.5817× | 0.822% / 0.9776% | 6.695% | 4.8071× | model |

### Median and worst · blind

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 14.104 | 5.3978 | 2.613× ↑ | 0.5055% / 1.357% | 21.317 | 2.4596 | 8.6667× ↑ | 0.946% / 1.222% | 51.59% | — | neither |
| Burgers 3D | 238.84 | 238.15 | 1.0029× | 0.2156% / 0.7639% | 34.389 | 9.2965 | 3.6991× ↑ | 0.4685% / 0.5788% | 9.345% | 0.039036× | standard |
| Vortex pair | 4.525 | 0.5202 | 8.6986× ↑ | 0.5093% / 0.6132% | 1.8131 | 0.17903 | 10.128× ↑ | 0.3057% / 0.6646% | 54.58% | 0.34416× | standard |
| Double shear | 4.1657 | 0.63529 | 6.5572× ↑ | 0.4828% / 0.7325% | 1.5875 | 0.26014 | 6.1026× ↑ | 0.9493% / 1.372% | 33.3% | — | model only |
| NS 3D span | 8.4976 | 2.3128 | 3.6741× ↑ | 0.6548% / 1.148% | 54.083 | 55.13 | 0.98101× | 0.5999% / 1.348% | 8.564% | — | neither |
| NS 3D head | 18.697 | 6.7725 | 2.7607× ↑ | 0.4413% / 0.6307% | 54.083 | 55.13 | 0.98101× | 0.5999% / 1.348% | 5% | — | model only |
| Landau | 21.48 | 2.6538 | 8.0941× ↑ | 0.8818% / 0.9304% | 39.342 | 40.684 | 0.96701× | 0.8418% / 0.918% | 5.681% | 15.33× | model |
| Two-stream | 15.111 | 2.7313 | 5.5326× ↑ | 0.7714% / 0.8969% | 22.479 | 14.132 | 1.5906× | 0.736% / 0.895% | 6.695% | 5.1742× | model |

## What changed from the preceding report

The retired A4 headline counted 31 model wins, 18 standard wins and 1 tie across 50 deliveries. Those deliveries repeat the same problems. 26 used evaluation outcomes. Restricting the old count to pairs with neither side replaced leaves 13 model wins, 10 standard wins and 1 tie in 24 under the old timing rule. The standard exceeded the worst-case target in 34 pairs, including 18 of its wins. The model exceeded it in 8 pairs.

The original repeated totals had median spread 1.363% and 90th percentile 10.72%. Using the registered retrospective band of 32.16%, the old Burgers cube comparison ties at every side. The table gives the old standard/model ratios. Fresh results use their own paired spreads.

| n | Bank ms | Median / worst | CC ms | Median / worst | Ratio | Revised A4 |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 23.292 | 0.8114% / 1.03% | 21.919 | 0.8351% / 1.042% | 0.94106× | tie |
| 256 | 24.014 | 0.8114% / 1.034% | 22.89 | 0.8351% / 1.041% | 0.95322× | tie |
| 512 | 28.799 | 0.8114% / 1.032% | 28.826 | 0.8351% / 1.042% | 1.0009× | tie |
| 1024 | 73.279 | 0.8114% / 1.033% | 74.149 | 0.8351% / 1.041% | 1.0119× | tie |

A4 multiplied dense matrices whose size depended on the source. In shear the difference in interpolation cost exceeded the entire lead. The bank-only flow used a larger source than its comparator. The new common-grid conversion prevents either side from hiding that work in the final return.

| A4 family | n | Model source | Standard source | Model output ms | Standard output ms | Model total | Median / worst | Standard total | Median / worst |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Navier–Stokes 2D · double shear · Bank | 32768 | 256 | 384 | 232 | 285.93 | 236.16 | 0.7378% / 0.7561% | 287.16 | 0.9448% / 1.14% |
| Navier–Stokes 3D · family B · Span | 512 | 128 | 56 | 39.642 | 31.991 | 47.682 | 0.9407% / 1.037% | 42.555 | 0.9908% / 1.255% |

**Withdrawal.** The first study's aligned-only coarse-source Vlasov errors are withdrawn as measures of the delivered field. Sampling only original nodes can entirely miss interpolation error. A4 added shifted nodes but used an interpolated side-64 reference. At $n=256$ the Landau bank decoded at side 64 scored 0.5386%, versus 1.284% when evaluated directly. A4 cannot reliably discriminate at 1% above side 64. Its earlier fine-grid Landau verdicts are superseded.

## Accuracy on the finer kinetic references

The kinetic reference uses 128 points per axis, checked against 96 at the same step count. The discrepancy is the largest over evaluation cases, lattices and times, relative to the finer perturbation norm. The largest observed difference is 0.0001116%. An exclamation mark flags disagreement above 0.25%. The gate uses the finer reference. Neither reference checks time-step bias independently.

| Family | Output n | Reference n | Check n | Max disagreement | Model median / worst | Standard median / worst | Sensitivity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vlasov–Poisson 4D · Landau | 32 | 128 | 96 | 1.57e-06% | 0.4928% / 0.5734% | 0.8371% / 0.9129% | below warning |
| Vlasov–Poisson 4D · Landau | 64 | 128 | 96 | 9.782e-05% | 1.078% / 1.087% | 0.8638% / 0.9129% | below warning |
| Vlasov–Poisson 4D · Landau | 96 | 128 | 96 | 6.503e-05% | 0.968% / 0.9823% | 0.8589% / 0.9129% | below warning |
| Vlasov–Poisson 4D · Landau | 128† | 128 | 96 | 5.641e-05% | 0.8818% / 0.9304% | 0.8418% / 0.918% | below warning |
| Vlasov–Poisson 4D · Landau | 160† | 128 | 96 | 9.78e-05% | 1.038% / 1.057% | 0.8659% / 0.9151% | below warning |
| Vlasov–Poisson 4D · Landau | 192† | 128 | 96 | 0.0001107% | 0.7609% / 0.828% | 0.8429% / 0.9191% | below warning |
| Vlasov–Poisson 4D · Landau | 224† | 128 | 96 | 1.896e-05% | 0.9276% / 0.9686% | 0.8425% / 0.9174% | below warning |
| Vlasov–Poisson 4D · Landau | 256† | 128 | 96 | 8.059e-05% | 1.02% / 1.043% | 0.8623% / 0.9157% | below warning |
| Vlasov–Poisson 4D · Landau | 288† | 128 | 96 | 0.0001116% | 1.063% / 1.074% | 0.865% / 0.9142% | below warning |
| Vlasov–Poisson 4D · two-stream | 32 | 128 | 96 | 5.185e-07% | 0.7714% / 0.8969% | 0.6741% / 0.7303% | below warning |
| Vlasov–Poisson 4D · two-stream | 64 | 128 | 96 | 1.365e-05% | 0.7737% / 0.9499% | 0.9498% / 1.179% | below warning |
| Vlasov–Poisson 4D · two-stream | 96 | 128 | 96 | 9.645e-06% | 0.7903% / 0.9202% | 0.8904% / 1.088% | below warning |
| Vlasov–Poisson 4D · two-stream | 128† | 128 | 96 | 7.559e-06% | 0.7714% / 0.8969% | 0.822% / 0.9776% | below warning |
| Vlasov–Poisson 4D · two-stream | 160† | 128 | 96 | 1.402e-05% | 0.7714% / 0.9042% | 0.9263% / 1.142% | below warning |
| Vlasov–Poisson 4D · two-stream | 192† | 128 | 96 | 1.543e-05% | 0.7714% / 0.8969% | 0.7506% / 0.8612% | below warning |
| Vlasov–Poisson 4D · two-stream | 224† | 128 | 96 | 2.031e-06% | 0.7714% / 0.8969% | 0.8519% / 1.025% | below warning |
| Vlasov–Poisson 4D · two-stream | 256† | 128 | 96 | 1.159e-05% | 0.7714% / 0.8969% | 0.9138% / 1.123% | below warning |
| Vlasov–Poisson 4D · two-stream | 288† | 128 | 96 | 1.593e-05% | 0.7714% / 0.9353% | 0.9423% / 1.167% | below warning |

## Burgers direct float32 diagnostic

The earlier float32 direct runs were at highest matmul precision. This probe changes the precision setting only inside the float32 coordinate decoder. The casts and float64 output are timed. Each pair uses identical settings on the same device. Default requests the backend default and makes no assumption about the exact hardware instruction. Results with a failed replay are shown as rejected diagnostics and cannot support a latency claim.

| Family | Job | n | Width | Steps | Float32 matmul | Total ms | Spread | Median / worst | Replay gap | Gate | Highest / default |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A7 · Burgers 2D | 8494256 | 1024 | 128 | 10 | highest | 76.435 | 1.163% | 1.22% / 2.93% | 1.753e-06 | above | — |
| A7 · Burgers 2D | 8494256 | 1024 | 128 | 10 | default | 25.752 | 2.103% | 1.23% / 2.934% | 0.001897 | audit failed | — |
| A7 · Burgers 3D | 8494258 | 128 | 128 | 15 | highest | 830.97 | 0.093% | 1.339% / 3.085% | 1.109e-06 | above | — |
| A7 · Burgers 3D | 8494258 | 128 | 128 | 15 | default | 161.77 | 0.9661% | 1.339% / 3.083% | 0.0006691 | audit failed | — |
| A8 · Burgers 2D | 8494295 | 1024 | 128 | 10 | highest | 75.201 | 1.011% | 1.22% / 2.93% | 1.753e-06 | above | — |
| A8 · Burgers 2D | 8494295 | 1024 | 128 | 10 | default | 25.025 | 1.99% | 1.23% / 2.934% | 0.001897 | audit failed | — |

## How the blind comparison works

Generate 4 development and 8 evaluation cases from each new seed, with no rejection. Regenerate the training draws and check seed and parameter overlap. Both sides receive their initial condition on their own working grid. Kinetic methods receive parameters. Keep the learned banks frozen. Evaluate every registered combination. For each accuracy rule separately, pick the fastest passing median time to the common grid on development. Rank the standards across both grids and methods. Lock choices before any evaluation query. The evaluation cases are shared across methods.

The [amendment](DESIGN.md) and [exact menus](delivery7.json) define the search. These finite menus focus on standard methods that were competitive in the previous study. The upwind, iterative finite-difference and centered Strang measurements remain historical. A pass is specific to this menu and cohort.

The earlier grid-first rule could skip a faster passing schedule. Here are the two disputed Burgers square schedules and the new development choices, all timed in the primary square job.

| CC grid / steps | Time through K (ms) | Development median / worst | Median gate | Strict gate | Selected for |
| --- | --- | --- | --- | --- | --- |
| CC 32/25 | 22.513 | 0.9309% / 1.951% | met | miss | Median |
| CC 64/20 | 22.701 | 0.6628% / 0.9316% | met | met | Median and worst |
| CC 56/25 | 26.522 | 0.553% / 0.6812% | met | met | — |
| CC 48/35 | 32.398 | 0.4448% / 0.8035% | met | met | — |

For each case take the peak over all positive output times $j$ and both sampled lattices $\ell$,
$$e=\max_{j,\ell}\frac{\|y_{j,\ell}-r_{j,\ell}\|_2}{D_{j,\ell}}.$$
For fluids $D_{j,\ell}=\|r_{0,\ell}\|_2$. For Vlasov–Poisson $D_{j,\ell}=\|r_{j,\ell}-F_\ell\|_2$ uses analytic equilibrium $F$. The displaced lattice has half the aligned side. Its first index is coprime to the output size, near one third of the stride. A fully scored grid needs only one lattice.

Use cubic interpolation with one-sided wall stencils on Burgers and periodic Fourier interpolation with split Nyquist mode elsewhere. If the requested grid is smaller than K, the final step reduces its size. Identity operations cost zero. Short planar schedules pay for linear interpolation to the requested times.

```mermaid
flowchart LR
    A[Bank encode and solve] --> B[Evaluate bank on source]
    B --> C[Convert to common grid]
    S[Standard solve on source] --> D[Convert to common grid]
    C --> E[Timed common output operator]
    D --> E
    E --> F[Score aligned and shifted values]
    classDef model fill:#d9efec,stroke:#006f73
    classDef standard fill:#fbead9,stroke:#b35020
    classDef shared fill:#deeaf5,stroke:#255da0
    class A,B,C model
    class S,D standard
    class E,F shared
```

Warm up and burn for 0.2 seconds before timing. Run in float64 with highest matmul precision except for the stated decoder probe. Use 3 synchronized repetitions per case and 5 for single evaluation queries on the selection grid. Take the median over repetitions then over cases. Full calls synchronize the native result, conversion and dense output. Separate calls at the anchor synchronize model encoding, coefficient evolution and bank evaluation. Omit stage bars if the component sum differs from the independent total by more than 20%. Compilation, fixed geometry, validation and host copies are outside the clock. Iterations are per actual advance.

For $N=n^d$ fit $\log t=a+\alpha\log N$ over at least three numerically accepted sizes, including accuracy misses. Case intervals use 2000 paired resamples of the 8 cases and the central 95% of the slopes. Kinetic fits split at the switch to slab output. The native clock includes bank evaluation or the standard solve. Core adds conversion. Only the anchor separates model stages.

## Blind stage breakdown with both median and worst at target

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 256 | 0.14737 | 13.691 | 0.21389 | 13.979 | 5.933% | 0.12531 | 0.5135% | model 1.8 | 21.157 | 4.601% | 0.15965 | newton 2.23, bicgstab 8.11 |
| Burgers 3D | 128 | 0.45969 | 236.86 | 1.8509 | 238.69 | 0.7205% | 0.1566 | 0.2039% | model 1.39 | 34.223 | 1.873% | 0.1716 | newton 2, bicgstab 6.77 |
| Vortex pair | 256 | 0.91946 | 3.3442 | 0.14572 | 4.3407 | 4.164% | 0.18104 | 1.448% | model 3.8 | 1.6172 | 21.81% | 0.19894 | direct |
| Double shear | 1024 | 0.097978 | 3.6269 | 0.18323 | 3.8494 | 8.46% | 0.31577 | 1.218% | model 3.5 | 1.5875 | 14.44% | 0 | direct |
| NS 3D span | 128 | 1.1457 | 5.3986 | 2.3378 | 8.4976 | 2.354% | 0 | 3.908% | model 3 | 54.083 | 0.6498% | 0 | direct |
| NS 3D head | 128 | 3.3465 | 3.7056 | 12.022 | 18.697 | 1.38% | 0 | 1.86% | model 3 | 54.083 | 0.6498% | 0 | direct |
| Landau | 128 | 0.065556 | 19.558 | 1.9294 | 21.48 | 2.13% | 0 | 0.2221% | model 2 | 37.779 | 0.7285% | 1.5643 | direct |
| Two-stream | 128 | 0.065133 | 13.286 | 0.51949 | 13.907 | 4.041% | 1.2033 | 0.1681% | model 2.98 | 21.263 | 1.128% | 1.221 | direct |

## Optimistic results after evaluation-informed replacement

After an evaluation miss at the anchor, try up to the next 3 fastest development passes, followed by the lowest-error pass. Stop at the first evaluation success. Reuse that choice for the ladder. A double dagger (‡) marks a change. Without a successful replacement the original choice remains visible. If development had no pass, display the minimum-error diagnostic and deny it eligibility. These optimistic results reuse evaluation outcomes. Unchanged plots are shown only once.

In the fresh Burgers cube test, the two blind median choices miss with errors of 1.351% and 1.082%. Requiring a worst-case pass changes the choices. CC takes 34.389 ms before output and the model takes 238.84 ms. The optimistic median replacements tie at every delivered size ($n=128, 256, 512, 1024$).

### Median · optimistic

**Both methods qualified in 8 of 8 comparisons** at the selection grid. The model was faster before output for the bank-only flow, the learned-head flow, Landau and two-stream. The standard solver was faster for Burgers 2D, the vortex pair and double shear. The timings tied for Burgers 3D.

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 96 | Bank R384 64/50 ‡ | 59.61 | 1.482% | 0.05955% / 0.3848% | CC 64/20 ‡ | 21.317 | 4.553% | 0.946% / 1.222% | 13.66% | 0.3576× | standard |
| Burgers 3D ‡ | 48 | Bank R192 12/15 ‡ | 23.071 | 2.575% | 0.9136% / 2.604% | CC 28/20 ‡ | 24.355 | 6.129% | 0.8732% / 1.149% | 18.39% | 1.0557× | tie |
| Vortex pair | 64 | Bank R12 24/5 | 4.3235 | 8.931% | 0.7683% / 1.142% | Spectral 20/10 | 1.7188 | 16.81% | 0.7774% / 2.385% | 50.44% | 0.39756× | standard |
| Double shear ‡ | 512 | Bank R32 512/20 ‡ | 8.6139 | 3.217% | 0.107% / 0.1333% | Strip 512/9 | 1.5875 | 14.44% | 0.9493% / 1.372% | 43.31% | 0.1843× | standard |
| NS 3D span ‡ | 80 | Span R112 80/20 ‡ | 12.299 | 1.293% | 0.4932% / 0.8715% | Spectral 80/120 ‡ | 54.083 | 0.6498% | 0.5999% / 1.348% | 5% | 4.3974× | model |
| NS 3D head ‡ | 80 | Head R96 80/10 | 18.697 | 1.38% | 0.4413% / 0.6307% | Spectral 80/120 ‡ | 54.083 | 0.6498% | 0.5999% / 1.348% | 5% | 2.8926× | model |
| Landau | 80 | Bank R16 80/256 | 21.48 | 2.13% | 0.8818% / 0.9304% | Spectral Strang 44/56 | 39.342 | 0.7246% | 0.8418% / 0.918% | 6.389% | 1.8315× | model |
| Two-stream | 80 | Bank R16 32/128 | 15.111 | 3.842% | 0.7714% / 0.8969% | Spectral Strang 32/88 | 20.767 | 1.276% | 0.822% / 0.9776% | 11.53% | 1.3742× | model |

![Median replacements](figures/overview-fallback.png)

| Comparison | Model faster | Standard faster | Tie | Model only | Standard only | Neither passes |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | — | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | — | — | — | — |
| Burgers 3D ‡ | — | — | 128, 256, 512, 1024 | — | — | — |
| Vortex pair | — | 256, 512, 1024, 2048, 4096, 8192, 16384 | 32768 | — | — | — |
| Double shear ‡ | — | 256, 512, 1024, 2048, 4096, 8192, 16384 | 32768 | — | — | — |
| NS 3D span ‡ | 128, 256, 512 | — | — | — | — | — |
| NS 3D head ‡ | 128, 256, 512 | — | — | — | — | — |
| Landau | 32, 96, 128, 192, 224 | — | — | — | 64, 160, 256, 288 | — |
| Two-stream | 32, 64, 96, 128, 160, 192, 224, 256 | — | 288 | — | — | — |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 256 | 0.16499 | 59.031 | 0.42746 | 59.482 | 1.469% | 0.12804 | 0.2376% | model 1.04 | 21.157 | 4.601% | 0.15965 | newton 2.23, bicgstab 8.11 |
| Burgers 3D ‡ | 128 | 0.2555 | 21.993 | 0.93451 | 22.935 | 2.578% | 0.14316 | 1.131% | model 2.43 | 24.181 | 6.12% | 0.17075 | newton 2.05, bicgstab 7.66 |
| Vortex pair | 256 | 0.94515 | 3.1049 | 0.14535 | 4.1376 | 9.349% | 0.18646 | 1.245% | model 3.6 | 1.5173 | 18.72% | 0.19494 | direct |
| Double shear ‡ | 1024 | 0.13824 | 8.3403 | 0.19259 | 8.6139 | 3.217% | 0 | 0.6078% | model 2 | 1.5875 | 14.44% | 0 | direct |
| NS 3D span ‡ | 128 | 1.1889 | 9.0046 | 2.4699 | 12.299 | 1.293% | 0 | 2.662% | model 3 | 54.083 | 0.6498% | 0 | direct |
| NS 3D head ‡ | 128 | 3.3465 | 3.7056 | 12.022 | 18.697 | 1.38% | 0 | 1.86% | model 3 | 54.083 | 0.6498% | 0 | direct |
| Landau | 128 | 0.065556 | 19.558 | 1.9294 | 21.48 | 2.13% | 0 | 0.2221% | model 2 | 37.779 | 0.7285% | 1.5643 | direct |
| Two-stream | 128 | 0.065133 | 13.286 | 0.51949 | 13.907 | 4.041% | 1.2033 | 0.1681% | model 2.98 | 19.555 | 1.356% | 1.2154 | direct |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 59.61 | 27.898 | 2.1368× ↑ | 0.05955% / 0.3848% | 21.317 | 2.4596 | 8.6667× ↑ | 0.946% / 1.222% | 35.48% | 0.088167× | standard |
| Burgers 3D ‡ | 23.071 | 8.828 | 2.6133× ↑ | 0.9136% / 2.604% | 24.355 | 5.3928 | 4.5161× ↑ | 0.8732% / 1.149% | 16.54% | 0.61088× | standard |
| Vortex pair | 4.3235 | 0.50592 | 8.5457× ↑ | 0.7683% / 1.142% | 1.7188 | 0.16455 | 10.445× ↑ | 0.7774% / 2.385% | 63.85% | 0.32525× | standard |
| Double shear ‡ | 8.6139 | 0.82629 | 10.425× ↑ | 0.107% / 0.1333% | 1.5875 | 0.26014 | 6.1026× ↑ | 0.9493% / 1.372% | 28.71% | 0.31482× | standard |
| NS 3D span ‡ | 12.299 | 2.8085 | 4.3792× ↑ | 0.4932% / 0.8715% | 54.083 | 55.13 | 0.98101× | 0.5999% / 1.348% | 5% | 19.63× | model |
| NS 3D head ‡ | 18.697 | 6.7725 | 2.7607× ↑ | 0.4413% / 0.6307% | 54.083 | 55.13 | 0.98101× | 0.5999% / 1.348% | 5% | 8.1403× | model |
| Landau | 21.48 | 2.6538 | 8.0941× ↑ | 0.8818% / 0.9304% | 39.342 | 40.684 | 0.96701× | 0.8418% / 0.918% | 5.681% | 15.33× | model |
| Two-stream | 15.111 | 2.7313 | 5.5326× ↑ | 0.7714% / 0.8969% | 20.767 | 13.13 | 1.5817× | 0.822% / 0.9776% | 6.695% | 4.8071× | model |

### Median and worst · optimistic

**Both methods qualified in 6 of 8 comparisons** at the selection grid. The model was faster before output for Landau and two-stream. The standard solver was faster for Burgers 2D, Burgers 3D, the vortex pair and double shear. The other comparisons have no speed verdict at the target.

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 96 | Bank R384 64/50 ‡ | 59.61 | 1.482% | 0.05955% / 0.3848% | CC 96/50 ‡ | 36.913 | 2.983% | 0.2059% / 0.3394% | 8.95% | 0.61923× | standard |
| Burgers 3D | 48 | Bank R512 16/50 | 238.84 | 0.7234% | 0.2156% / 0.7639% | CC 36/30 | 34.389 | 1.866% | 0.4685% / 0.5788% | 5.599% | 0.14398× | standard |
| Vortex pair | 64 | Bank R16 32/5 | 4.525 | 3.953% | 0.5093% / 0.6132% | Spectral 24/15 | 1.8131 | 19.79% | 0.3057% / 0.6646% | 59.38% | 0.40069× | standard |
| Double shear ‡ | 512 | Bank R12 336/5 | 4.1657 | 7.901% | 0.4828% / 0.7325% | Strip 512/20 ‡ | 2.0106 | 8.862% | 0.2834% / 0.4036% | 26.59% | 0.48267× | standard |
| NS 3D span ‡ | 80 | Span R112 80/20 ‡ | 12.299 | 1.293% | 0.4932% / 0.8715% | Spectral 80/120 | 54.083 | 0.6498% | 0.5999% / 1.348% | 5% | — | model only |
| NS 3D head | 80 | Head R96 80/10 | 18.697 | 1.38% | 0.4413% / 0.6307% | Spectral 80/120 | 54.083 | 0.6498% | 0.5999% / 1.348% | 5% | — | model only |
| Landau | 80 | Bank R16 80/256 | 21.48 | 2.13% | 0.8818% / 0.9304% | Spectral Strang 44/56 | 39.342 | 0.7246% | 0.8418% / 0.918% | 6.389% | 1.8315× | model |
| Two-stream | 80 | Bank R16 32/128 | 15.111 | 3.842% | 0.7714% / 0.8969% | Spectral Strang 32/96 | 22.479 | 1.067% | 0.736% / 0.895% | 11.53% | 1.4875× | model |

![Median and worst replacements](figures/strict-overview-fallback.png)

| Comparison | Model faster | Standard faster | Tie | Model only | Standard only | Neither passes |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | — | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | — | — | — | — |
| Burgers 3D | — | 128, 256, 512, 1024 | — | — | — | — |
| Vortex pair | — | 256, 512, 1024, 2048, 4096, 8192, 16384 | 32768 | — | — | — |
| Double shear ‡ | — | 256, 512, 1024, 2048, 4096, 8192 | 16384, 32768 | — | — | — |
| NS 3D span ‡ | — | — | — | 128, 256, 512 | — | — |
| NS 3D head | — | — | — | 128, 256, 512 | — | — |
| Landau | 32, 96, 128, 192, 224 | — | — | — | 64, 160, 256, 288 | — |
| Two-stream | 32, 128, 192, 224 | — | — | 64, 96, 160, 256, 288 | — | — |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 256 | 0.16499 | 59.031 | 0.42746 | 59.482 | 1.469% | 0.12804 | 0.2376% | model 1.04 | 36.913 | 2.983% | 0 | newton 2, bicgstab 5.63 |
| Burgers 3D | 128 | 0.45969 | 236.86 | 1.8509 | 238.69 | 0.7205% | 0.1566 | 0.2039% | model 1.39 | 34.223 | 1.873% | 0.1716 | newton 2, bicgstab 6.77 |
| Vortex pair | 256 | 0.91946 | 3.3442 | 0.14572 | 4.3407 | 4.164% | 0.18104 | 1.448% | model 3.8 | 1.6172 | 21.81% | 0.19894 | direct |
| Double shear ‡ | 1024 | 0.097978 | 3.6269 | 0.18323 | 3.8494 | 8.46% | 0.31577 | 1.218% | model 3.5 | 2.0106 | 8.862% | 0 | direct |
| NS 3D span ‡ | 128 | 1.1889 | 9.0046 | 2.4699 | 12.299 | 1.293% | 0 | 2.662% | model 3 | 54.083 | 0.6498% | 0 | direct |
| NS 3D head | 128 | 3.3465 | 3.7056 | 12.022 | 18.697 | 1.38% | 0 | 1.86% | model 3 | 54.083 | 0.6498% | 0 | direct |
| Landau | 128 | 0.065556 | 19.558 | 1.9294 | 21.48 | 2.13% | 0 | 0.2221% | model 2 | 37.779 | 0.7285% | 1.5643 | direct |
| Two-stream | 128 | 0.065133 | 13.286 | 0.51949 | 13.907 | 4.041% | 1.2033 | 0.1681% | model 2.98 | 21.263 | 1.128% | 1.221 | direct |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 59.61 | 27.898 | 2.1368× ↑ | 0.05955% / 0.3848% | 36.913 | 4.0099 | 9.2055× ↑ | 0.2059% / 0.3394% | 29.16% | 0.14374× | standard |
| Burgers 3D | 238.84 | 238.15 | 1.0029× | 0.2156% / 0.7639% | 34.389 | 9.2965 | 3.6991× ↑ | 0.4685% / 0.5788% | 9.345% | 0.039036× | standard |
| Vortex pair | 4.525 | 0.5202 | 8.6986× ↑ | 0.5093% / 0.6132% | 1.8131 | 0.17903 | 10.128× ↑ | 0.3057% / 0.6646% | 54.58% | 0.34416× | standard |
| Double shear ‡ | 4.1657 | 0.63529 | 6.5572× ↑ | 0.4828% / 0.7325% | 2.0106 | 0.31749 | 6.333× ↑ | 0.2834% / 0.4036% | 33.3% | 0.49975× | standard |
| NS 3D span ‡ | 12.299 | 2.8085 | 4.3792× ↑ | 0.4932% / 0.8715% | 54.083 | 55.13 | 0.98101× | 0.5999% / 1.348% | 5% | — | model only |
| NS 3D head | 18.697 | 6.7725 | 2.7607× ↑ | 0.4413% / 0.6307% | 54.083 | 55.13 | 0.98101× | 0.5999% / 1.348% | 5% | — | model only |
| Landau | 21.48 | 2.6538 | 8.0941× ↑ | 0.8818% / 0.9304% | 39.342 | 40.684 | 0.96701× | 0.8418% / 0.918% | 5.681% | 15.33× | model |
| Two-stream | 15.111 | 2.7313 | 5.5326× ↑ | 0.7714% / 0.8969% | 22.479 | 14.132 | 1.5906× | 0.736% / 0.895% | 6.695% | 5.1742× | model |

## Separate Burgers square menu check

The first development screen reached its cheapest bank width and smallest CC grid. A separate allocation repeated the search on the same cases with narrower banks, smaller grids and shorter schedules. This sensitivity is outside the primary comparison. Its times are paired only within its own job.

Job [8494295](runs/b2q_2/archive/output/result.json) uses K = 96.

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | Median | 47 | cell0024 | Bank R128 24/10 | 256 | fib4181 | 9.4017 | 0.8101% / 1.367% | 8.5856 | 1.174% / 2.742% | blind | miss |
| Model | Median | 47 | cell0028 | Bank R128 48/10 | 256 | fib4181 | 9.7979 | 0.833% / 1.414% | 8.7248 | 1.21% / 2.747% | attempt | miss |
| Model | Median | 47 | cell0025 | Bank R128 28/10 | 256 | fib4181 | 9.8408 | 0.8041% / 1.383% | 8.5904 | 1.187% / 2.758% | attempt | miss |
| Model | Median | 47 | cell0023 | Bank R128 20/10 | 256 | fib4181 | 9.9253 | 0.8306% / 1.331% | 8.5843 | 1.163% / 2.679% | attempt | miss |
| Model | Median | 47 | cell0079 | Bank R384 64/50 | 256 | gauss96 | 61.692 | 0.04585% / 0.09029% | 59.37 | 0.05955% / 0.3848% | replacement ‡ | pass |
| Model | Median and worst | 40 | cell0033 | Bank R192 20/15 | 256 | gauss96 | 14.708 | 0.4675% / 0.555% | 13.922 | 0.5889% / 1.666% | blind | miss |
| Model | Median and worst | 40 | cell0039 | Bank R192 64/15 | 256 | gauss96 | 15.16 | 0.3895% / 0.5815% | 14.159 | 0.5167% / 1.352% | attempt | miss |
| Model | Median and worst | 40 | cell0032 | Bank R192 16/15 | 256 | gauss96 | 15.183 | 0.5684% / 0.9219% | 13.916 | 0.8936% / 2.843% | attempt | miss |
| Model | Median and worst | 40 | cell0034 | Bank R192 24/15 | 256 | gauss96 | 15.212 | 0.4331% / 0.5492% | 13.56 | 0.5092% / 1.422% | attempt | miss |
| Model | Median and worst | 40 | cell0079 | Bank R384 64/50 | 256 | gauss96 | 61.692 | 0.04585% / 0.09029% | 59.37 | 0.05955% / 0.3848% | replacement ‡ | pass |
| Standard | Median | 81 | cell0144 | CC 32/25 | 32 | — | 22.152 | 0.9309% / 1.951% | 20.374 | 1.236% / 2.698% | blind | miss |
| Standard | Median | 81 | cell0223 | CC 72/20 | 72 | — | 22.374 | 0.6455% / 0.9057% | 21.3 | 0.9087% / 1.175% | replacement ‡ | pass |
| Standard | Median and worst | 55 | cell0223 | CC 72/20 | 72 | — | 22.374 | 0.6455% / 0.9057% | 21.3 | 0.9087% / 1.175% | blind | miss |
| Standard | Median and worst | 55 | cell0213 | CC 64/20 | 64 | — | 23.173 | 0.6628% / 0.9316% | 20.638 | 0.946% / 1.222% | attempt | miss |
| Standard | Median and worst | 55 | cell0203 | CC 60/20 | 60 | — | 23.644 | 0.6741% / 0.9486% | 21.564 | 0.9685% / 1.256% | attempt | miss |
| Standard | Median and worst | 55 | cell0193 | CC 56/20 | 56 | — | 23.667 | 0.688% / 0.9695% | 21.238 | 0.9963% / 1.3% | attempt | miss |
| Standard | Median and worst | 55 | cell0248 | CC 96/50 | 96 | — | 40.929 | 0.163% / 0.1905% | 37.195 | 0.2059% / 0.3394% | replacement ‡ | pass |

### Median · wider search · blind

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 96 | Bank R128 24/10 | 8.5856 | 2.6% | 1.174% / 2.742% | CC 32/25 | 20.374 | 1.923% | 1.236% / 2.698% | 7.799% | — | neither |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 256 | 0.11375 | 8.2445 | 0.18315 | 8.4674 | 2.61% | 0.11744 | 0.821% | model 2.55 | 20.246 | 1.943% | 0.13031 | newton 2.07, bicgstab 6.94 |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 8.5856 | 2.4418 | 3.5161× ↑ | 1.174% / 2.742% | 20.374 | 1.9071 | 10.683× ↑ | 1.236% / 2.698% | 46.54% | — | neither |

#### Burgers 2D

![A8 · Burgers 2D · Median](figures/a8-b2-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 8.5856 | 0.10469 | 1.204% | 8.6938 | 1.174% / 2.742% | 20.374 | 0.10818 | 0.5281% | 20.483 | 1.236% / 2.698% | 7.533% | — | — | neither |
| 512 | 8.7101 | 0.13035 | 1.474% | 8.8448 | 1.175% / 2.743% | 20.464 | 0.13606 | 0.6603% | 20.607 | 1.236% / 2.698% | 6.801% | — | — | neither |
| 1024 | 8.3178 | 0.15494 | 1.828% | 8.4782 | 1.175% / 2.743% | 20.412 | 0.16099 | 0.7825% | 20.573 | 1.236% / 2.698% | 14.73% | — | — | neither |
| 2048† | 8.5178 | 0.31263 | 3.54% | 8.8306 | 1.175% / 2.743% | 20.303 | 0.31659 | 1.536% | 20.618 | 1.236% / 2.698% | 7.243% | — | — | neither |
| 4096† | 8.5619 | 0.85798 | 9.11% | 9.4183 | 1.175% / 2.743% | 20.408 | 0.85989 | 4.043% | 21.269 | 1.236% / 2.698% | 26.92% | — | — | neither |
| 8192† | 8.5649 | 3.0282 | 26.14% | 11.586 | 1.175% / 2.743% | 20.958 | 3.0299 | 12.64% | 23.98 | 1.236% / 2.698% | 19.55% | — | — | neither |
| 16384† | 8.6593 | 11.58 | 57.23% | 20.235 | 1.175% / 2.743% | 20.752 | 11.585 | 35.83% | 32.335 | 1.236% / 2.698% | 5% | — | — | neither |
| 32768† | 8.5604 | 45.729 | 84.24% | 54.286 | 1.175% / 2.743% | 20.099 | 45.737 | 69.47% | 65.836 | 1.236% / 2.698% | 5% | — | — | neither |

### Median and worst · wider search · blind

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 96 | Bank R192 20/15 | 13.922 | 2.618% | 0.5889% / 1.666% | CC 72/20 | 21.3 | 1.914% | 0.9087% / 1.175% | 7.854% | — | neither |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 256 | 0.14331 | 13.551 | 0.16868 | 13.803 | 2.486% | 0.11878 | 0.364% | model 1.8 | 21.169 | 1.95% | 0.13054 | newton 2.23, bicgstab 8.18 |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 13.922 | 5.2491 | 2.6522× ↑ | 0.5889% / 1.666% | 21.3 | 2.5428 | 8.3763× ↑ | 0.9087% / 1.175% | 76.71% | — | neither |

#### Burgers 2D

![A8 · Burgers 2D · Median and worst](figures/a8-b2-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 13.922 | 0.10392 | 0.7404% | 14.036 | 0.5889% / 1.666% | 21.3 | 0.10867 | 0.5076% | 21.407 | 0.9087% / 1.175% | 7.977% | — | — | neither |
| 512 | 13.829 | 0.12741 | 0.913% | 13.955 | 0.5889% / 1.666% | 21.227 | 0.13479 | 0.6309% | 21.364 | 0.9087% / 1.175% | 9.732% | — | — | neither |
| 1024 | 13.965 | 0.15656 | 1.108% | 14.131 | 0.5889% / 1.667% | 20.816 | 0.16081 | 0.7666% | 20.976 | 0.9087% / 1.175% | 8.418% | — | — | neither |
| 2048† | 13.977 | 0.31907 | 2.234% | 14.282 | 0.5889% / 1.667% | 20.644 | 0.31725 | 1.513% | 20.965 | 0.9087% / 1.175% | 8.778% | — | — | neither |
| 4096† | 13.895 | 0.85739 | 5.81% | 14.757 | 0.5889% / 1.667% | 21.082 | 0.86424 | 3.938% | 21.947 | 0.9087% / 1.175% | 11.95% | — | — | neither |
| 8192† | 13.923 | 3.0296 | 17.88% | 16.942 | 0.5889% / 1.667% | 21.07 | 3.0311 | 12.58% | 24.095 | 0.9087% / 1.175% | 5% | — | — | neither |
| 16384† | 13.9 | 11.58 | 45.45% | 25.48 | 0.5889% / 1.667% | 21.724 | 11.585 | 34.78% | 33.313 | 0.9087% / 1.175% | 8.596% | — | — | neither |
| 32768† | 13.828 | 45.729 | 76.78% | 59.559 | 0.5889% / 1.667% | 21.317 | 45.736 | 68.21% | 67.054 | 0.9087% / 1.175% | 5% | — | — | neither |

### Median · wider search · optimistic

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 96 | Bank R384 64/50 ‡ | 59.37 | 0.628% | 0.05955% / 0.3848% | CC 72/20 ‡ | 21.3 | 1.914% | 0.9087% / 1.175% | 5.741% | 0.35876× | standard |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 256 | 0.15599 | 58.745 | 0.40764 | 59.252 | 0.6261% | 0.11897 | 0.09835% | model 1.04 | 21.169 | 1.95% | 0.13054 | newton 2.23, bicgstab 8.18 |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 59.37 | 27.552 | 2.1548× ↑ | 0.05955% / 0.3848% | 21.3 | 2.5428 | 8.3763× ↑ | 0.9087% / 1.175% | 76.71% | 0.092292× | standard |

#### Burgers 2D

![A8 · Burgers 2D · Median](figures/a8-b2-model-median-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 59.37 | 0.10412 | 0.1751% | 59.474 | 0.05955% / 0.3848% | 21.3 | 0.10867 | 0.5076% | 21.407 | 0.9087% / 1.175% | 5.689% | 0.35994× | -177.8% | standard |
| 512 | 59.256 | 0.1303 | 0.2194% | 59.385 | 0.05953% / 0.3848% | 21.227 | 0.13479 | 0.6309% | 21.364 | 0.9087% / 1.175% | 5% | 0.35975× | -178% | standard |
| 1024 | 59.265 | 0.15548 | 0.2617% | 59.419 | 0.05952% / 0.3848% | 20.816 | 0.16081 | 0.7666% | 20.976 | 0.9087% / 1.175% | 5% | 0.35302× | -183.3% | standard |
| 2048† | 59.334 | 0.31361 | 0.5258% | 59.644 | 0.05952% / 0.3848% | 20.644 | 0.31725 | 1.513% | 20.965 | 0.9087% / 1.175% | 5% | 0.3515× | -184.5% | standard |
| 4096† | 59.255 | 0.85734 | 1.426% | 60.114 | 0.05951% / 0.3848% | 21.082 | 0.86424 | 3.938% | 21.947 | 0.9087% / 1.175% | 5% | 0.36509× | -173.9% | standard |
| 8192† | 59.324 | 3.0279 | 4.856% | 62.348 | 0.05951% / 0.3848% | 21.07 | 3.0311 | 12.58% | 24.095 | 0.9087% / 1.175% | 5% | 0.38647× | -158.8% | standard |
| 16384† | 58.729 | 11.582 | 16.47% | 70.309 | 0.05951% / 0.3848% | 21.724 | 11.585 | 34.78% | 33.313 | 0.9087% / 1.175% | 5.803% | 0.47381× | -111.1% | standard |
| 32768† | 59.394 | 45.724 | 43.5% | 105.12 | 0.05951% / 0.3848% | 21.317 | 45.736 | 68.21% | 67.054 | 0.9087% / 1.175% | 5% | 0.63789× | -56.77% | standard |

### Median and worst · wider search · optimistic

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 96 | Bank R384 64/50 ‡ | 59.37 | 0.628% | 0.05955% / 0.3848% | CC 96/50 ‡ | 37.195 | 7.063% | 0.2059% / 0.3394% | 21.19% | 0.62649× | standard |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 256 | 0.15599 | 58.745 | 0.40764 | 59.252 | 0.6261% | 0.11897 | 0.09835% | model 1.04 | 37.195 | 7.063% | 0 | newton 2, bicgstab 5.63 |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D ‡ | 59.37 | 27.552 | 2.1548× ↑ | 0.05955% / 0.3848% | 37.195 | 3.9097 | 9.5135× ↑ | 0.2059% / 0.3394% | 22.22% | 0.1419× | standard |

#### Burgers 2D

![A8 · Burgers 2D · Median and worst](figures/a8-b2-model-strict-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 59.37 | 0.10412 | 0.1751% | 59.474 | 0.05955% / 0.3848% | 37.195 | 0.13214 | 0.354% | 37.329 | 0.2059% / 0.3394% | 21.17% | 0.62764× | -59.33% | standard |
| 512 | 59.256 | 0.1303 | 0.2194% | 59.385 | 0.05953% / 0.3848% | 37.037 | 0.15452 | 0.4155% | 37.19 | 0.2059% / 0.3394% | 5% | 0.62625× | -59.68% | standard |
| 1024 | 59.265 | 0.15548 | 0.2617% | 59.419 | 0.05952% / 0.3848% | 37.092 | 0.18284 | 0.4905% | 37.274 | 0.206% / 0.3394% | 5% | 0.6273× | -59.41% | standard |
| 2048† | 59.334 | 0.31361 | 0.5258% | 59.644 | 0.05952% / 0.3848% | 37.003 | 0.33756 | 0.904% | 37.341 | 0.206% / 0.3394% | 10.64% | 0.62606× | -59.73% | standard |
| 4096† | 59.255 | 0.85734 | 1.426% | 60.114 | 0.05951% / 0.3848% | 37.044 | 0.8807 | 2.322% | 37.925 | 0.206% / 0.3394% | 5% | 0.63088× | -58.51% | standard |
| 8192† | 59.324 | 3.0279 | 4.856% | 62.348 | 0.05951% / 0.3848% | 36.713 | 3.0486 | 7.667% | 39.764 | 0.206% / 0.3394% | 5% | 0.63778× | -56.79% | standard |
| 16384† | 58.729 | 11.582 | 16.47% | 70.309 | 0.05951% / 0.3848% | 36.884 | 11.605 | 23.93% | 48.486 | 0.206% / 0.3394% | 5.803% | 0.68961× | -45.01% | standard |
| 32768† | 59.394 | 45.724 | 43.5% | 105.12 | 0.05951% / 0.3848% | 36.897 | 45.757 | 55.36% | 82.649 | 0.206% / 0.3394% | 5% | 0.78625× | -27.19% | standard |

## Separate three-dimensional flow menu check

In A7 the smallest development maximum for the spectral solver was 1.288% at Spectral 80/120. With no strict pass, its minimum-error setting is shown only as a diagnostic. After seeing that boundary we added larger sources for both sides in A9 and increased K from 80 to 128. The larger menu had 19 strict spectral development passes and a lowest maximum of 0.1803% at Spectral 128/160. This is a post-data sensitivity on the same cases. Within it, blind means the wider search selects on development alone. Its timings stay in their own allocation and its results do not change the primary counts.

In the post-data flow check, Spectral 88/80 passes the stricter rule on evaluation with median / worst error 0.3902% / 0.8826%. The learned head passes at 0.4343% / 0.6167%. Its time through K is 16.953 ms against 49.837 ms for the spectral solver (2.9398×). The bank-only choice misses at 0.6548% / 1.148%. These results reuse the original evaluation cases.

Job [8494480](runs/hardq_2/archive/output/result.json) uses K = 128.

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Span | Median | 77 | cell0023 | Span R64 64/10 | 64 | 0.98 | 5.7997 | 0.7461% / 1.36% | 6.3788 | 1.214% / 2.136% | blind | miss |
| Span | Median | 77 | cell0021 | Span R64 56/10 | 64 | 0.98 | 6.0639 | 0.7483% / 1.495% | 6.6836 | 1.288% / 2.217% | attempt | miss |
| Span | Median | 77 | cell0019 | Span R64 48/10 | 64 | 0.98 | 6.1347 | 0.7948% / 1.823% | 6.6343 | 1.493% / 2.383% | attempt | miss |
| Span | Median | 77 | cell0018 | Span R64 44/10 | 64 | 0.98 | 6.3835 | 0.8714% / 2.208% | 6.6068 | 1.715% / 2.522% | attempt | miss |
| Span | Median | 77 | cell0116 | Span R112 88/20 | 64 | 0.98 | 12.904 | 0.3062% / 0.694% | 13.524 | 0.4932% / 0.8715% | replacement ‡ | pass |
| Span | Median and worst | 26 | cell0083 | Span R96 64/15 | 64 | 0.98 | 8.6872 | 0.3676% / 0.8543% | 8.7641 | 0.6548% / 1.148% | blind | miss |
| Span | Median and worst | 26 | cell0082 | Span R96 60/15 | 64 | 0.98 | 9.1711 | 0.3711% / 0.9183% | 9.2222 | 0.6736% / 1.257% | attempt | miss |
| Span | Median and worst | 26 | cell0084 | Span R96 72/15 | 64 | 0.98 | 9.3058 | 0.3676% / 0.8543% | 9.3656 | 0.6548% / 1.148% | attempt | miss |
| Span | Median and worst | 26 | cell0085 | Span R96 80/15 | 64 | 0.98 | 9.4809 | 0.3676% / 0.8543% | 9.5049 | 0.6548% / 1.148% | attempt | miss |
| Span | Median and worst | 26 | cell0117 | Span R112 96/20 | 64 | 0.98 | 13.236 | 0.3062% / 0.694% | 13.847 | 0.4932% / 0.8715% | replacement ‡ | pass |
| Head | Median | 52 | cell0149 | Head R96 128/10 | 128 | 584 | 16.916 | 0.3342% / 0.4524% | 16.953 | 0.4343% / 0.6167% | blind | pass |
| Head | Median and worst | 36 | cell0149 | Head R96 128/10 | 128 | 584 | 16.916 | 0.3342% / 0.4524% | 16.953 | 0.4343% / 0.6167% | blind | pass |
| Standard | Median | 54 | cell0228 | Spectral 60/40 | 60 | — | 11.062 | 0.9498% / 3.87% | 11.101 | 2.165% / 6.165% | blind | miss |
| Standard | Median | 54 | cell0238 | Spectral 64/40 | 64 | — | 11.732 | 0.782% / 3.316% | 11.7 | 5.702% / 2.197e+67% | attempt | miss |
| Standard | Median | 54 | cell0229 | Spectral 60/45 | 60 | — | 12.101 | 0.8699% / 3.818% | 12.153 | 1.999% / 3.766% | attempt | miss |
| Standard | Median | 54 | cell0239 | Spectral 64/45 | 64 | — | 12.868 | 0.6749% / 2.898% | 12.805 | 1.614% / 7.3% | attempt | miss |
| Standard | Median | 54 | cell0344 | Spectral 128/160 | 128 | — | 258.57 | 0.03104% / 0.1803% | 258.74 | 0.0607% / 0.1529% | replacement ‡ | pass |
| Standard | Median and worst | 19 | cell0282 | Spectral 88/80 | 88 | — | 49.715 | 0.1573% / 0.8586% | 49.837 | 0.3902% / 0.8826% | blind | pass |

### Median · wider search · blind

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span | 128 | Span R64 64/10 | 6.3788 | 2.61% | 1.214% / 2.136% | Spectral 60/40 | 11.101 | 2.889% | 2.165% / 6.165% | 8.667% | — | neither |
| NS 3D head | 128 | Head R96 128/10 | 16.953 | 1.628% | 0.4343% / 0.6167% | Spectral 60/40 | 11.101 | 2.889% | 2.165% / 6.165% | 8.667% | — | model only |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span | 128 | 1.1292 | 3.2782 | 1.4712 | 5.4967 | 3.004% | 0.87939 | 5.767% | model 3 | 10.216 | 3.134% | 0.8832 | direct |
| NS 3D head | 128 | 3.372 | 3.7455 | 10.221 | 16.953 | 1.628% | 0 | 2.277% | model 3 | 10.216 | 3.134% | 0.8832 | direct |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span | 6.3788 | 2.0098 | 3.1739× ↑ | 1.214% / 2.136% | 11.101 | 9.0293 | 1.2294× | 2.165% / 6.165% | 6.655% | — | neither |
| NS 3D head | 16.953 | 5.2288 | 3.2422× ↑ | 0.4343% / 0.6167% | 11.101 | 9.0293 | 1.2294× | 2.165% / 6.165% | 5% | — | model only |

#### NS 3D span

![A9 · NS 3D span · Median](figures/a9-hard-span-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 6.3788 | 0 | 0% | 6.3788 | 1.214% / 2.136% | 11.101 | 0 | 0% | 11.101 | 2.165% / 6.165% | 8.667% | — | — | neither |
| 256† | 6.3491 | 5.6261 | 46.97% | 11.978 | 1.198% / 2.131% | 11.018 | 5.621 | 33.79% | 16.636 | 2.175% / 6.165% | 6.577% | — | — | neither |
| 512† | 6.3619 | 39.74 | 86.21% | 46.096 | 1.204% / 2.143% | 11.073 | 39.766 | 78.2% | 50.85 | 2.172% / 6.165% | 5% | — | — | neither |

#### NS 3D head

![A9 · NS 3D head · Median](figures/a9-hard-head-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 16.953 | 0 | 0% | 16.953 | 0.4343% / 0.6167% | 11.101 | 0 | 0% | 11.101 | 2.165% / 6.165% | 8.667% | — | — | model only |
| 256† | 16.948 | 5.6318 | 24.93% | 22.588 | 0.4343% / 0.6273% | 11.018 | 5.621 | 33.79% | 16.636 | 2.175% / 6.165% | 5% | — | — | model only |
| 512† | 16.936 | 39.798 | 70.15% | 56.733 | 0.4343% / 0.6167% | 11.073 | 39.766 | 78.2% | 50.85 | 2.172% / 6.165% | 5% | — | — | model only |

### Median and worst · wider search · blind

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span | 128 | Span R96 64/15 | 8.7641 | 2.614% | 0.6548% / 1.148% | Spectral 88/80 | 49.837 | 0.6186% | 0.3902% / 0.8826% | 7.843% | — | standard only |
| NS 3D head | 128 | Head R96 128/10 | 16.953 | 1.628% | 0.4343% / 0.6167% | Spectral 88/80 | 49.837 | 0.6186% | 0.3902% / 0.8826% | 5% | 2.9398× | model |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span | 128 | 1.1527 | 5.4345 | 1.6809 | 7.8903 | 2.862% | 0.8823 | 4.227% | model 3 | 48.828 | 0.541% | 1.0135 | direct |
| NS 3D head | 128 | 3.372 | 3.7455 | 10.221 | 16.953 | 1.628% | 0 | 2.277% | model 3 | 48.828 | 0.541% | 1.0135 | direct |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span | 8.7641 | 2.5084 | 3.494× ↑ | 0.6548% / 1.148% | 49.837 | 52.557 | 0.94824× | 0.3902% / 0.8826% | 5.701% | — | standard only |
| NS 3D head | 16.953 | 5.2288 | 3.2422× ↑ | 0.4343% / 0.6167% | 49.837 | 52.557 | 0.94824× | 0.3902% / 0.8826% | 5% | 10.052× | model |

#### NS 3D span

![A9 · NS 3D span · Median and worst](figures/a9-hard-span-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 8.7641 | 0 | 0% | 8.7641 | 0.6548% / 1.148% | 49.837 | 0 | 0% | 49.837 | 0.3902% / 0.8826% | 7.843% | — | — | standard only |
| 256† | 8.813 | 5.6244 | 38.96% | 14.438 | 0.6252% / 1.161% | 49.771 | 5.6285 | 10.16% | 55.399 | 0.393% / 0.8649% | 5% | — | — | standard only |
| 512† | 8.7355 | 39.729 | 81.95% | 48.479 | 0.6398% / 1.153% | 49.768 | 39.765 | 44.41% | 89.532 | 0.3846% / 0.8649% | 5% | — | — | standard only |

#### NS 3D head

![A9 · NS 3D head · Median and worst](figures/a9-hard-head-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 16.953 | 0 | 0% | 16.953 | 0.4343% / 0.6167% | 49.837 | 0 | 0% | 49.837 | 0.3902% / 0.8826% | 5% | 2.9398× | +65.98% | model |
| 256† | 16.948 | 5.6318 | 24.93% | 22.588 | 0.4343% / 0.6273% | 49.771 | 5.6285 | 10.16% | 55.399 | 0.393% / 0.8649% | 5% | 2.4526× | +59.23% | model |
| 512† | 16.936 | 39.798 | 70.15% | 56.733 | 0.4343% / 0.6167% | 49.768 | 39.765 | 44.41% | 89.532 | 0.3846% / 0.8649% | 5% | 1.5781× | +36.63% | model |

### Median · wider search · optimistic

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span ‡ | 128 | Span R112 88/20 ‡ | 13.524 | 1.813% | 0.4932% / 0.8715% | Spectral 128/160 ‡ | 258.74 | 0.2472% | 0.0607% / 0.1529% | 5.438% | 19.131× | model |
| NS 3D head ‡ | 128 | Head R96 128/10 | 16.953 | 1.628% | 0.4343% / 0.6167% | Spectral 128/160 ‡ | 258.74 | 0.2472% | 0.0607% / 0.1529% | 5% | 15.262× | model |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span ‡ | 128 | 1.1789 | 9.0903 | 2.6249 | 12.512 | 1.4% | 1.0113 | 2.705% | model 3 | 258.74 | 0.2472% | 0 | direct |
| NS 3D head ‡ | 128 | 3.372 | 3.7455 | 10.221 | 16.953 | 1.628% | 0 | 2.277% | model 3 | 258.74 | 0.2472% | 0 | direct |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span ‡ | 13.524 | 4.1486 | 3.26× ↑ | 0.4932% / 0.8715% | 258.74 | 329.75 | 0.78465× | 0.0607% / 0.1529% | 5% | 79.484× | model |
| NS 3D head ‡ | 16.953 | 5.2288 | 3.2422× ↑ | 0.4343% / 0.6167% | 258.74 | 329.75 | 0.78465× | 0.0607% / 0.1529% | 5% | 63.065× | model |

#### NS 3D span

![A9 · NS 3D span · Median](figures/a9-hard-span-median-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 13.524 | 0 | 0% | 13.524 | 0.4932% / 0.8715% | 258.74 | 0 | 0% | 258.74 | 0.0607% / 0.1529% | 5.438% | 19.131× | +94.77% | model |
| 256† | 13.505 | 5.6262 | 29.41% | 19.133 | 0.4997% / 0.8924% | 258.57 | 5.6501 | 2.138% | 264.22 | 0.06265% / 0.1511% | 5% | 13.81× | +92.76% | model |
| 512† | 13.499 | 39.742 | 74.63% | 53.252 | 0.4949% / 0.8777% | 258.6 | 39.85 | 13.35% | 298.46 | 0.06135% / 0.1471% | 5% | 5.6046× | +82.16% | model |

#### NS 3D head

![A9 · NS 3D head · Median](figures/a9-hard-head-median-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 16.953 | 0 | 0% | 16.953 | 0.4343% / 0.6167% | 258.74 | 0 | 0% | 258.74 | 0.0607% / 0.1529% | 5% | 15.262× | +93.45% | model |
| 256† | 16.948 | 5.6318 | 24.93% | 22.588 | 0.4343% / 0.6273% | 258.57 | 5.6501 | 2.138% | 264.22 | 0.06265% / 0.1511% | 5% | 11.697× | +91.45% | model |
| 512† | 16.936 | 39.798 | 70.15% | 56.733 | 0.4343% / 0.6167% | 258.6 | 39.85 | 13.35% | 298.46 | 0.06135% / 0.1471% | 5% | 5.2608× | +80.99% | model |

### Median and worst · wider search · optimistic

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span ‡ | 128 | Span R112 96/20 ‡ | 13.847 | 1.798% | 0.4932% / 0.8715% | Spectral 88/80 | 49.837 | 0.6186% | 0.3902% / 0.8826% | 5.394% | 3.5991× | model |
| NS 3D head | 128 | Head R96 128/10 | 16.953 | 1.628% | 0.4343% / 0.6167% | Spectral 88/80 | 49.837 | 0.6186% | 0.3902% / 0.8826% | 5% | 2.9398× | model |

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span ‡ | 128 | 1.1545 | 9.0943 | 2.8867 | 12.785 | 1.928% | 1.0621 | 2.444% | model 3 | 48.828 | 0.541% | 1.0135 | direct |
| NS 3D head | 128 | 3.372 | 3.7455 | 10.221 | 16.953 | 1.628% | 0 | 2.277% | model 3 | 48.828 | 0.541% | 1.0135 | direct |

| Comparison | Model single | Batched | Gain | Batch median / worst | Standard single | Batched | Gain | Batch median / worst | Band | Ratio | Batch outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span ‡ | 13.847 | 4.4631 | 3.1026× ↑ | 0.4932% / 0.8715% | 49.837 | 52.557 | 0.94824× | 0.3902% / 0.8826% | 5% | 11.776× | model |
| NS 3D head | 16.953 | 5.2288 | 3.2422× ↑ | 0.4343% / 0.6167% | 49.837 | 52.557 | 0.94824× | 0.3902% / 0.8826% | 5% | 10.052× | model |

#### NS 3D span

![A9 · NS 3D span · Median and worst](figures/a9-hard-span-strict-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 13.847 | 0 | 0% | 13.847 | 0.4932% / 0.8715% | 49.837 | 0 | 0% | 49.837 | 0.3902% / 0.8826% | 5.394% | 3.5991× | +72.21% | model |
| 256† | 13.793 | 5.6192 | 28.95% | 19.41 | 0.4997% / 0.8924% | 49.771 | 5.6285 | 10.16% | 55.399 | 0.393% / 0.8649% | 5% | 2.8541× | +64.96% | model |
| 512† | 13.817 | 39.743 | 74.21% | 53.558 | 0.4949% / 0.8777% | 49.768 | 39.765 | 44.41% | 89.532 | 0.3846% / 0.8649% | 5% | 1.6717× | +40.18% | model |

## Execution and checks

The new study used 9 H200 jobs and 6.2700 GPU-hours. Together with all previous attempts, 31 jobs used 27.4239 of 60 GPU-hours. The report links 82 figures.

Across the new jobs, 2,143 cells passed the numerical checks and 81 failed, counting development screens. For 10,052 saved returns the largest double-precision reconstruction discrepancy was 2.69e-11. The largest admitted float32 discrepancy was 1.75e-06. The largest independent score difference was 1.11e-16. Swapping the case or shifting the time changed scores by at least 0.0729 and 0.0682, respectively. The largest stage-sum gap among numerically accepted cells was 5.767%.

Saved bank states were reconstructed independently. The local verifier reopens the output samples and references, recomputes scores and controls, checks all repetitions, selections and bounds, compares staged files with Git, and checks scheduler accounting, backend and removal receipts. The double replay bound is 1e-08, the diagnostic bound is 3e-05 and both deliberate misassignments must change a score by more than 1e-07. The numerical gate also rejects nonfinite fields, errors above unity and solver failures.

| Attempt | Job | State | GPU seconds | Use | Commit | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [b2q_1](runs/b2q_1/verified.json) | 8494256 | COMPLETED | 1847 | used | [bc5712e95c](runs/b2q_1/archive/MANIFEST.sha256) | [logs](runs/b2q_1/archive/logs) |
| [b2q_2](runs/b2q_2/verified.json) | 8494295 | COMPLETED | 2336 | used | [25b26c5bcb](runs/b2q_2/archive/MANIFEST.sha256) | [logs](runs/b2q_2/archive/logs) |
| [b3q_1](runs/b3q_1/verified.json) | 8494258 | COMPLETED | 2088 | used | [bc5712e95c](runs/b3q_1/archive/MANIFEST.sha256) | [logs](runs/b3q_1/archive/logs) |
| [easyq_1](runs/easyq_1/verified.json) | 8494259 | COMPLETED | 1204 | used | [bc5712e95c](runs/easyq_1/archive/MANIFEST.sha256) | [logs](runs/easyq_1/archive/logs) |
| [hardq_1](runs/hardq_1/verified.json) | 8494254 | COMPLETED | 4023 | used | [bc5712e95c](runs/hardq_1/archive/MANIFEST.sha256) | [logs](runs/hardq_1/archive/logs) |
| [hardq_2](runs/hardq_2/verified.json) | 8494480 | COMPLETED | 5212 | used | [2d6202d91e](runs/hardq_2/archive/MANIFEST.sha256) | [logs](runs/hardq_2/archive/logs) |
| [landauq_1](runs/landauq_1/verified.json) | 8494253 | COMPLETED | 1766 | used | [bc5712e95c](runs/landauq_1/archive/MANIFEST.sha256) | [logs](runs/landauq_1/archive/logs) |
| [shearq_1](runs/shearq_1/verified.json) | 8494257 | COMPLETED | 2299 | used | [bc5712e95c](runs/shearq_1/archive/MANIFEST.sha256) | [logs](runs/shearq_1/archive/logs) |
| [streamq_1](runs/streamq_1/verified.json) | 8494255 | COMPLETED | 1797 | used | [bc5712e95c](runs/streamq_1/archive/MANIFEST.sha256) | [logs](runs/streamq_1/archive/logs) |

| Attempt | Admitted | Rejected | Samples | Double replay maximum | Local maximum | Swap minimum | Shift minimum | Affinity warnings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b2q_1 | 192 | 1 | 1024 | 6.69e-15 | 1.39e-17 | 0.326 | 0.371 | 0 |
| b2q_2 | 314 | 1 | 1512 | 6.69e-15 | 2.78e-17 | 0.25 | 0.301 | 0 |
| b3q_1 | 145 | 1 | 712 | 2.77e-15 | 2.78e-17 | 0.66 | 0.321 | 0 |
| easyq_1 | 208 | 0 | 976 | 2.91e-15 | 5.55e-17 | 1.16 | 0.172 | 0 |
| hardq_1 | 226 | 13 | 1032 | 4e-14 | 1.11e-16 | 1.26 | 0.588 | 0 |
| hardq_2 | 321 | 65 | 1444 | 2.81e-14 | 5.55e-17 | 1.26 | 0.588 | 0 |
| landauq_1 | 171 | 0 | 764 | 2.69e-11 | 4.16e-17 | 0.0761 | 1.39 | 0 |
| shearq_1 | 383 | 0 | 1736 | 4.25e-14 | 1.39e-17 | 0.226 | 0.0682 | 0 |
| streamq_1 | 183 | 0 | 852 | 1.3e-11 | 2.08e-17 | 0.0729 | 9.45 | 0 |

| Family | Dev cells | Evaluation cells | Numerical rejects | Reasons | Excluded stage splits |
| --- | --- | --- | --- | --- | --- |
| A7 · Burgers 2D | 128 | 65 | 1 | audit failed (1) | — |
| A7 · Burgers 3D | 112 | 34 | 1 | audit failed (1) | — |
| A7 · Navier–Stokes 2D · vortex pair | 172 | 36 | 0 | — | — |
| A7 · Navier–Stokes 2D · double shear | 332 | 51 | 0 | — | — |
| A7 · Navier–Stokes 3D · family B | 206 | 33 | 13 | error above unity (6), nonfinite (7) | — |
| A7 · Vlasov–Poisson 4D · Landau | 151 | 20 | 0 | — | — |
| A7 · Vlasov–Poisson 4D · two-stream | 153 | 30 | 0 | — | — |
| A8 · Burgers 2D | 250 | 65 | 1 | audit failed (1) | — |
| A9 · Navier–Stokes 3D · family B | 345 | 41 | 65 | error above unity (6), nonfinite (59) | — |

### Training and evaluation draws

No evaluation seed matches a listed training seed. Regenerated parameter rows had no matches. Distance is the smallest maximum absolute coordinate difference across training and new rows, including development. The flow cube includes the sibling training seeds checked previously.

| Family | Case seed | Training seeds checked | Rows per seed | Smallest parameter distance |
| --- | --- | --- | --- | --- |
| Burgers 2D | 20261220701 | 0, 1000 | 576, 4032 | 0.01766 |
| Burgers 3D | 20261220702 | 923701 | 1536 | 0.1492 |
| Navier–Stokes 2D · vortex pair | 20261220703 | 2026121801 | 512 | 0.04345 |
| Navier–Stokes 2D · double shear | 20261220704 | 2026121901 | 512 | 0.01018 |
| Navier–Stokes 3D · family B | 20261220705 | 2026111111, 2026111131, 2026111141 | 1024, 1024, 1024 | 0.04161 |
| Vlasov–Poisson 4D · Landau | 20261220706 | 2026121801 | 10 | 5.266e-05 |
| Vlasov–Poisson 4D · two-stream | 20261220707 | 2026121811 | 10 | 6.786e-05 |

[All timed configurations](points.csv) · [All paired clocks, errors and margins](comparisons.csv) · [Evidence fingerprints](LARGE_FILES.sha256) · [Rebuild](README.md). CSV errors, spreads and margins are fractions. Batch rows give per-query time through K. Per-family tables below give the model and standard times on both sides of the shared output call.

## Burgers 2D

Job [8494256](runs/b2q_1/archive/output/result.json) uses side 96 for the common grid and side 256 for selection. The CC reference uses side 2048 and 200 nominal steps. All 5 positive times through $T=0.25$ count. At $n=32768$ the two sample sides are 129, 64, covering 0.001931% of the nodes.

### Selections and attempted replacements

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | Median | 47 | cell0003 | Bank R128 28/10 | 256 | fib4181 | 9.6042 | 0.8041% / 1.383% | 8.8723 | 1.187% / 2.758% | blind | miss |
| Model | Median | 47 | cell0004 | Bank R128 32/10 | 256 | fib4181 | 9.612 | 0.7984% / 1.395% | 8.9779 | 1.198% / 2.755% | attempt | miss |
| Model | Median | 47 | cell0001 | Bank R128 20/10 | 256 | fib4181 | 9.9067 | 0.8306% / 1.331% | 8.9528 | 1.163% / 2.679% | attempt | miss |
| Model | Median | 47 | cell0005 | Bank R128 40/10 | 256 | fib4181 | 10.295 | 0.8079% / 1.405% | 9.1949 | 1.204% / 2.737% | attempt | miss |
| Model | Median | 47 | cell0047 | Bank R384 64/50 | 256 | gauss96 | 62.752 | 0.04585% / 0.09029% | 59.61 | 0.05955% / 0.3848% | replacement ‡ | pass |
| Model | Median and worst | 40 | cell0011 | Bank R192 28/15 | 256 | gauss96 | 14.637 | 0.4144% / 0.5577% | 14.104 | 0.5055% / 1.357% | blind | miss |
| Model | Median and worst | 40 | cell0008 | Bank R192 16/15 | 256 | gauss96 | 14.693 | 0.5684% / 0.9219% | 14.084 | 0.8936% / 2.843% | attempt | miss |
| Model | Median and worst | 40 | cell0009 | Bank R192 20/15 | 256 | gauss96 | 15.009 | 0.4675% / 0.555% | 14.302 | 0.5889% / 1.666% | attempt | miss |
| Model | Median and worst | 40 | cell0015 | Bank R192 64/15 | 256 | gauss96 | 15.026 | 0.3895% / 0.5815% | 14.321 | 0.5167% / 1.352% | attempt | miss |
| Model | Median and worst | 40 | cell0047 | Bank R384 64/50 | 256 | gauss96 | 62.752 | 0.04585% / 0.09029% | 59.61 | 0.05955% / 0.3848% | replacement ‡ | pass |
| Standard | Median | 68 | cell0050 | CC 32/25 | 32 | — | 22.513 | 0.9309% / 1.951% | 20.407 | 1.236% / 2.698% | blind | miss |
| Standard | Median | 68 | cell0097 | CC 64/20 | 64 | — | 22.701 | 0.6628% / 0.9316% | 21.317 | 0.946% / 1.222% | replacement ‡ | pass |
| Standard | Median and worst | 55 | cell0097 | CC 64/20 | 64 | — | 22.701 | 0.6628% / 0.9316% | 21.317 | 0.946% / 1.222% | blind | miss |
| Standard | Median and worst | 55 | cell0089 | CC 60/20 | 60 | — | 23.984 | 0.6741% / 0.9486% | 22.051 | 0.9685% / 1.256% | attempt | miss |
| Standard | Median and worst | 55 | cell0105 | CC 72/20 | 72 | — | 24.032 | 0.6455% / 0.9057% | 20.94 | 0.9087% / 1.175% | attempt | miss |
| Standard | Median and worst | 55 | cell0113 | CC 80/20 | 80 | — | 24.061 | 0.6332% / 0.8872% | 21.608 | 0.8795% / 1.143% | attempt | miss |
| Standard | Median and worst | 55 | cell0126 | CC 96/50 | 96 | — | 40.642 | 0.163% / 0.1905% | 36.913 | 0.2059% / 0.3394% | replacement ‡ | pass |

### Where the shifted sample changed the score most

For each evaluated setting, this shows the largest shifted minus aligned median across the tested sizes. The combined error takes the worse sample within each case before aggregating.

| Dev ID | Setting | n | Aligned median | Shifted median | Combined median / worst |
| --- | --- | --- | --- | --- | --- |
| cell0003 | Bank R128 28/10 | 512 | 1.187% | 1.187% | 1.187% / 2.758% |
| cell0004 | Bank R128 32/10 | 256 | 1.198% | 1.198% | 1.198% / 2.755% |
| cell0001 | Bank R128 20/10 | 256 | 1.163% | 1.162% | 1.163% / 2.679% |
| cell0005 | Bank R128 40/10 | 256 | 1.204% | 1.204% | 1.204% / 2.737% |
| cell0047 | Bank R384 64/50 | 256 | 0.05938% | 0.05955% | 0.05955% / 0.3848% |
| cell0011 | Bank R192 28/15 | 512 | 0.5055% | 0.5054% | 0.5057% / 1.358% |
| cell0008 | Bank R192 16/15 | 256 | 0.8915% | 0.8936% | 0.8936% / 2.843% |
| cell0009 | Bank R192 20/15 | 256 | 0.5889% | 0.5865% | 0.5889% / 1.666% |
| cell0015 | Bank R192 64/15 | 256 | 0.5167% | 0.5167% | 0.5167% / 1.352% |
| cell0050 | CC 32/25 | 256 | 1.236% | 1.234% | 1.236% / 2.698% |
| cell0097 | CC 64/20 | 256 | 0.946% | 0.9459% | 0.946% / 1.222% |
| cell0089 | CC 60/20 | 256 | 0.9685% | 0.9685% | 0.9685% / 1.256% |
| cell0105 | CC 72/20 | 256 | 0.9087% | 0.9086% | 0.9087% / 1.175% |
| cell0113 | CC 80/20 | 256 | 0.8795% | 0.8795% | 0.8795% / 1.143% |
| cell0126 | CC 96/50 | 32768† | 0.2059% | 0.206% | 0.206% / 0.3394% |

![Burgers 2D · blind fixed-size returns](figures/b2-snapshots.png)

### Burgers 2D · Median · blind

Bank R128 28/10 versus CC 32/25. The common return first costs more than the entire model computation at $n=16384$.

![Burgers 2D · Median · blind](figures/b2-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 8.8723 | 0.11136 | 1.239% | 8.9849 | 1.187% / 2.758% | 20.407 | 0.11831 | 0.5761% | 20.537 | 1.236% / 2.698% | 17.13% | — | — | neither |
| 512 | 9.2574 | 0.14683 | 1.561% | 9.4049 | 1.187% / 2.758% | 21.122 | 0.15349 | 0.7214% | 21.276 | 1.236% / 2.698% | 11.67% | — | — | neither |
| 1024 | 9.3955 | 0.16837 | 1.76% | 9.5642 | 1.187% / 2.759% | 21.328 | 0.17977 | 0.8359% | 21.504 | 1.236% / 2.698% | 30.92% | — | — | neither |
| 2048† | 9.7667 | 0.32628 | 3.233% | 10.091 | 1.187% / 2.759% | 20.775 | 0.30346 | 1.44% | 21.075 | 1.236% / 2.698% | 16.67% | — | — | neither |
| 4096† | 9.4864 | 0.86974 | 8.401% | 10.353 | 1.187% / 2.759% | 21.005 | 0.87734 | 4.01% | 21.881 | 1.236% / 2.698% | 13.64% | — | — | neither |
| 8192† | 9.7388 | 3.0404 | 23.78% | 12.785 | 1.187% / 2.759% | 20.927 | 3.0494 | 12.72% | 23.964 | 1.236% / 2.698% | 21.85% | — | — | neither |
| 16384† | 9.9281 | 11.592 | 53.86% | 21.523 | 1.187% / 2.759% | 20.748 | 11.597 | 35.86% | 32.34 | 1.236% / 2.698% | 18.52% | — | — | neither |
| 32768† | 9.3736 | 45.739 | 82.99% | 55.115 | 1.187% / 2.759% | 21.961 | 45.741 | 67.56% | 67.701 | 1.236% / 2.698% | 13.46% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0068 | -0.0009 to 0.0084 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0070 | -0.0007 to 0.0085 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6323 | 0.6300 to 0.6349 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.1523 | 0.1315 to 0.1625 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0032 | -0.0002 to 0.0118 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0032 | -0.0001 to 0.0118 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6259 | 0.6244 to 0.6271 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0928 | 0.0831 to 0.1001 |

### Burgers 2D · Median and worst · blind

Bank R192 28/15 versus CC 64/20. The common return first costs more than the entire model computation at $n=32768$.

![Burgers 2D · Median and worst · blind](figures/b2-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 14.104 | 0.11176 | 0.7862% | 14.216 | 0.5055% / 1.357% | 21.317 | 0.1233 | 0.5749% | 21.448 | 0.946% / 1.222% | 17.94% | — | — | neither |
| 512 | 14.749 | 0.14998 | 1.006% | 14.902 | 0.5057% / 1.358% | 21.209 | 0.15865 | 0.7426% | 21.366 | 0.946% / 1.222% | 17.29% | — | — | neither |
| 1024 | 15.063 | 0.17011 | 1.117% | 15.234 | 0.5056% / 1.358% | 21.427 | 0.17253 | 0.7987% | 21.601 | 0.946% / 1.222% | 20.7% | — | — | neither |
| 2048† | 14.303 | 0.31728 | 2.17% | 14.623 | 0.5057% / 1.358% | 21.028 | 0.30491 | 1.428% | 21.355 | 0.946% / 1.222% | 18.88% | — | — | neither |
| 4096† | 13.989 | 0.86788 | 5.84% | 14.861 | 0.5057% / 1.358% | 22.114 | 0.8725 | 3.794% | 22.994 | 0.946% / 1.222% | 19.08% | — | — | neither |
| 8192† | 14.648 | 3.0422 | 17.2% | 17.685 | 0.5057% / 1.358% | 21.605 | 3.0374 | 12.33% | 24.643 | 0.946% / 1.222% | 17.47% | — | — | neither |
| 16384† | 13.984 | 11.594 | 45.34% | 25.572 | 0.5057% / 1.358% | 21.076 | 11.594 | 35.49% | 32.672 | 0.946% / 1.222% | 11.93% | — | — | neither |
| 32768† | 14.639 | 45.748 | 75.76% | 60.386 | 0.5057% / 1.358% | 21.278 | 45.74 | 68.25% | 67.018 | 0.946% / 1.222% | 6.633% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0010 | -0.0045 to 0.0041 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0010 | -0.0044 to 0.0041 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6312 | 0.6289 to 0.6335 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.1141 | 0.1048 to 0.1240 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0003 | -0.0034 to 0.0027 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0003 | -0.0034 to 0.0026 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6228 | 0.6216 to 0.6240 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0908 | 0.0758 to 0.0993 |

### Burgers 2D ‡ · Median · optimistic

Bank R384 64/50 versus CC 64/20. The common return never overtakes the model computation on this ladder.

![Burgers 2D ‡ · Median · optimistic](figures/b2-model-median-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 59.61 | 0.10967 | 0.1836% | 59.721 | 0.05955% / 0.3848% | 21.317 | 0.1233 | 0.5749% | 21.448 | 0.946% / 1.222% | 13.61% | 0.35914× | -178.4% | standard |
| 512 | 60.098 | 0.14908 | 0.2474% | 60.249 | 0.05953% / 0.3848% | 21.209 | 0.15865 | 0.7426% | 21.366 | 0.946% / 1.222% | 17.29% | 0.35463× | -182% | standard |
| 1024 | 60.083 | 0.16844 | 0.2796% | 60.253 | 0.05952% / 0.3848% | 21.427 | 0.17253 | 0.7987% | 21.601 | 0.946% / 1.222% | 20.7% | 0.35851× | -178.9% | standard |
| 2048† | 60.133 | 0.30437 | 0.5037% | 60.429 | 0.05952% / 0.3848% | 21.028 | 0.30491 | 1.428% | 21.355 | 0.946% / 1.222% | 16.01% | 0.35338× | -183% | standard |
| 4096† | 59.918 | 0.86893 | 1.43% | 60.785 | 0.05951% / 0.3848% | 22.114 | 0.8725 | 3.794% | 22.994 | 0.946% / 1.222% | 5.914% | 0.37829× | -164.3% | standard |
| 8192† | 59.672 | 3.0397 | 4.847% | 62.707 | 0.05951% / 0.3848% | 21.605 | 3.0374 | 12.33% | 24.643 | 0.946% / 1.222% | 17.47% | 0.39298× | -154.5% | standard |
| 16384† | 60.231 | 11.593 | 16.14% | 71.817 | 0.05951% / 0.3848% | 21.076 | 11.594 | 35.49% | 32.672 | 0.946% / 1.222% | 11.93% | 0.45494× | -119.8% | standard |
| 32768† | 60.407 | 45.748 | 43.1% | 106.15 | 0.05951% / 0.3848% | 21.278 | 45.74 | 68.25% | 67.018 | 0.946% / 1.222% | 6.633% | 0.63133× | -58.4% | standard |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0007 | 0.0006 to 0.0012 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0007 | 0.0006 to 0.0012 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6332 | 0.6322 to 0.6338 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0432 | 0.0426 to 0.0436 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0003 | -0.0034 to 0.0027 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0003 | -0.0034 to 0.0026 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6228 | 0.6216 to 0.6240 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0908 | 0.0758 to 0.0993 |

### Burgers 2D ‡ · Median and worst · optimistic

Bank R384 64/50 versus CC 96/50. The common return never overtakes the model computation on this ladder.

![Burgers 2D ‡ · Median and worst · optimistic](figures/b2-model-strict-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 59.61 | 0.10967 | 0.1836% | 59.721 | 0.05955% / 0.3848% | 36.913 | 0.14471 | 0.3906% | 37.048 | 0.2059% / 0.3394% | 9.025% | 0.62035× | -61.2% | standard |
| 512 | 60.098 | 0.14908 | 0.2474% | 60.249 | 0.05953% / 0.3848% | 40.286 | 0.18811 | 0.4648% | 40.469 | 0.2059% / 0.3394% | 7.381% | 0.6717× | -48.88% | standard |
| 1024 | 60.083 | 0.16844 | 0.2796% | 60.253 | 0.05952% / 0.3848% | 37.608 | 0.209 | 0.5527% | 37.812 | 0.206% / 0.3394% | 11.09% | 0.62755× | -59.35% | standard |
| 2048† | 60.133 | 0.30437 | 0.5037% | 60.429 | 0.05952% / 0.3848% | 37.492 | 0.35723 | 0.9436% | 37.857 | 0.206% / 0.3394% | 15.38% | 0.62647× | -59.62% | standard |
| 4096† | 59.918 | 0.86893 | 1.43% | 60.785 | 0.05951% / 0.3848% | 37.412 | 0.90695 | 2.367% | 38.31 | 0.206% / 0.3394% | 5% | 0.63026× | -58.67% | standard |
| 8192† | 59.672 | 3.0397 | 4.847% | 62.707 | 0.05951% / 0.3848% | 38.748 | 3.081 | 7.366% | 41.828 | 0.206% / 0.3394% | 7.514% | 0.66704× | -49.92% | standard |
| 16384† | 60.231 | 11.593 | 16.14% | 71.817 | 0.05951% / 0.3848% | 37.515 | 11.639 | 23.67% | 49.168 | 0.206% / 0.3394% | 5.574% | 0.68463× | -46.06% | standard |
| 32768† | 60.407 | 45.748 | 43.1% | 106.15 | 0.05951% / 0.3848% | 37.545 | 45.792 | 54.95% | 83.329 | 0.206% / 0.3394% | 5% | 0.78499× | -27.39% | standard |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0007 | 0.0006 to 0.0012 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0007 | 0.0006 to 0.0012 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6332 | 0.6322 to 0.6338 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0432 | 0.0426 to 0.0436 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0013 | -0.0029 to 0.0022 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0013 | -0.0029 to 0.0022 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6005 | 0.5981 to 0.6025 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0598 | 0.0550 to 0.0640 |

## Burgers 3D

Job [8494258](runs/b3q_1/archive/output/result.json) uses side 48 for the common grid and side 128 for selection. The CC reference uses side 256 and 100 nominal steps. All 5 positive times through $T=0.25$ count. At $n=1024$ the two sample sides are 65, 32, covering 0.02854% of the nodes.

### Selections and attempted replacements

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | Median | 47 | cell0009 | Bank R128 16/15 | 128 | gl24 | 18.163 | 0.9248% / 4.248% | 17.805 | 1.351% / 3.193% | blind | miss |
| Model | Median | 47 | cell0010 | Bank R128 20/15 | 128 | gl24 | 18.854 | 0.911% / 4.22% | 19 | 1.338% / 3.115% | attempt | miss |
| Model | Median | 47 | cell0011 | Bank R128 24/15 | 128 | gl24 | 21.452 | 0.9138% / 4.212% | 21.298 | 1.337% / 3.101% | attempt | miss |
| Model | Median | 47 | cell0016 | Bank R192 12/15 | 128 | gl24 | 23.319 | 0.8112% / 3.143% | 23.071 | 0.9136% / 2.604% | replacement ‡ | pass |
| Model | Median and worst | 7 | cell0049 | Bank R512 16/50 | 128 | lat32768 | 248.46 | 0.2183% / 0.9093% | 238.84 | 0.2156% / 0.7639% | blind | pass |
| Standard | Median | 40 | cell0066 | CC 24/20 | 24 | — | 26.358 | 0.9995% / 2.131% | 23.878 | 1.082% / 1.322% | blind | miss |
| Standard | Median | 40 | cell0074 | CC 28/20 | 28 | — | 27.378 | 0.8737% / 1.764% | 24.355 | 0.8732% / 1.149% | replacement ‡ | pass |
| Standard | Median and worst | 13 | cell0092 | CC 36/30 | 36 | — | 37.072 | 0.44% / 0.9494% | 34.389 | 0.4685% / 0.5788% | blind | pass |

### Where the shifted sample changed the score most

For each evaluated setting, this shows the largest shifted minus aligned median across the tested sizes. The combined error takes the worse sample within each case before aggregating.

| Dev ID | Setting | n | Aligned median | Shifted median | Combined median / worst |
| --- | --- | --- | --- | --- | --- |
| cell0009 | Bank R128 16/15 | 128 | 1.35% | 1.35% | 1.351% / 3.193% |
| cell0010 | Bank R128 20/15 | 128 | 1.337% | 1.337% | 1.338% / 3.115% |
| cell0011 | Bank R128 24/15 | 128 | 1.336% | 1.336% | 1.337% / 3.101% |
| cell0016 | Bank R192 12/15 | 512† | 0.9135% | 0.9135% | 0.9137% / 2.618% |
| cell0049 | Bank R512 16/50 | 128 | 0.2118% | 0.2156% | 0.2156% / 0.7639% |
| cell0066 | CC 24/20 | 1024† | 1.082% | 1.083% | 1.083% / 1.323% |
| cell0074 | CC 28/20 | 1024† | 0.8732% | 0.8734% | 0.8735% / 1.149% |
| cell0092 | CC 36/30 | 1024† | 0.4682% | 0.4686% | 0.4686% / 0.579% |

![Burgers 3D · blind fixed-size returns](figures/b3-snapshots.png)

### Burgers 3D · Median · blind

Bank R128 16/15 versus CC 24/20. The common return first costs more than the entire model computation at $n=1024$.

![Burgers 3D · Median · blind](figures/b3-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 17.805 | 0.36808 | 2.026% | 18.173 | 1.351% / 3.193% | 23.878 | 0.38015 | 1.567% | 24.258 | 1.082% / 1.322% | 15.49% | — | — | neither |
| 256† | 17.782 | 1.4124 | 7.36% | 19.19 | 1.35% / 3.195% | 23.923 | 1.4118 | 5.574% | 25.328 | 1.083% / 1.322% | 15.43% | — | — | neither |
| 512† | 18.037 | 8.1556 | 31.14% | 26.192 | 1.35% / 3.195% | 23.908 | 8.1402 | 25.4% | 32.044 | 1.083% / 1.323% | 6.837% | — | — | neither |
| 1024† | 17.893 | 56.686 | 76.01% | 74.572 | 1.35% / 3.196% | 23.723 | 56.657 | 70.49% | 80.381 | 1.083% / 1.323% | 5% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 128, 256, 512, 1024 | 0.0014 | -0.0013 to 0.0053 |
| Bank core · all | 128, 256, 512, 1024 | 0.0014 | -0.0014 to 0.0054 |
| Bank output · all | 128, 256, 512, 1024 | 0.8110 | 0.8099 to 0.8118 |
| Bank total · all | 128, 256, 512, 1024 | 0.2186 | 0.2124 to 0.2274 |
| Standard native · all | 128, 256, 512, 1024 | -0.0009 | -0.0027 to 0.0039 |
| Standard core · all | 128, 256, 512, 1024 | -0.0010 | -0.0028 to 0.0039 |
| Standard output · all | 128, 256, 512, 1024 | 0.8062 | 0.8055 to 0.8069 |
| Standard total · all | 128, 256, 512, 1024 | 0.1842 | 0.1747 to 0.1992 |

### Burgers 3D · Median and worst · blind

Bank R512 16/50 versus CC 36/30. The common return never overtakes the model computation on this ladder.

![Burgers 3D · Median and worst · blind](figures/b3-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 238.84 | 0.37877 | 0.1583% | 239.22 | 0.2156% / 0.7639% | 34.389 | 0.38076 | 1.095% | 34.773 | 0.4685% / 0.5788% | 5.494% | 0.14536× | -588% | standard |
| 256† | 238.22 | 1.4162 | 0.591% | 239.64 | 0.2135% / 0.7586% | 34.322 | 1.41 | 3.946% | 35.728 | 0.4685% / 0.5788% | 5% | 0.14909× | -570.7% | standard |
| 512† | 237.46 | 8.198 | 3.337% | 245.65 | 0.2155% / 0.7629% | 34.35 | 8.1396 | 19.15% | 42.497 | 0.4686% / 0.5789% | 5% | 0.173× | -478% | standard |
| 1024† | 238.08 | 57.042 | 19.33% | 295.09 | 0.2149% / 0.761% | 33.992 | 56.659 | 62.51% | 90.642 | 0.4686% / 0.579% | 5% | 0.30717× | -225.6% | standard |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 128, 256, 512, 1024 | -0.0006 | -0.0011 to -0.0001 |
| Bank core · all | 128, 256, 512, 1024 | -0.0006 | -0.0011 to -0.0001 |
| Bank output · all | 128, 256, 512, 1024 | 0.8079 | 0.8071 to 0.8084 |
| Bank total · all | 128, 256, 512, 1024 | 0.0315 | 0.0309 to 0.0360 |
| Standard native · all | 128, 256, 512, 1024 | -0.0016 | -0.0025 to -0.0007 |
| Standard core · all | 128, 256, 512, 1024 | -0.0016 | -0.0025 to -0.0007 |
| Standard output · all | 128, 256, 512, 1024 | 0.8060 | 0.8054 to 0.8066 |
| Standard total · all | 128, 256, 512, 1024 | 0.1466 | 0.1358 to 0.1613 |

### Burgers 3D ‡ · Median · optimistic

Bank R192 12/15 versus CC 28/20. The common return first costs more than the entire model computation at $n=1024$.

![Burgers 3D ‡ · Median · optimistic](figures/b3-model-median-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 23.071 | 0.36985 | 1.578% | 23.435 | 0.9136% / 2.604% | 24.355 | 0.38025 | 1.537% | 24.737 | 0.8732% / 1.149% | 18.01% | 1.0556× | +5.263% | tie |
| 256† | 23.514 | 1.4159 | 5.67% | 24.969 | 0.9135% / 2.621% | 24.239 | 1.4084 | 5.49% | 25.654 | 0.8733% / 1.149% | 11.3% | 1.0274× | +2.668% | tie |
| 512† | 22.831 | 8.1607 | 26.33% | 30.991 | 0.9137% / 2.618% | 24.502 | 8.1391 | 24.94% | 32.639 | 0.8734% / 1.149% | 7.21% | 1.0532× | +5.05% | tie |
| 1024† | 23.257 | 56.611 | 70.88% | 79.867 | 0.9136% / 2.622% | 24.447 | 56.654 | 69.85% | 81.109 | 0.8735% / 1.149% | 5% | 1.0155× | +1.531% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 128, 256, 512, 1024 | -0.0003 | -0.0024 to 0.0038 |
| Bank core · all | 128, 256, 512, 1024 | -0.0003 | -0.0025 to 0.0039 |
| Bank output · all | 128, 256, 512, 1024 | 0.8100 | 0.8091 to 0.8119 |
| Bank total · all | 128, 256, 512, 1024 | 0.1873 | 0.1803 to 0.1988 |
| Standard native · all | 128, 256, 512, 1024 | 0.0011 | -0.0010 to 0.0031 |
| Standard core · all | 128, 256, 512, 1024 | 0.0011 | -0.0009 to 0.0030 |
| Standard output · all | 128, 256, 512, 1024 | 0.8063 | 0.8052 to 0.8068 |
| Standard total · all | 128, 256, 512, 1024 | 0.1829 | 0.1721 to 0.1965 |

## Navier–Stokes 2D · vortex pair

Job [8494259](runs/easyq_1/archive/output/result.json) uses side 64 for the common grid and side 256 for selection. The spectral CN/AB2 reference uses side 128 and 1600 nominal steps. All 5 positive times through $T=0.2$ count. At $n=32768$ the two sample sides are 128, 64, covering 0.001907% of the nodes.

### Selections and attempted replacements

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | Median | 59 | cell0012 | Bank R12 24/5 | 64 | 96 | 3.6495 | 0.8169% / 1.479% | 4.3235 | 0.7683% / 1.142% | blind | pass |
| Model | Median and worst | 39 | cell0020 | Bank R16 32/5 | 64 | 96 | 3.9239 | 0.5744% / 0.9446% | 4.525 | 0.5093% / 0.6132% | blind | pass |
| Standard | Median | 22 | cell0119 | Spectral 20/10 | 20 | — | 1.5148 | 0.813% / 2.867% | 1.7188 | 0.7774% / 2.385% | blind | pass |
| Standard | Median and worst | 6 | cell0129 | Spectral 24/15 | 24 | — | 1.728 | 0.3137% / 0.9759% | 1.8131 | 0.3057% / 0.6646% | blind | pass |

### Where the shifted sample changed the score most

For each evaluated setting, this shows the largest shifted minus aligned median across the tested sizes. The combined error takes the worse sample within each case before aggregating.

| Dev ID | Setting | n | Aligned median | Shifted median | Combined median / worst |
| --- | --- | --- | --- | --- | --- |
| cell0012 | Bank R12 24/5 | 256† | 0.7683% | 0.7683% | 0.7683% / 1.142% |
| cell0020 | Bank R16 32/5 | 32768† | 0.5093% | 0.5093% | 0.5093% / 0.6132% |
| cell0119 | Spectral 20/10 | 32768† | 0.7774% | 0.7774% | 0.7774% / 2.385% |
| cell0129 | Spectral 24/15 | 32768† | 0.3057% | 0.3057% | 0.3057% / 0.6646% |

![Navier–Stokes 2D · vortex pair · blind fixed-size returns](figures/easy-snapshots.png)

### Vortex pair · Median · blind

Bank R12 24/5 versus Spectral 20/10. The common return first costs more than the entire model computation at $n=8192$.

![Vortex pair · Median · blind](figures/easy-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 4.3235 | 0.19336 | 4.28% | 4.5183 | 0.7683% / 1.142% | 1.7188 | 0.19322 | 10.03% | 1.926 | 0.7774% / 2.385% | 45.11% | 0.42626× | -134.6% | standard |
| 512† | 4.2826 | 0.22047 | 4.897% | 4.5019 | 0.7683% / 1.142% | 1.7238 | 0.22518 | 11.5% | 1.9585 | 0.7774% / 2.385% | 47.71% | 0.43504× | -129.9% | standard |
| 1024† | 4.3432 | 0.32811 | 7.026% | 4.6698 | 0.7683% / 1.142% | 1.7624 | 0.3303 | 15.73% | 2.1004 | 0.7774% / 2.385% | 36.6% | 0.44979× | -122.3% | standard |
| 2048† | 4.3397 | 0.72531 | 14.32% | 5.0647 | 0.7683% / 1.142% | 1.8079 | 0.73188 | 28.81% | 2.5402 | 0.7774% / 2.385% | 22.4% | 0.50155× | -99.38% | standard |
| 4096† | 4.2292 | 2.2228 | 34.43% | 6.4557 | 0.7683% / 1.142% | 1.7134 | 2.2348 | 56.64% | 3.9456 | 0.7774% / 2.385% | 41.25% | 0.61119× | -63.62% | standard |
| 8192† | 4.2544 | 9.7477 | 69.64% | 13.998 | 0.7683% / 1.142% | 1.9061 | 9.8071 | 83.67% | 11.721 | 0.7774% / 2.385% | 10% | 0.83735× | -19.42% | standard |
| 16384† | 4.2889 | 38.587 | 90% | 42.876 | 0.7683% / 1.142% | 1.9288 | 38.759 | 95.28% | 40.678 | 0.7774% / 2.385% | 5% | 0.94874× | -5.403% | standard |
| 32768† | 4.1405 | 161.14 | 97.49% | 165.28 | 0.7683% / 1.142% | 1.6551 | 161.79 | 99% | 163.43 | 0.7774% / 2.385% | 5% | 0.98883× | -1.129% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0097 to -0.0005 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0033 | -0.0093 to -0.0005 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7230 | 0.7215 to 0.7235 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3435 | 0.3381 to 0.3461 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0040 | -0.0025 to 0.0088 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0041 | -0.0009 to 0.0088 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7226 | 0.7210 to 0.7234 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4453 | 0.4449 to 0.4470 |

### Vortex pair · Median and worst · blind

Bank R16 32/5 versus Spectral 24/15. The common return first costs more than the entire model computation at $n=8192$.

![Vortex pair · Median and worst · blind](figures/easy-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 4.525 | 0.19188 | 4.067% | 4.7176 | 0.5093% / 0.6132% | 1.8131 | 0.19268 | 9.613% | 2.0043 | 0.3057% / 0.6646% | 53.35% | 0.42486× | -135.4% | standard |
| 512† | 4.6956 | 0.2211 | 4.499% | 4.9148 | 0.5093% / 0.6132% | 1.8123 | 0.22106 | 10.88% | 2.0321 | 0.3057% / 0.6646% | 43.67% | 0.41346× | -141.9% | standard |
| 1024† | 4.4102 | 0.32974 | 6.951% | 4.7435 | 0.5093% / 0.6132% | 2.0258 | 0.3305 | 13.97% | 2.3662 | 0.3057% / 0.6646% | 23.36% | 0.49883× | -100.5% | standard |
| 2048† | 4.492 | 0.72862 | 13.94% | 5.2254 | 0.5093% / 0.6132% | 1.8668 | 0.73494 | 28.26% | 2.6007 | 0.3057% / 0.6646% | 27.18% | 0.4977× | -100.9% | standard |
| 4096† | 4.5314 | 2.2257 | 32.93% | 6.758 | 0.5093% / 0.6132% | 1.8712 | 2.2332 | 54.35% | 4.1092 | 0.3057% / 0.6646% | 21.5% | 0.60806× | -64.46% | standard |
| 8192† | 4.4203 | 9.7461 | 68.78% | 14.169 | 0.5093% / 0.6132% | 1.9998 | 9.7939 | 83.08% | 11.788 | 0.3057% / 0.6646% | 13.85% | 0.83196× | -20.2% | standard |
| 16384† | 4.527 | 38.652 | 89.49% | 43.19 | 0.5093% / 0.6132% | 1.94 | 38.758 | 95.23% | 40.698 | 0.3057% / 0.6646% | 5% | 0.9423× | -6.124% | standard |
| 32768† | 4.576 | 161.15 | 97.25% | 165.71 | 0.5093% / 0.6132% | 1.8458 | 161.79 | 98.87% | 163.64 | 0.3057% / 0.6646% | 5% | 0.98753× | -1.263% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0008 | -0.0044 to -0.0001 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0008 | -0.0042 to -0.0001 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7233 | 0.7222 to 0.7236 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3377 | 0.3339 to 0.3408 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0043 | -0.0031 to 0.0077 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0037 | -0.0033 to 0.0064 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7234 | 0.7228 to 0.7237 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4386 | 0.4342 to 0.4407 |

## Navier–Stokes 2D · double shear

Job [8494257](runs/shearq_1/archive/output/result.json) uses side 512 for the common grid and side 1024 for selection. The spectral strip reference uses side 2048 and 1600 nominal steps. All 5 positive times through $T=0.04$ count. At $n=32768$ the two sample sides are 256, 128, covering 0.007629% of the nodes.

### Selections and attempted replacements

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | Median | 108 | cell0021 | Bank R8 512/3 | 1024 | 1024 | 2.5781 | 0.8028% / 1.309% | 3.1021 | 1.087% / 1.703% | blind | miss |
| Model | Median | 108 | cell0014 | Bank R8 288/3 | 1024 | 1024 | 2.8685 | 0.8357% / 1.328% | 3.5196 | 1.133% / 1.654% | attempt | miss |
| Model | Median | 108 | cell0016 | Bank R8 336/3 | 1024 | 1024 | 2.9311 | 0.8089% / 1.311% | 3.5856 | 1.105% / 1.675% | attempt | miss |
| Model | Median | 108 | cell0018 | Bank R8 368/3 | 1024 | 1024 | 3.0053 | 0.8033% / 1.308% | 3.5852 | 1.097% / 1.686% | attempt | miss |
| Model | Median | 108 | cell0142 | Bank R32 512/20 | 1024 | 1024 | 8.576 | 0.1016% / 0.1326% | 8.6139 | 0.107% / 0.1333% | replacement ‡ | pass |
| Model | Median and worst | 81 | cell0049 | Bank R12 336/5 | 1024 | 1024 | 3.473 | 0.4151% / 0.5737% | 4.1657 | 0.4828% / 0.7325% | blind | pass |
| Standard | Median | 50 | cell0265 | Strip 512/9 | 512 | — | 1.5377 | 0.7414% / 0.8492% | 1.5875 | 0.9493% / 1.372% | blind | pass |
| Standard | Median and worst | 39 | cell0265 | Strip 512/9 | 512 | — | 1.5377 | 0.7414% / 0.8492% | 1.5875 | 0.9493% / 1.372% | blind | miss |
| Standard | Median and worst | 39 | cell0266 | Strip 512/10 | 512 | — | 1.8165 | 0.6075% / 0.7007% | 1.6046 | 0.7706% / 1.147% | attempt | miss |
| Standard | Median and worst | 39 | cell0238 | Strip 384/9 | 384 | — | 1.8613 | 0.8875% / 0.9811% | 1.7675 | 1.059% / 1.491% | attempt | miss |
| Standard | Median and worst | 39 | cell0256 | Strip 448/9 | 448 | — | 1.9186 | 0.8076% / 0.9279% | 1.8412 | 0.9915% / 1.379% | attempt | miss |
| Standard | Median and worst | 39 | cell0268 | Strip 512/20 | 512 | — | 2.1337 | 0.2655% / 0.3088% | 2.0106 | 0.2834% / 0.4036% | replacement ‡ | pass |

### Where the shifted sample changed the score most

For each evaluated setting, this shows the largest shifted minus aligned median across the tested sizes. The combined error takes the worse sample within each case before aggregating.

| Dev ID | Setting | n | Aligned median | Shifted median | Combined median / worst |
| --- | --- | --- | --- | --- | --- |
| cell0021 | Bank R8 512/3 | 512 | 1.086% | 1.099% | 1.117% / 1.641% |
| cell0014 | Bank R8 288/3 | 1024 | 1.133% | 1.106% | 1.133% / 1.654% |
| cell0016 | Bank R8 336/3 | 1024 | 1.105% | 1.083% | 1.105% / 1.675% |
| cell0018 | Bank R8 368/3 | 1024 | 1.097% | 1.076% | 1.097% / 1.686% |
| cell0142 | Bank R32 512/20 | 512 | 0.107% | 0.1053% | 0.1076% / 0.1324% |
| cell0049 | Bank R12 336/5 | 512 | 0.4812% | 0.4807% | 0.4868% / 0.7142% |
| cell0265 | Strip 512/9 | 512 | 0.9476% | 0.9447% | 0.9476% / 1.372% |
| cell0266 | Strip 512/10 | 1024 | 0.7706% | 0.7648% | 0.7706% / 1.147% |
| cell0238 | Strip 384/9 | 1024 | 1.052% | 1.056% | 1.059% / 1.491% |
| cell0256 | Strip 448/9 | 1024 | 0.9745% | 0.963% | 0.9915% / 1.379% |
| cell0268 | Strip 512/20 | 4096† | 0.2799% | 0.2808% | 0.2845% / 0.4058% |

![Navier–Stokes 2D · double shear · blind fixed-size returns](figures/shear-snapshots.png)

### Double shear · Median · blind

Bank R8 512/3 versus Strip 512/9. The common return first costs more than the entire model computation at $n=4096$.

![Double shear · Median · blind](figures/shear-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 3.2637 | 0.31617 | 8.835% | 3.5786 | 1.086% / 1.641% | 1.6189 | 0.31812 | 16.44% | 1.9345 | 0.9476% / 1.372% | 38.39% | — | — | standard only |
| 512 | 3.3724 | 0 | 0% | 3.3724 | 1.117% / 1.641% | 1.5846 | 0 | 0% | 1.5846 | 0.9476% / 1.372% | 34.56% | — | — | standard only |
| 1024 | 3.1021 | 0.6566 | 17.47% | 3.7585 | 1.087% / 1.703% | 1.5875 | 0.65814 | 29.31% | 2.2455 | 0.9493% / 1.372% | 52.59% | — | — | standard only |
| 2048† | 3.2111 | 1.6893 | 34.52% | 4.8939 | 1.092% / 1.648% | 1.5376 | 1.6891 | 52.37% | 3.2251 | 0.948% / 1.372% | 21.52% | — | — | standard only |
| 4096† | 3.1524 | 5.494 | 63.54% | 8.6469 | 1.086% / 1.681% | 1.5473 | 5.4944 | 78.03% | 7.0418 | 0.949% / 1.372% | 25.4% | — | — | standard only |
| 8192† | 3.2737 | 21.516 | 86.81% | 24.785 | 1.086% / 1.666% | 1.5452 | 21.525 | 93.23% | 23.088 | 0.9486% / 1.372% | 6.569% | — | — | standard only |
| 16384† | 3.1354 | 84.516 | 96.43% | 87.643 | 1.086% / 1.673% | 1.5756 | 84.402 | 98.16% | 85.98 | 0.9488% / 1.372% | 5% | — | — | standard only |
| 32768† | 3.1645 | 340.49 | 99.11% | 343.54 | 1.086% / 1.67% | 1.5511 | 340.81 | 99.48% | 342.6 | 0.9487% / 1.372% | 5% | — | — | standard only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0038 | -0.0057 to 0.0008 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0038 | -0.0057 to 0.0008 |
| Bank output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7524 | 0.7520 to 0.7528 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4677 | 0.4663 to 0.4710 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7518 | 0.7509 to 0.7521 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5494 | 0.5483 to 0.5506 |

### Double shear · Median and worst · blind

Bank R12 336/5 versus Strip 512/9. The common return first costs more than the entire model computation at $n=4096$.

![Double shear · Median and worst · blind](figures/shear-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 4.4082 | 0.303 | 6.43% | 4.7124 | 0.4812% / 0.713% | 1.6189 | 0.31812 | 16.44% | 1.9345 | 0.9476% / 1.372% | 32.26% | — | — | model only |
| 512 | 4.1403 | 0 | 0% | 4.1403 | 0.4868% / 0.7142% | 1.5846 | 0 | 0% | 1.5846 | 0.9476% / 1.372% | 19.96% | — | — | model only |
| 1024 | 4.1657 | 0.649 | 13.48% | 4.8157 | 0.4828% / 0.7325% | 1.5875 | 0.65814 | 29.31% | 2.2455 | 0.9493% / 1.372% | 34.65% | — | — | model only |
| 2048† | 4.1129 | 1.6863 | 29.07% | 5.8006 | 0.484% / 0.7288% | 1.5376 | 1.6891 | 52.37% | 3.2251 | 0.948% / 1.372% | 21.52% | — | — | model only |
| 4096† | 4.0673 | 5.5033 | 57.43% | 9.5827 | 0.4831% / 0.7323% | 1.5473 | 5.4944 | 78.03% | 7.0418 | 0.949% / 1.372% | 23.33% | — | — | model only |
| 8192† | 4.1258 | 21.593 | 84% | 25.707 | 0.4835% / 0.7309% | 1.5452 | 21.525 | 93.23% | 23.088 | 0.9486% / 1.372% | 5.838% | — | — | model only |
| 16384† | 3.9652 | 84.676 | 95.49% | 88.672 | 0.4833% / 0.7317% | 1.5756 | 84.402 | 98.16% | 85.98 | 0.9488% / 1.372% | 5% | — | — | model only |
| 32768† | 3.9971 | 343.55 | 98.8% | 347.71 | 0.4834% / 0.7313% | 1.5511 | 340.81 | 99.48% | 342.6 | 0.9487% / 1.372% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0087 | -0.0117 to -0.0014 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0081 | -0.0112 to -0.0013 |
| Bank output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7570 | 0.7556 to 0.7575 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4376 | 0.4341 to 0.4450 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7518 | 0.7509 to 0.7521 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5494 | 0.5483 to 0.5506 |

### Double shear ‡ · Median · optimistic

Bank R32 512/20 versus Strip 512/9. The common return first costs more than the entire model computation at $n=8192$.

![Double shear ‡ · Median · optimistic](figures/shear-model-median-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 8.6182 | 0.32006 | 3.579% | 8.9425 | 0.107% / 0.1278% | 1.6189 | 0.31812 | 16.44% | 1.9345 | 0.9476% / 1.372% | 32.26% | 0.21632× | -362.3% | standard |
| 512 | 8.549 | 0 | 0% | 8.549 | 0.1076% / 0.1324% | 1.5846 | 0 | 0% | 1.5846 | 0.9476% / 1.372% | 15.77% | 0.18535× | -439.5% | standard |
| 1024 | 8.6139 | 0.65724 | 7.089% | 9.2716 | 0.107% / 0.1333% | 1.5875 | 0.65814 | 29.31% | 2.2455 | 0.9493% / 1.372% | 34.65% | 0.24219× | -312.9% | standard |
| 2048† | 8.5785 | 1.6904 | 16.46% | 10.271 | 0.107% / 0.1278% | 1.5376 | 1.6891 | 52.37% | 3.2251 | 0.948% / 1.372% | 21.52% | 0.31399× | -218.5% | standard |
| 4096† | 8.554 | 5.492 | 39.09% | 14.049 | 0.107% / 0.1306% | 1.5473 | 5.4944 | 78.03% | 7.0418 | 0.949% / 1.372% | 8.618% | 0.50123× | -99.51% | standard |
| 8192† | 8.5594 | 21.514 | 71.51% | 30.084 | 0.107% / 0.1289% | 1.5452 | 21.525 | 93.23% | 23.088 | 0.9486% / 1.372% | 5% | 0.76745× | -30.3% | standard |
| 16384† | 8.6105 | 84.246 | 90.63% | 92.953 | 0.107% / 0.1297% | 1.5756 | 84.402 | 98.16% | 85.98 | 0.9488% / 1.372% | 5% | 0.92498× | -8.11% | standard |
| 32768† | 8.5035 | 341.05 | 97.57% | 349.54 | 0.107% / 0.1293% | 1.5511 | 340.81 | 99.48% | 342.6 | 0.9487% / 1.372% | 5% | 0.98017× | -2.023% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0007 | -0.0013 to 0.0009 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0007 | -0.0013 to 0.0009 |
| Bank output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7513 | 0.7509 to 0.7524 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3558 | 0.3541 to 0.3565 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7518 | 0.7509 to 0.7521 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5494 | 0.5483 to 0.5506 |

### Double shear ‡ · Median and worst · optimistic

Bank R12 336/5 versus Strip 512/20. The common return first costs more than the entire model computation at $n=4096$.

![Double shear ‡ · Median and worst · optimistic](figures/shear-model-strict-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 4.4082 | 0.303 | 6.43% | 4.7124 | 0.4812% / 0.713% | 1.9732 | 0.32637 | 14.2% | 2.299 | 0.2799% / 0.3833% | 29.32% | 0.48786× | -105% | standard |
| 512 | 4.1403 | 0 | 0% | 4.1403 | 0.4868% / 0.7142% | 1.9856 | 0 | 0% | 1.9856 | 0.2869% / 0.3943% | 19.96% | 0.47958× | -108.5% | standard |
| 1024 | 4.1657 | 0.649 | 13.48% | 4.8157 | 0.4828% / 0.7325% | 2.0106 | 0.66768 | 24.9% | 2.6816 | 0.2834% / 0.4036% | 23.93% | 0.55685× | -79.58% | standard |
| 2048† | 4.1129 | 1.6863 | 29.07% | 5.8006 | 0.484% / 0.7288% | 1.9195 | 1.7008 | 46.84% | 3.6314 | 0.2857% / 0.4048% | 16.11% | 0.62603× | -59.74% | standard |
| 4096† | 4.0673 | 5.5033 | 57.43% | 9.5827 | 0.4831% / 0.7323% | 1.9029 | 5.5046 | 74.14% | 7.4249 | 0.2845% / 0.4058% | 23.33% | 0.77483× | -29.06% | standard |
| 8192† | 4.1258 | 21.593 | 84% | 25.707 | 0.4835% / 0.7309% | 2.0107 | 21.551 | 91.5% | 23.553 | 0.2851% / 0.4057% | 5.838% | 0.91622× | -9.144% | standard |
| 16384† | 3.9652 | 84.676 | 95.49% | 88.672 | 0.4833% / 0.7317% | 1.8413 | 84.53 | 97.84% | 86.394 | 0.2848% / 0.4059% | 5% | 0.9743× | -2.638% | tie |
| 32768† | 3.9971 | 343.55 | 98.8% | 347.71 | 0.4834% / 0.7313% | 1.9104 | 341.25 | 99.47% | 343.06 | 0.2849% / 0.4058% | 5% | 0.98663× | -1.355% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0087 | -0.0117 to -0.0014 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0081 | -0.0112 to -0.0013 |
| Bank output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7570 | 0.7556 to 0.7575 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4376 | 0.4341 to 0.4450 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0053 | -0.0076 to -0.0016 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0053 | -0.0076 to -0.0016 |
| Standard output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7493 | 0.7490 to 0.7498 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5250 | 0.5230 to 0.5275 |

## Navier–Stokes 3D · family B

Job [8494254](runs/hardq_1/archive/output/result.json) uses side 80 for the common grid and side 128 for selection. The spectral CN/AB2 reference uses side 256 and 800 nominal steps. All 5 positive times through $T=0.2$ count. At $n=512$ the two sample sides are 32, 16, covering 0.02747% of the nodes.

### Selections and attempted replacements

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Span | Median | 53 | cell0014 | Span R64 44/10 | 64 | 0.98 | 5.6329 | 0.8714% / 2.208% | 6.26 | 1.715% / 2.522% | blind | miss |
| Span | Median | 53 | cell0019 | Span R64 64/10 | 64 | 0.98 | 5.6511 | 0.7461% / 1.36% | 5.9591 | 1.214% / 2.136% | attempt | miss |
| Span | Median | 53 | cell0015 | Span R64 48/10 | 64 | 0.98 | 5.6769 | 0.7948% / 1.823% | 6.2841 | 1.493% / 2.383% | attempt | miss |
| Span | Median | 53 | cell0017 | Span R64 56/10 | 64 | 0.98 | 5.8283 | 0.7483% / 1.495% | 6.3614 | 1.288% / 2.217% | attempt | miss |
| Span | Median | 53 | cell0087 | Span R112 80/20 | 64 | 0.98 | 11.588 | 0.3062% / 0.694% | 12.299 | 0.4932% / 0.8715% | replacement ‡ | pass |
| Span | Median and worst | 14 | cell0065 | Span R96 80/15 | 64 | 0.98 | 8.4943 | 0.3676% / 0.8543% | 8.4976 | 0.6548% / 1.148% | blind | miss |
| Span | Median and worst | 14 | cell0063 | Span R96 64/15 | 64 | 0.98 | 8.5211 | 0.3676% / 0.8543% | 8.3585 | 0.6548% / 1.148% | attempt | miss |
| Span | Median and worst | 14 | cell0064 | Span R96 72/15 | 64 | 0.98 | 8.9146 | 0.3676% / 0.8543% | 8.9487 | 0.6548% / 1.148% | attempt | miss |
| Span | Median and worst | 14 | cell0062 | Span R96 60/15 | 64 | 0.98 | 8.9956 | 0.3711% / 0.9183% | 8.8223 | 0.6736% / 1.257% | attempt | miss |
| Span | Median and worst | 14 | cell0087 | Span R112 80/20 | 64 | 0.98 | 11.588 | 0.3062% / 0.694% | 12.299 | 0.4932% / 0.8715% | replacement ‡ | pass |
| Head | Median | 36 | cell0109 | Head R96 80/10 | 128 | 584 | 18.702 | 0.3351% / 0.4583% | 18.697 | 0.4413% / 0.6307% | blind | pass |
| Head | Median and worst | 20 | cell0109 | Head R96 80/10 | 128 | 584 | 18.702 | 0.3351% / 0.4583% | 18.697 | 0.4413% / 0.6307% | blind | pass |
| Standard | Median | 22 | cell0173 | Spectral 60/40 | 60 | — | 10.698 | 0.9498% / 3.87% | 10.712 | 2.165% / 6.165% | blind | miss |
| Standard | Median | 22 | cell0182 | Spectral 64/40 | 64 | — | 11.394 | 0.782% / 3.316% | 11.386 | 5.702% / 2.197e+67% | attempt | miss |
| Standard | Median | 22 | cell0174 | Spectral 60/45 | 60 | — | 11.748 | 0.8699% / 3.818% | 11.712 | 1.999% / 3.766% | attempt | miss |
| Standard | Median | 22 | cell0183 | Spectral 64/45 | 64 | — | 12.527 | 0.6749% / 2.898% | 12.606 | 1.614% / 7.3% | attempt | miss |
| Standard | Median | 22 | cell0205 | Spectral 80/120 | 80 | — | 53.876 | 0.1866% / 1.288% | 54.083 | 0.5999% / 1.348% | replacement ‡ | pass |
| Standard | Median and worst | 0 | cell0205 | Spectral 80/120 | 80 | — | 53.876 | 0.1866% / 1.288% | 54.083 | 0.5999% / 1.348% | diagnostic | miss |

### Where the shifted sample changed the score most

For each evaluated setting, this shows the largest shifted minus aligned median across the tested sizes. The combined error takes the worse sample within each case before aggregating.

| Dev ID | Setting | n | Aligned median | Shifted median | Combined median / worst |
| --- | --- | --- | --- | --- | --- |
| cell0014 | Span R64 44/10 | 128 | 1.521% | 1.662% | 1.715% / 2.522% |
| cell0019 | Span R64 64/10 | 128 | 1.162% | 1.214% | 1.214% / 2.136% |
| cell0015 | Span R64 48/10 | 128 | 1.376% | 1.454% | 1.493% / 2.383% |
| cell0017 | Span R64 56/10 | 128 | 1.227% | 1.271% | 1.288% / 2.217% |
| cell0087 | Span R112 80/20 | 256† | 0.4932% | 0.4868% | 0.4997% / 0.8924% |
| cell0065 | Span R96 80/15 | 128 | 0.6073% | 0.6247% | 0.6548% / 1.148% |
| cell0063 | Span R96 64/15 | 128 | 0.6073% | 0.6247% | 0.6548% / 1.148% |
| cell0064 | Span R96 72/15 | 128 | 0.6073% | 0.6247% | 0.6548% / 1.148% |
| cell0062 | Span R96 60/15 | 128 | 0.6517% | 0.6361% | 0.6736% / 1.257% |
| cell0109 | Head R96 80/10 | 128 | 0.4375% | 0.4246% | 0.4413% / 0.6307% |
| cell0173 | Spectral 60/40 | 256† | 2.102% | 2.172% | 2.175% / 6.165% |
| cell0174 | Spectral 60/45 | 128 | 1.98% | 1.955% | 1.999% / 3.766% |
| cell0183 | Spectral 64/45 | 128 | 1.596% | 1.472% | 1.614% / 7.3% |
| cell0205 | Spectral 80/120 | 256† | 0.5785% | 0.5577% | 0.5999% / 1.268% |

![Navier–Stokes 3D · family B · blind fixed-size returns](figures/hard-snapshots.png)

### NS 3D span · Median · blind

Span R64 44/10 versus Spectral 60/40. The common return first costs more than the entire model computation at $n=512$.

![NS 3D span · Median · blind](figures/hard-span-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 6.26 | 0.92607 | 12.89% | 7.187 | 1.715% / 2.522% | 10.712 | 0.92143 | 7.917% | 11.639 | 2.165% / 6.165% | 8.659% | — | — | neither |
| 256† | 6.2398 | 4.2029 | 40.25% | 10.441 | 1.699% / 2.522% | 10.693 | 4.2029 | 28.21% | 14.899 | 2.175% / 6.165% | 7.012% | — | — | neither |
| 512† | 6.2549 | 33.65 | 84.33% | 39.903 | 1.708% / 2.522% | 10.685 | 33.643 | 75.85% | 44.353 | 2.172% / 6.165% | 5% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span native · all | 128, 256, 512 | -0.0009 | -0.0019 to 0.0005 |
| Span core · all | 128, 256, 512 | -0.0002 | -0.0010 to 0.0011 |
| Span output · all | 128, 256, 512 | 0.8639 | 0.8637 to 0.8642 |
| Span total · all | 128, 256, 512 | 0.4122 | 0.4119 to 0.4128 |
| Standard native · all | 128, 256, 512 | -0.0006 | -0.0011 to 0.0005 |
| Standard core · all | 128, 256, 512 | -0.0006 | -0.0017 to 0.0007 |
| Standard output · all | 128, 256, 512 | 0.8650 | 0.8649 to 0.8652 |
| Standard total · all | 128, 256, 512 | 0.3217 | 0.3209 to 0.3224 |

### NS 3D head · Median · blind

Head R96 80/10 versus Spectral 60/40. The common return first costs more than the entire model computation at $n=512$.

![NS 3D head · Median · blind](figures/hard-head-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 18.697 | 0.93536 | 4.764% | 19.634 | 0.4413% / 0.6307% | 10.712 | 0.92143 | 7.917% | 11.639 | 2.165% / 6.165% | 5.7% | — | — | model only |
| 256† | 18.69 | 4.2236 | 18.43% | 22.921 | 0.4375% / 0.6497% | 10.693 | 4.2029 | 28.21% | 14.899 | 2.175% / 6.165% | 5% | — | — | model only |
| 512† | 18.649 | 33.684 | 64.36% | 52.334 | 0.4375% / 0.6307% | 10.685 | 33.643 | 75.85% | 44.353 | 2.172% / 6.165% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Head native · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head core · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head output · all | 128, 256, 512 | 0.8617 | 0.8608 to 0.8626 |
| Head total · all | 128, 256, 512 | 0.2357 | 0.2353 to 0.2361 |
| Standard native · all | 128, 256, 512 | -0.0006 | -0.0011 to 0.0005 |
| Standard core · all | 128, 256, 512 | -0.0006 | -0.0017 to 0.0007 |
| Standard output · all | 128, 256, 512 | 0.8650 | 0.8649 to 0.8652 |
| Standard total · all | 128, 256, 512 | 0.3217 | 0.3209 to 0.3224 |

### NS 3D span · Median and worst · blind

Span R96 80/15 versus Spectral 80/120. The common return first costs more than the entire model computation at $n=512$.

![NS 3D span · Median and worst · blind](figures/hard-span-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 8.4976 | 0.94157 | 9.971% | 9.4432 | 0.6548% / 1.148% | 54.083 | 0.93893 | 1.706% | 55.027 | 0.5999% / 1.348% | 7.371% | — | — | neither |
| 256† | 8.5012 | 4.2199 | 33.17% | 12.721 | 0.6252% / 1.161% | 54.03 | 4.2234 | 7.25% | 58.252 | 0.5999% / 1.268% | 5% | — | — | neither |
| 512† | 8.5095 | 33.67 | 79.82% | 42.184 | 0.6398% / 1.153% | 54.01 | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | 5% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span native · all | 128, 256, 512 | 0.0003 | -0.0014 to 0.0015 |
| Span core · all | 128, 256, 512 | 0.0003 | -0.0014 to 0.0015 |
| Span output · all | 128, 256, 512 | 0.8600 | 0.8593 to 0.8614 |
| Span total · all | 128, 256, 512 | 0.3599 | 0.3587 to 0.3607 |
| Standard native · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard core · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard output · all | 128, 256, 512 | 0.8608 | 0.8605 to 0.8613 |
| Standard total · all | 128, 256, 512 | 0.1121 | 0.1120 to 0.1124 |

### NS 3D head · Median and worst · blind

Head R96 80/10 versus Spectral 80/120. The common return first costs more than the entire model computation at $n=512$.

![NS 3D head · Median and worst · blind](figures/hard-head-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 18.697 | 0.93536 | 4.764% | 19.634 | 0.4413% / 0.6307% | 54.083 | 0.93893 | 1.706% | 55.027 | 0.5999% / 1.348% | 5% | — | — | model only |
| 256† | 18.69 | 4.2236 | 18.43% | 22.921 | 0.4375% / 0.6497% | 54.03 | 4.2234 | 7.25% | 58.252 | 0.5999% / 1.268% | 5% | — | — | model only |
| 512† | 18.649 | 33.684 | 64.36% | 52.334 | 0.4375% / 0.6307% | 54.01 | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Head native · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head core · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head output · all | 128, 256, 512 | 0.8617 | 0.8608 to 0.8626 |
| Head total · all | 128, 256, 512 | 0.2357 | 0.2353 to 0.2361 |
| Standard native · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard core · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard output · all | 128, 256, 512 | 0.8608 | 0.8605 to 0.8613 |
| Standard total · all | 128, 256, 512 | 0.1121 | 0.1120 to 0.1124 |

### NS 3D span ‡ · Median · optimistic

Span R112 80/20 versus Spectral 80/120. The common return first costs more than the entire model computation at $n=512$.

![NS 3D span ‡ · Median · optimistic](figures/hard-span-median-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 12.299 | 0.94216 | 7.116% | 13.239 | 0.4932% / 0.8715% | 54.083 | 0.93893 | 1.706% | 55.027 | 0.5999% / 1.348% | 5% | 4.1562× | +75.94% | model |
| 256† | 12.284 | 4.2189 | 25.57% | 16.499 | 0.4997% / 0.8924% | 54.03 | 4.2234 | 7.25% | 58.252 | 0.5999% / 1.268% | 5% | 3.5306× | +71.68% | model |
| 512† | 12.279 | 33.672 | 73.27% | 45.955 | 0.4949% / 0.8777% | 54.01 | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | 5% | 1.9086× | +47.6% | model |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span native · all | 128, 256, 512 | -0.0004 | -0.0016 to 0.0008 |
| Span core · all | 128, 256, 512 | -0.0004 | -0.0016 to 0.0008 |
| Span output · all | 128, 256, 512 | 0.8599 | 0.8596 to 0.8616 |
| Span total · all | 128, 256, 512 | 0.2992 | 0.2985 to 0.3001 |
| Standard native · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard core · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard output · all | 128, 256, 512 | 0.8608 | 0.8605 to 0.8613 |
| Standard total · all | 128, 256, 512 | 0.1121 | 0.1120 to 0.1124 |

### NS 3D head ‡ · Median · optimistic

Head R96 80/10 versus Spectral 80/120. The common return first costs more than the entire model computation at $n=512$.

![NS 3D head ‡ · Median · optimistic](figures/hard-head-median-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 18.697 | 0.93536 | 4.764% | 19.634 | 0.4413% / 0.6307% | 54.083 | 0.93893 | 1.706% | 55.027 | 0.5999% / 1.348% | 5% | 2.8026× | +64.32% | model |
| 256† | 18.69 | 4.2236 | 18.43% | 22.921 | 0.4375% / 0.6497% | 54.03 | 4.2234 | 7.25% | 58.252 | 0.5999% / 1.268% | 5% | 2.5414× | +60.65% | model |
| 512† | 18.649 | 33.684 | 64.36% | 52.334 | 0.4375% / 0.6307% | 54.01 | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | 5% | 1.6759× | +40.33% | model |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Head native · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head core · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head output · all | 128, 256, 512 | 0.8617 | 0.8608 to 0.8626 |
| Head total · all | 128, 256, 512 | 0.2357 | 0.2353 to 0.2361 |
| Standard native · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard core · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard output · all | 128, 256, 512 | 0.8608 | 0.8605 to 0.8613 |
| Standard total · all | 128, 256, 512 | 0.1121 | 0.1120 to 0.1124 |

### NS 3D span ‡ · Median and worst · optimistic

Span R112 80/20 versus Spectral 80/120. The common return first costs more than the entire model computation at $n=512$.

![NS 3D span ‡ · Median and worst · optimistic](figures/hard-span-strict-fallback.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 12.299 | 0.94216 | 7.116% | 13.239 | 0.4932% / 0.8715% | 54.083 | 0.93893 | 1.706% | 55.027 | 0.5999% / 1.348% | 5% | — | — | model only |
| 256† | 12.284 | 4.2189 | 25.57% | 16.499 | 0.4997% / 0.8924% | 54.03 | 4.2234 | 7.25% | 58.252 | 0.5999% / 1.268% | 5% | — | — | model only |
| 512† | 12.279 | 33.672 | 73.27% | 45.955 | 0.4949% / 0.8777% | 54.01 | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span native · all | 128, 256, 512 | -0.0004 | -0.0016 to 0.0008 |
| Span core · all | 128, 256, 512 | -0.0004 | -0.0016 to 0.0008 |
| Span output · all | 128, 256, 512 | 0.8599 | 0.8596 to 0.8616 |
| Span total · all | 128, 256, 512 | 0.2992 | 0.2985 to 0.3001 |
| Standard native · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard core · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard output · all | 128, 256, 512 | 0.8608 | 0.8605 to 0.8613 |
| Standard total · all | 128, 256, 512 | 0.1121 | 0.1120 to 0.1124 |

## Vlasov–Poisson 4D · Landau

Job [8494253](runs/landauq_1/archive/output/result.json) uses side 80 for the common grid and side 128 for selection. The spectral Strang reference uses side 128 and 1024 nominal steps. All 2 positive times through $T=16$ count. At $n=288$ the two sample sides are 32, 16, covering 0.01619% of the nodes.

### Selections and attempted replacements

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | Median | 30 | cell0043 | Bank R16 80/256 | parameters | 96 | 20.658 | 0.8813% / 0.9756% | 21.48 | 0.8818% / 0.9304% | blind | pass |
| Model | Median and worst | 26 | cell0043 | Bank R16 80/256 | parameters | 96 | 20.658 | 0.8813% / 0.9756% | 21.48 | 0.8818% / 0.9304% | blind | pass |
| Standard | Median | 40 | cell0097 | Spectral Strang 44/56 | 44 | — | 39.31 | 0.8642% / 0.9634% | 39.342 | 0.8418% / 0.918% | blind | pass |
| Standard | Median and worst | 40 | cell0097 | Spectral Strang 44/56 | 44 | — | 39.31 | 0.8642% / 0.9634% | 39.342 | 0.8418% / 0.918% | blind | pass |

### Where the shifted sample changed the score most

For each evaluated setting, this shows the largest shifted minus aligned median across the tested sizes. The combined error takes the worse sample within each case before aggregating.

| Dev ID | Setting | n | Aligned median | Shifted median | Combined median / worst |
| --- | --- | --- | --- | --- | --- |
| cell0043 | Bank R16 80/256 | 64 | 0.4928% | 1.078% | 1.078% / 1.087% |
| cell0097 | Spectral Strang 44/56 | 160† | 0.8371% | 0.8659% | 0.8659% / 0.9151% |

![Vlasov–Poisson 4D · Landau · blind fixed-size returns](figures/landau-snapshots.png)

### Landau · Median · blind

Bank R16 80/256 versus Spectral Strang 44/56. The common return first costs more than the entire model computation at $n=192$.

![Landau · Median · blind](figures/landau-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 21.412 | 0.86511 | 3.883% | 22.278 | 0.4928% / 0.5734% | 39.308 | 0.84817 | 2.112% | 40.16 | 0.8371% / 0.9129% | 5% | 1.8027× | +44.53% | model |
| 64 | 21.553 | 1.5857 | 6.854% | 23.135 | 1.078% / 1.087% | 39.326 | 1.5785 | 3.86% | 40.896 | 0.8638% / 0.9129% | 5.135% | — | — | standard only |
| 96 | 21.464 | 4.2237 | 16.45% | 25.684 | 0.968% / 0.9823% | 39.363 | 4.2382 | 9.721% | 43.597 | 0.8589% / 0.9129% | 5% | 1.6975× | +41.09% | model |
| 128† | 21.48 | 10.131 | 32.05% | 31.611 | 0.8818% / 0.9304% | 39.342 | 10.195 | 20.58% | 49.541 | 0.8418% / 0.918% | 5% | 1.5672× | +36.19% | model |
| 160† | 21.52 | 21.458 | 49.93% | 42.973 | 1.038% / 1.057% | 39.351 | 21.671 | 35.51% | 61.02 | 0.8659% / 0.9151% | 5% | — | — | standard only |
| 192† | 21.417 | 35.269 | 62.2% | 56.7 | 0.7609% / 0.828% | 39.388 | 35.221 | 47.21% | 74.606 | 0.8429% / 0.9191% | 5% | 1.3158× | +24% | model |
| 224† | 21.355 | 53.768 | 71.56% | 75.141 | 0.9276% / 0.9686% | 39.439 | 53.727 | 57.69% | 93.129 | 0.8425% / 0.9174% | 5% | 1.2394× | +19.32% | model |
| 256† | 21.657 | 75.718 | 77.76% | 97.369 | 1.02% / 1.043% | 39.351 | 75.572 | 65.77% | 114.91 | 0.8623% / 0.9157% | 5% | — | — | standard only |
| 288† | 21.33 | 127.63 | 85.58% | 149.13 | 1.063% / 1.074% | 39.343 | 128.4 | 76.6% | 167.63 | 0.865% / 0.9142% | 5% | — | — | standard only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · below 192 | 32, 64, 96, 128, 160 | 0.0005 | -0.0009 to 0.0013 |
| Bank core · below 192 | 32, 64, 96, 128, 160 | 0.0005 | -0.0009 to 0.0013 |
| Bank output · below 192 | 32, 64, 96, 128, 160 | 0.4971 | 0.4957 to 0.4985 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.0911 | 0.0901 to 0.0919 |
| Bank native · 192 and up | 192, 224, 256, 288 | 0.0006 | -0.0031 to 0.0032 |
| Bank core · 192 and up | 192, 224, 256, 288 | 0.0006 | -0.0031 to 0.0032 |
| Bank output · 192 and up | 192, 224, 256, 288 | 0.7728 | 0.7703 to 0.7747 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.5797 | 0.5788 to 0.5805 |
| Standard native · below 192 | 32, 64, 96, 128, 160 | 0.0002 | -0.0000 to 0.0003 |
| Standard core · below 192 | 32, 64, 96, 128, 160 | 0.0002 | 0.0000 to 0.0003 |
| Standard output · below 192 | 32, 64, 96, 128, 160 | 0.5017 | 0.5007 to 0.5022 |
| Standard total · below 192 | 32, 64, 96, 128, 160 | 0.0572 | 0.0570 to 0.0573 |
| Standard native · 192 and up | 192, 224, 256, 288 | -0.0011 | -0.0016 to 0.0000 |
| Standard core · 192 and up | 192, 224, 256, 288 | -0.0010 | -0.0014 to 0.0000 |
| Standard output · 192 and up | 192, 224, 256, 288 | 0.7765 | 0.7715 to 0.7787 |
| Standard total · 192 and up | 192, 224, 256, 288 | 0.4832 | 0.4799 to 0.4854 |

### Landau · Median and worst · blind

Bank R16 80/256 versus Spectral Strang 44/56. The common return first costs more than the entire model computation at $n=192$.

![Landau · Median and worst · blind](figures/landau-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 21.412 | 0.86511 | 3.883% | 22.278 | 0.4928% / 0.5734% | 39.308 | 0.84817 | 2.112% | 40.16 | 0.8371% / 0.9129% | 5% | 1.8027× | +44.53% | model |
| 64 | 21.553 | 1.5857 | 6.854% | 23.135 | 1.078% / 1.087% | 39.326 | 1.5785 | 3.86% | 40.896 | 0.8638% / 0.9129% | 5.135% | — | — | standard only |
| 96 | 21.464 | 4.2237 | 16.45% | 25.684 | 0.968% / 0.9823% | 39.363 | 4.2382 | 9.721% | 43.597 | 0.8589% / 0.9129% | 5% | 1.6975× | +41.09% | model |
| 128† | 21.48 | 10.131 | 32.05% | 31.611 | 0.8818% / 0.9304% | 39.342 | 10.195 | 20.58% | 49.541 | 0.8418% / 0.918% | 5% | 1.5672× | +36.19% | model |
| 160† | 21.52 | 21.458 | 49.93% | 42.973 | 1.038% / 1.057% | 39.351 | 21.671 | 35.51% | 61.02 | 0.8659% / 0.9151% | 5% | — | — | standard only |
| 192† | 21.417 | 35.269 | 62.2% | 56.7 | 0.7609% / 0.828% | 39.388 | 35.221 | 47.21% | 74.606 | 0.8429% / 0.9191% | 5% | 1.3158× | +24% | model |
| 224† | 21.355 | 53.768 | 71.56% | 75.141 | 0.9276% / 0.9686% | 39.439 | 53.727 | 57.69% | 93.129 | 0.8425% / 0.9174% | 5% | 1.2394× | +19.32% | model |
| 256† | 21.657 | 75.718 | 77.76% | 97.369 | 1.02% / 1.043% | 39.351 | 75.572 | 65.77% | 114.91 | 0.8623% / 0.9157% | 5% | — | — | standard only |
| 288† | 21.33 | 127.63 | 85.58% | 149.13 | 1.063% / 1.074% | 39.343 | 128.4 | 76.6% | 167.63 | 0.865% / 0.9142% | 5% | — | — | standard only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · below 192 | 32, 64, 96, 128, 160 | 0.0005 | -0.0009 to 0.0013 |
| Bank core · below 192 | 32, 64, 96, 128, 160 | 0.0005 | -0.0009 to 0.0013 |
| Bank output · below 192 | 32, 64, 96, 128, 160 | 0.4971 | 0.4957 to 0.4985 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.0911 | 0.0901 to 0.0919 |
| Bank native · 192 and up | 192, 224, 256, 288 | 0.0006 | -0.0031 to 0.0032 |
| Bank core · 192 and up | 192, 224, 256, 288 | 0.0006 | -0.0031 to 0.0032 |
| Bank output · 192 and up | 192, 224, 256, 288 | 0.7728 | 0.7703 to 0.7747 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.5797 | 0.5788 to 0.5805 |
| Standard native · below 192 | 32, 64, 96, 128, 160 | 0.0002 | -0.0000 to 0.0003 |
| Standard core · below 192 | 32, 64, 96, 128, 160 | 0.0002 | 0.0000 to 0.0003 |
| Standard output · below 192 | 32, 64, 96, 128, 160 | 0.5017 | 0.5007 to 0.5022 |
| Standard total · below 192 | 32, 64, 96, 128, 160 | 0.0572 | 0.0570 to 0.0573 |
| Standard native · 192 and up | 192, 224, 256, 288 | -0.0011 | -0.0016 to 0.0000 |
| Standard core · 192 and up | 192, 224, 256, 288 | -0.0010 | -0.0014 to 0.0000 |
| Standard output · 192 and up | 192, 224, 256, 288 | 0.7765 | 0.7715 to 0.7787 |
| Standard total · 192 and up | 192, 224, 256, 288 | 0.4832 | 0.4799 to 0.4854 |

## Vlasov–Poisson 4D · two-stream

Job [8494255](runs/streamq_1/archive/output/result.json) uses side 80 for the common grid and side 128 for selection. The spectral Strang reference uses side 128 and 1024 nominal steps. All 2 positive times through $T=16$ count. At $n=288$ the two sample sides are 32, 16, covering 0.01619% of the nodes.

### Selections and attempted replacements

| Side | Rule | Dev passes | ID | Setting | Input n | Quadrature | Dev ms | Dev median / worst | Evaluation ms | Evaluation median / worst | Use | Evaluation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | Median | 28 | cell0047 | Bank R16 32/128 | parameters | 96 | 14.623 | 0.8451% / 0.9706% | 15.111 | 0.7714% / 0.8969% | blind | pass |
| Model | Median and worst | 25 | cell0047 | Bank R16 32/128 | parameters | 96 | 14.623 | 0.8451% / 0.9706% | 15.111 | 0.7714% / 0.8969% | blind | pass |
| Standard | Median | 29 | cell0104 | Spectral Strang 32/88 | 32 | — | 20.818 | 0.9115% / 1.064% | 20.767 | 0.822% / 0.9776% | blind | pass |
| Standard | Median and worst | 28 | cell0105 | Spectral Strang 32/96 | 32 | — | 22.483 | 0.8274% / 0.9827% | 22.479 | 0.736% / 0.895% | blind | pass |

### Where the shifted sample changed the score most

For each evaluated setting, this shows the largest shifted minus aligned median across the tested sizes. The combined error takes the worse sample within each case before aggregating.

| Dev ID | Setting | n | Aligned median | Shifted median | Combined median / worst |
| --- | --- | --- | --- | --- | --- |
| cell0047 | Bank R16 32/128 | 96 | 0.7714% | 0.7903% | 0.7903% / 0.9202% |
| cell0104 | Spectral Strang 32/88 | 64 | 0.6741% | 0.9498% | 0.9498% / 1.179% |
| cell0105 | Spectral Strang 32/96 | 64 | 0.5655% | 0.8759% | 0.8759% / 1.111% |

![Vlasov–Poisson 4D · two-stream · blind fixed-size returns](figures/stream-snapshots.png)

### Two-stream · Median · blind

Bank R16 32/128 versus Spectral Strang 32/88. The common return first costs more than the entire model computation at $n=160$.

![Two-stream · Median · blind](figures/stream-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 15.048 | 0.85745 | 5.39% | 15.907 | 0.7714% / 0.8969% | 20.774 | 0.85795 | 3.966% | 21.63 | 0.6741% / 0.7303% | 5.419% | 1.3598× | +26.46% | model |
| 64 | 14.868 | 1.5673 | 9.536% | 16.436 | 0.7737% / 0.9499% | 20.878 | 1.576 | 7.019% | 22.453 | 0.9498% / 1.179% | 5% | 1.366× | +26.8% | model |
| 96 | 14.97 | 4.257 | 22.15% | 19.221 | 0.7903% / 0.9202% | 20.743 | 4.2507 | 17.01% | 24.993 | 0.8904% / 1.088% | 6.577% | 1.3003× | +23.09% | model |
| 128† | 15.111 | 10.26 | 40.44% | 25.372 | 0.7714% / 0.8969% | 20.767 | 10.26 | 33.06% | 31.031 | 0.822% / 0.9776% | 7.04% | 1.2231× | +18.24% | model |
| 160† | 15.083 | 21.739 | 59.03% | 36.828 | 0.7714% / 0.9042% | 20.864 | 21.744 | 51.02% | 42.619 | 0.9263% / 1.142% | 5% | 1.1572× | +13.59% | model |
| 192† | 15.003 | 35.351 | 70.19% | 50.363 | 0.7714% / 0.8969% | 20.88 | 35.359 | 62.86% | 56.246 | 0.7506% / 0.8612% | 5% | 1.1168× | +10.46% | model |
| 224† | 14.982 | 53.925 | 78.16% | 68.989 | 0.7714% / 0.8969% | 20.855 | 53.896 | 72.09% | 74.761 | 0.8519% / 1.025% | 5% | 1.0837× | +7.721% | model |
| 256† | 15.064 | 75.908 | 83.52% | 90.882 | 0.7714% / 0.8969% | 20.888 | 75.932 | 78.44% | 96.797 | 0.9138% / 1.123% | 5% | 1.0651× | +6.111% | model |
| 288† | 14.979 | 127.87 | 89.63% | 142.67 | 0.7714% / 0.9353% | 20.848 | 128.14 | 86.01% | 148.98 | 0.9423% / 1.167% | 5% | 1.0442× | +4.236% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · below 192 | 32, 64, 96, 128, 160 | 0.0008 | -0.0000 to 0.0015 |
| Bank core · below 192 | 32, 64, 96, 128, 160 | 0.0009 | -0.0000 to 0.0014 |
| Bank output · below 192 | 32, 64, 96, 128, 160 | 0.5012 | 0.5008 to 0.5013 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.1185 | 0.1173 to 0.1194 |
| Bank native · 192 and up | 192, 224, 256, 288 | 0.0001 | -0.0058 to 0.0048 |
| Bank core · 192 and up | 192, 224, 256, 288 | 0.0002 | -0.0052 to 0.0046 |
| Bank output · 192 and up | 192, 224, 256, 288 | 0.7725 | 0.7702 to 0.7747 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.6240 | 0.6216 to 0.6272 |
| Standard native · below 192 | 32, 64, 96, 128, 160 | 0.0002 | -0.0002 to 0.0009 |
| Standard core · below 192 | 32, 64, 96, 128, 160 | 0.0002 | -0.0003 to 0.0007 |
| Standard output · below 192 | 32, 64, 96, 128, 160 | 0.5009 | 0.5005 to 0.5010 |
| Standard total · below 192 | 32, 64, 96, 128, 160 | 0.0940 | 0.0937 to 0.0945 |
| Standard native · 192 and up | 192, 224, 256, 288 | -0.0008 | -0.0018 to 0.0016 |
| Standard core · 192 and up | 192, 224, 256, 288 | -0.0005 | -0.0017 to 0.0018 |
| Standard output · 192 and up | 192, 224, 256, 288 | 0.7736 | 0.7726 to 0.7768 |
| Standard total · 192 and up | 192, 224, 256, 288 | 0.5834 | 0.5819 to 0.5868 |

### Two-stream · Median and worst · blind

Bank R16 32/128 versus Spectral Strang 32/96. The common return first costs more than the entire model computation at $n=160$.

![Two-stream · Median and worst · blind](figures/stream-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 15.048 | 0.85745 | 5.39% | 15.907 | 0.7714% / 0.8969% | 22.535 | 0.86406 | 3.693% | 23.396 | 0.5655% / 0.614% | 5.419% | 1.4708× | +32.01% | model |
| 64 | 14.868 | 1.5673 | 9.536% | 16.436 | 0.7737% / 0.9499% | 22.491 | 1.5717 | 6.534% | 24.056 | 0.8759% / 1.111% | 5% | — | — | model only |
| 96 | 14.97 | 4.257 | 22.15% | 19.221 | 0.7903% / 0.9202% | 22.539 | 4.252 | 15.87% | 26.795 | 0.8108% / 1.013% | 6.577% | — | — | model only |
| 128† | 15.111 | 10.26 | 40.44% | 25.372 | 0.7714% / 0.8969% | 22.479 | 10.263 | 31.35% | 32.741 | 0.736% / 0.895% | 7.04% | 1.2905× | +22.51% | model |
| 160† | 15.083 | 21.739 | 59.03% | 36.828 | 0.7714% / 0.9042% | 22.446 | 21.75 | 49.2% | 44.204 | 0.8506% / 1.072% | 5% | — | — | model only |
| 192† | 15.003 | 35.351 | 70.19% | 50.363 | 0.7714% / 0.8969% | 22.486 | 35.347 | 61.13% | 57.822 | 0.6555% / 0.7664% | 5% | 1.1481× | +12.9% | model |
| 224† | 14.982 | 53.925 | 78.16% | 68.989 | 0.7714% / 0.8969% | 22.518 | 53.954 | 70.54% | 76.483 | 0.7692% / 0.9468% | 5% | 1.1086× | +9.798% | model |
| 256† | 15.064 | 75.908 | 83.52% | 90.882 | 0.7714% / 0.8969% | 22.513 | 75.984 | 77.13% | 98.509 | 0.8369% / 1.051% | 5% | — | — | model only |
| 288† | 14.979 | 127.87 | 89.63% | 142.67 | 0.7714% / 0.9353% | 22.491 | 128.06 | 85.06% | 150.56 | 0.8678% / 1.099% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · below 192 | 32, 64, 96, 128, 160 | 0.0008 | -0.0000 to 0.0015 |
| Bank core · below 192 | 32, 64, 96, 128, 160 | 0.0009 | -0.0000 to 0.0014 |
| Bank output · below 192 | 32, 64, 96, 128, 160 | 0.5012 | 0.5008 to 0.5013 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.1185 | 0.1173 to 0.1194 |
| Bank native · 192 and up | 192, 224, 256, 288 | 0.0001 | -0.0058 to 0.0048 |
| Bank core · 192 and up | 192, 224, 256, 288 | 0.0002 | -0.0052 to 0.0046 |
| Bank output · 192 and up | 192, 224, 256, 288 | 0.7725 | 0.7702 to 0.7747 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.6240 | 0.6216 to 0.6272 |
| Standard native · below 192 | 32, 64, 96, 128, 160 | -0.0005 | -0.0008 to 0.0001 |
| Standard core · below 192 | 32, 64, 96, 128, 160 | -0.0005 | -0.0008 to 0.0001 |
| Standard output · below 192 | 32, 64, 96, 128, 160 | 0.5000 | 0.4998 to 0.5002 |
| Standard total · below 192 | 32, 64, 96, 128, 160 | 0.0883 | 0.0881 to 0.0887 |
| Standard native · 192 and up | 192, 224, 256, 288 | 0.0000 | -0.0027 to 0.0020 |
| Standard core · 192 and up | 192, 224, 256, 288 | 0.0001 | -0.0025 to 0.0025 |
| Standard output · 192 and up | 192, 224, 256, 288 | 0.7735 | 0.7723 to 0.7738 |
| Standard total · 192 and up | 192, 224, 256, 288 | 0.5730 | 0.5714 to 0.5738 |

## Historical native and fixed-schedule measurements

These historical runs use the original aligned references, steps and cases. They are separate from the blind comparison. The original reference sides and step counts are in [the plan](plan.json). Projected memory stops are estimates. The previous full direct ladders and paired tiling experiment remain at Git revision `09381df4f3`. Its rankings and Landau claims above the old reference are superseded.

| Family | Returned n | Largest native n meeting the original median target | Next n | Output alone GB | Stop |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D | 32768† | CC 16384†, UB 16384† | 65536 | 206.16 | projected memory |
| Burgers 3D | 1024† | CC 512†, UB 512† | — | — | end of ladder |
| Navier–Stokes 2D · vortex pair | 32768† | Spectral 8192†, FD-FFT 16384†, FD MG-PCG 2048†, FD CG 1024† | 65536 | 412.32 | projected memory |
| Navier–Stokes 2D · double shear | 32768† | Spectral 8192†, Strip 16384†, FD-FFT 16384†, FD MG-PCG 2048†, FD CG 1024 | 65536 | 412.32 | projected memory |
| Navier–Stokes 3D · family B | 512† | Spectral 256†, FD-FFT 512†, FD MG-PCG —, FD CG — | 1024 | 154.62 | projected memory |
| Vlasov–Poisson 4D · Landau | 288† | Spectral Strang 192†, Centered Strang 192† | 320 | 167.77 | projected memory |
| Vlasov–Poisson 4D · two-stream | 288† | Spectral Strang 192†, Centered Strang 192† | 320 | 167.77 | projected memory |

Job 8490465 (landau_1) is excluded in full. At $n=256$ the coarse Strang transfer logged repeated requests for 68.72 GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.

Job 8490466 (stream_1) is excluded in full. At $n=256$ the coarse Strang transfer logged repeated requests for 68.72 GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.

| Attempt | Job | State | GPU seconds | Use | Commit | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [b2_1](runs/b2_1/verified.json) | 8490464 | COMPLETED | 4557 | used | [6ff3d6b360](runs/b2_1/archive/MANIFEST.sha256) | [logs](runs/b2_1/archive/logs) |
| [b3_1](runs/b3_1/verified.json) | 8490460 | COMPLETED | 10167 | used | [6ff3d6b360](runs/b3_1/archive/MANIFEST.sha256) | [logs](runs/b3_1/archive/logs) |
| [b3x_1](runs/b3x_1/verified.json) | 8490761 | COMPLETED | 9716 | used | [98517f4b94](runs/b3x_1/archive/MANIFEST.sha256) | [logs](runs/b3x_1/archive/logs) |
| [easy_1](runs/easy_1/verified.json) | 8490462 | COMPLETED | 1456 | used | [6ff3d6b360](runs/easy_1/archive/MANIFEST.sha256) | [logs](runs/easy_1/archive/logs) |
| [easyx_1](runs/easyx_1/verified.json) | 8490624 | COMPLETED | 1400 | used | [e7b5c82d5d](runs/easyx_1/archive/MANIFEST.sha256) | [logs](runs/easyx_1/archive/logs) |
| [hard_1](runs/hard_1/verified.json) | 8490461 | COMPLETED | 5026 | used | [6ff3d6b360](runs/hard_1/archive/MANIFEST.sha256) | [logs](runs/hard_1/archive/logs) |
| [landau_1](runs/landau_1/verified.json) | 8490465 | COMPLETED | 1135 | A1 | [6ff3d6b360](runs/landau_1/archive/MANIFEST.sha256) | [logs](runs/landau_1/archive/logs) |
| [landau_2](runs/landau_2/verified.json) | 8490501 | COMPLETED | 977 | used | [d8f6f71dd4](runs/landau_2/archive/MANIFEST.sha256) | [logs](runs/landau_2/archive/logs) |
| [shear_1](runs/shear_1/verified.json) | 8490463 | COMPLETED | 1430 | used | [6ff3d6b360](runs/shear_1/archive/MANIFEST.sha256) | [logs](runs/shear_1/archive/logs) |
| [shearx_1](runs/shearx_1/verified.json) | 8490625 | COMPLETED | 2032 | used | [e7b5c82d5d](runs/shearx_1/archive/MANIFEST.sha256) | [logs](runs/shearx_1/archive/logs) |
| [stream_1](runs/stream_1/verified.json) | 8490466 | COMPLETED | 1506 | A1 | [6ff3d6b360](runs/stream_1/archive/MANIFEST.sha256) | [logs](runs/stream_1/archive/logs) |
| [stream_2](runs/stream_2/verified.json) | 8490566 | COMPLETED | 1462 | used | [922d6dc894](runs/stream_2/archive/MANIFEST.sha256) | [logs](runs/stream_2/archive/logs) |
| [b2s_1](runs/b2s_1/verified.json) | 8491876 | COMPLETED | 4386 | used | [c7190f9938](runs/b2s_1/archive/MANIFEST.sha256) | [logs](runs/b2s_1/archive/logs) |
| [b3s_1](runs/b3s_1/verified.json) | 8491874 | COMPLETED | 20703 | used | [c7190f9938](runs/b3s_1/archive/MANIFEST.sha256) | [logs](runs/b3s_1/archive/logs) |
| [easys_1](runs/easys_1/verified.json) | 8491878 | COMPLETED | 1024 | used | [c7190f9938](runs/easys_1/archive/MANIFEST.sha256) | [logs](runs/easys_1/archive/logs) |
| [hards_1](runs/hards_1/verified.json) | 8491875 | COMPLETED | 4728 | used | [c7190f9938](runs/hards_1/archive/MANIFEST.sha256) | [logs](runs/hards_1/archive/logs) |
| [landaus_1](runs/landaus_1/verified.json) | 8491880 | COMPLETED | 792 | used | [c7190f9938](runs/landaus_1/archive/MANIFEST.sha256) | [logs](runs/landaus_1/archive/logs) |
| [shears_1](runs/shears_1/verified.json) | 8491877 | COMPLETED | 1863 | used | [c7190f9938](runs/shears_1/archive/MANIFEST.sha256) | [logs](runs/shears_1/archive/logs) |
| [streams_1](runs/streams_1/verified.json) | 8491879 | COMPLETED | 913 | used | [c7190f9938](runs/streams_1/archive/MANIFEST.sha256) | [logs](runs/streams_1/archive/logs) |
| [cal_1](runs/cal_1/verified.json) | 8491904 | COMPLETED | 112 | used | [3532ab199d](runs/cal_1/archive/MANIFEST.sha256) | [logs](runs/cal_1/archive/logs) |
| [landauz_1](runs/landauz_1/verified.json) | 8492404 | COMPLETED | 307 | used | [452fab9121](runs/landauz_1/archive/MANIFEST.sha256) | [logs](runs/landauz_1/archive/logs) |
| [shearz_1](runs/shearz_1/verified.json) | 8492407 | COMPLETED | 462 | used | [452fab9121](runs/shearz_1/archive/MANIFEST.sha256) | [logs](runs/shearz_1/archive/logs) |

| Attempt | Admitted | Rejected | Samples | Double replay maximum | Local maximum | Swap minimum | Shift minimum | Affinity warnings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b2_1 | 116 | 0 | 274 | 8.42e-15 | 1.39e-17 | 0.492 | 0.312 | 0 |
| b3_1 | 60 | 0 | 138 | 2.74e-15 | 4.16e-17 | 0.512 | 0.287 | 0 |
| b3x_1 | 39 | 0 | 171 | 3.25e-15 | 4.16e-17 | 0.434 | 0.287 | 0 |
| easy_1 | 180 | 0 | 437 | 6.38e-16 | 2.78e-17 | 0.847 | 0.163 | 0 |
| easyx_1 | 105 | 0 | 240 | 5.24e-16 | 2.78e-17 | 0.847 | 0.163 | 0 |
| hard_1 | 81 | 50 | 180 | 6.78e-15 | 5.55e-17 | 1.18 | 0.502 | 0 |
| landau_2 | 81 | 12 | 197 | 1.19e-14 | 1.39e-17 | 0.0335 | 1.35 | 0 |
| shear_1 | 198 | 2 | 470 | 8.77e-16 | 2.78e-17 | 0.235 | 0.043 | 0 |
| shearx_1 | 156 | 4 | 348 | 5.67e-16 | 2.78e-17 | 0.278 | 0.043 | 0 |
| stream_2 | 95 | 12 | 231 | 8.76e-15 | 5.55e-17 | 0.0107 | 7.35 | 0 |
| b2s_1 | 205 | 0 | 472 | 1.26e-14 | 2.22e-16 | 0.04 | 0.0134 | 0 |
| b3s_1 | 143 | 0 | 314 | 2.59e-15 | 1.11e-16 | 0.444 | 0.0355 | 0 |
| easys_1 | 343 | 1 | 774 | 1.89e-15 | 3.33e-16 | 0.251 | 0.00131 | 0 |
| hards_1 | 233 | 82 | 510 | 2.91e-14 | 2.22e-16 | 0.575 | 0.0767 | 0 |
| landaus_1 | 116 | 84 | 272 | 5.06e-12 | 3.33e-16 | 0.000448 | 6.68e-06 | 0 |
| shears_1 | 394 | 1 | 907 | 3.23e-14 | 5.55e-17 | 0.272 | 0.000868 | 0 |
| streams_1 | 147 | 56 | 332 | 1.19e-12 | 1.67e-16 | 0.0189 | 0.779 | 0 |
| cal_1 | 14 | 0 | 42 | 7.96e-16 | 2.17e-19 | 1.2 | 0.167 | 0 |
| landauz_1 | 36 | 58 | 75 | 1.15e-12 | 2.22e-16 | 0.000448 | 6.68e-06 | 0 |
| shearz_1 | 119 | 1 | 242 | 1.31e-14 | 5.55e-17 | 0.271 | 0.000805 | 0 |

### Burgers 2D

#### Native grid

![Burgers 2D historical native](figures/b2-native.png)

![Burgers 2D historical native snapshots](figures/b2-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 65,536 | CC | 256 | 27 | newton 2.04, bicgstab 7.7 | 26.165 | 0.2701% | 0.333% | 0 | 0 | met |
| 512 | 262,144 | CC | 512 | 27 | newton 2.04, bicgstab 7.63 | 36.391 | 0.2701% | 0.332% | 0 | 0 | met |
| 512 | 262,144 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 110.18 | 0.5291% | 1.597% | 1 | 1 | met |
| 1024 | 1,048,576 | CC | 1024 | 27 | newton 2.04, bicgstab 7.63 | 75.635 | 0.2701% | 0.3317% | 0 | 0 | met |
| 1024 | 1,048,576 | UB | 1024 | 100 | newton 2.01, bicgstab 6.26 | 229.82 | 0.4388% | 1.075% | 1 | 0 | met |
| 2048† | 4,194,304 | CC | 2048 | 27 | newton 2.04, bicgstab 7.63 | 265.41 | 0.2701% | 0.3317% | 0 | 0 | met |
| 2048† | 4,194,304 | UB | 2048 | 100 | newton 2.01, bicgstab 6.26 | 809.64 | 0.4102% | 0.8515% | 0 | 0 | met |
| 4096† | 16,777,216 | CC | 4096 | 27 | newton 2.04, bicgstab 7.59 | 1128 | 0.2701% | 0.3316% | 0 | 0 | met |
| 4096† | 16,777,216 | UB | 4096 | 100 | newton 2.01, bicgstab 6.26 | 3422.3 | 0.4004% | 0.7448% | 0 | 0 | met |
| 8192† | 67,108,864 | CC | 8192 | 27 | newton 2.04, bicgstab 7.59 | 4692.8 | 0.2701% | 0.3316% | 0 | 0 | met |
| 8192† | 67,108,864 | UB | 8192 | 100 | newton 2.01, bicgstab 6.26 | 14211 | 0.3968% | 0.6936% | 0 | 0 | met |
| 16384† | 268,435,456 | CC | 16384 | 27 | newton 2.04, bicgstab 7.59 | 20882 | 0.2701% | 0.3316% | 0 | 0 | met |
| 16384† | 268,435,456 | UB | 16384 | 100 | newton 2.01, bicgstab 6.25 | 62946 | 0.3953% | 0.6687% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| CC all | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8365 | 0.8341 to 0.8437 |
| UB all | 512, 1024, 2048, 4096, 8192, 16384 | 0.9389 | 0.9363 to 0.9465 |

#### Earlier step count

![Burgers 2D historical continuity](figures/b2-continuity.png)

![Burgers 2D historical continuity snapshots](figures/b2-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 65,536 | CC | 256 | 27 | newton 2.04, bicgstab 7.7 | 26.165 | 0.2701% | 0.333% | 0 | 0 | met |
| 256 | 65,536 | UB | 256 | 25 | newton 2.08, bicgstab 9.4 | 28.936 | 1.668% | 3.845% | 2 | 0 | above |
| 512 | 262,144 | CC | 512 | 27 | newton 2.04, bicgstab 7.63 | 36.391 | 0.2701% | 0.332% | 0 | 0 | met |
| 512 | 262,144 | UB | 512 | 25 | newton 2.08, bicgstab 9.48 | 40.403 | 1.566% | 3.075% | 2 | 0 | above |
| 1024 | 1,048,576 | CC | 1024 | 27 | newton 2.04, bicgstab 7.63 | 75.635 | 0.2701% | 0.3317% | 0 | 0 | met |
| 1024 | 1,048,576 | UB | 1024 | 25 | newton 2.08, bicgstab 9.56 | 85.818 | 1.532% | 2.703% | 2 | 0 | above |
| 2048† | 4,194,304 | CC | 2048 | 27 | newton 2.04, bicgstab 7.63 | 265.41 | 0.2701% | 0.3317% | 0 | 0 | met |
| 2048† | 4,194,304 | UB | 2048 | 25 | newton 2.08, bicgstab 9.56 | 306.09 | 1.519% | 2.523% | 2 | 0 | above |
| 4096† | 16,777,216 | CC | 4096 | 27 | newton 2.04, bicgstab 7.59 | 1128 | 0.2701% | 0.3316% | 0 | 0 | met |
| 4096† | 16,777,216 | UB | 4096 | 25 | newton 2.08, bicgstab 9.52 | 1299.1 | 1.514% | 2.435% | 2 | 0 | above |
| 8192† | 67,108,864 | CC | 8192 | 27 | newton 2.04, bicgstab 7.59 | 4692.8 | 0.2701% | 0.3316% | 0 | 0 | met |
| 8192† | 67,108,864 | UB | 8192 | 25 | newton 2.08, bicgstab 9.52 | 5401.8 | 1.512% | 2.391% | 2 | 0 | above |
| 16384† | 268,435,456 | CC | 16384 | 27 | newton 2.04, bicgstab 7.59 | 20882 | 0.2701% | 0.3316% | 0 | 0 | met |
| 16384† | 268,435,456 | UB | 16384 | 25 | newton 2.08, bicgstab 9.52 | 24061 | 1.511% | 2.37% | 2 | 0 | above |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| CC all | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8365 | 0.8341 to 0.8437 |
| UB all | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8419 | 0.8375 to 0.8724 |

| Reason | Method | Output n |
| --- | --- | --- |
| source larger than output | UB | 256 |
| no eligible native schedule | UB | 256 |
| native and continuity budget cap | CC | 32768, 65536 |
| native and continuity budget cap | UB | 32768, 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 65536 | 64 | CC | projected memory | dense output 206.2 + initial field 3.38e-05 + coarse fields 0.0002028 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.000676 | 274.89 |
| 65536 | 512 | UB | projected memory | dense output 206.2 + initial field 0.002105 + coarse fields 0.01263 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.04211 | 274.94 |
| 65536 | 65536 | Model | projected memory | dense output 206.2 + initial field 34.36 + tile allowance 3.221 | 243.75 |

### Burgers 3D

These within-job comparisons use the original direct decoder and qualifying native CC runs.

| n | Direct ms | Model median / worst* | CC | CC n | CC ms | CC median / worst* | Direct / CC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 794.75 | 0.4042% / 0.6668% | native | 128 | 105.1 | 0.9724% / 1.122% | 7.56× |
| 256† | 6386.4 | 0.4042% / 0.6668% | native | 256 | 733 | 0.9618% / 1.106% | 8.71× |
| 512† | 50661 | 0.4042% / 0.6668% | native | 512 | 5882 | 0.9592% / 1.102% | 8.61× |

#### Native grid

![Burgers 3D historical native](figures/b3-native.png)

![Burgers 3D historical native snapshots](figures/b3-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 128 | 17 | newton 2.29, bicgstab 7.59 | 105.1 | 0.9724% | 1.122% | 1 | 0 | met |
| 256† | 16,777,216 | CC | 256 | 17 | newton 2.29, bicgstab 7.59 | 733 | 0.9618% | 1.106% | 1 | 0 | met |
| 512† | 134,217,728 | CC | 512 | 17 | newton 2.29, bicgstab 7.59 | 5882 | 0.9592% | 1.102% | 1 | 0 | met |
| 512† | 134,217,728 | UB | 512 | 50 | newton 2, bicgstab 6.54 | 14821 | 0.9108% | 1.01% | 1 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| CC all | 128, 256, 512 | 0.9678 | 0.9670 to 0.9700 |
| UB all | — | — | too few sizes |

#### Earlier step count

![Burgers 3D historical continuity](figures/b3-continuity.png)

![Burgers 3D historical continuity snapshots](figures/b3-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 128 | 27 | newton 2, bicgstab 6.63 | 144.69 | 0.3429% | 0.3912% | 0 | 0 | met |
| 128 | 2,097,152 | UB | 128 | 25 | newton 2.16, bicgstab 7.52 | 154.93 | 1.769% | 1.835% | 3 | 0 | above |
| 256† | 16,777,216 | CC | 256 | 27 | newton 2, bicgstab 6.63 | 1027.7 | 0.3319% | 0.3745% | 0 | 0 | met |
| 256† | 16,777,216 | UB | 256 | 25 | newton 2.16, bicgstab 7.6 | 1112 | 1.755% | 1.974% | 3 | 0 | above |
| 512† | 134,217,728 | CC | 512 | 27 | newton 2, bicgstab 6.63 | 8088.5 | 0.3291% | 0.3704% | 0 | 0 | met |
| 512† | 134,217,728 | UB | 512 | 25 | newton 2.16, bicgstab 7.6 | 8785.4 | 1.78% | 2.062% | 3 | 0 | above |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| CC all | 128, 256, 512 | 0.9675 | 0.9672 to 0.9696 |
| UB all | 128, 256, 512 | 0.9709 | 0.9682 to 0.9736 |

| Reason | Method | Output n |
| --- | --- | --- |
| no eligible coarse source | UB | — |
| no eligible native schedule | UB | 128, 256, 1024 |
| no eligible native schedule | CC | 1024 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1024 | CC, UB | projected memory | dense output 51.69 + initial field 8.615 + solver workspace estimate 172.3 | 232.61 |

### Navier–Stokes 2D · vortex pair

#### Native grid

![Navier–Stokes 2D · vortex pair historical native](figures/easy-native.png)

![Navier–Stokes 2D · vortex pair historical native snapshots](figures/easy-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 65,536 | Spectral | 256 | 10 | direct | 1.8415 | 0.5915% | 2.269% | 1 | 1 | met |
| 256† | 65,536 | FD-FFT | 256 | 10 | pressure 0, viscous 0 | 2.2107 | 0.5862% | 2.044% | 1 | 1 | met |
| 256† | 65,536 | FD MG-PCG | 256 | 10 | pressure 7.1, viscous 5 | 13.855 | 0.5862% | 2.044% | 1 | 1 | met |
| 256† | 65,536 | FD CG | 256 | 10 | pressure 243, viscous 21 | 81.301 | 0.5862% | 2.044% | 1 | 1 | met |
| 512† | 262,144 | Spectral | 512 | 10 | direct | 2.4306 | 0.5915% | 2.269% | 1 | 1 | met |
| 512† | 262,144 | FD-FFT | 512 | 10 | pressure 0, viscous 0 | 2.7089 | 0.5901% | 2.21% | 1 | 1 | met |
| 512† | 262,144 | FD MG-PCG | 512 | 10 | pressure 7.1, viscous 5.9 | 19.787 | 0.5901% | 2.21% | 1 | 1 | met |
| 512† | 262,144 | FD CG | 512 | 10 | pressure 490, viscous 42.5 | 166.15 | 0.5901% | 2.21% | 1 | 1 | met |
| 1024† | 1,048,576 | Spectral | 1024 | 10 | direct | 5.1158 | 0.5915% | 2.269% | 1 | 1 | met |
| 1024† | 1,048,576 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.4259 | 0.5911% | 2.254% | 1 | 1 | met |
| 1024† | 1,048,576 | FD MG-PCG | 1024 | 10 | pressure 7.2, viscous 6 | 37.896 | 0.5911% | 2.254% | 1 | 1 | met |
| 1024† | 1,048,576 | FD CG | 1024 | 10 | pressure 986, viscous 86 | 593.46 | 0.5911% | 2.254% | 1 | 1 | met |
| 2048† | 4,194,304 | Spectral | 2048 | 10 | direct | 16.404 | 0.5915% | 2.269% | 1 | 1 | met |
| 2048† | 4,194,304 | FD-FFT | 2048 | 10 | pressure 0, viscous 0 | 17.504 | 0.5914% | 2.265% | 1 | 1 | met |
| 2048† | 4,194,304 | FD MG-PCG | 2048 | 10 | pressure 7.3, viscous 6 | 104.73 | 0.5914% | 2.265% | 1 | 1 | met |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.371 | 0.5915% | 2.269% | 1 | 1 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.38 | 0.5914% | 2.268% | 1 | 1 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.59 | 0.5915% | 2.269% | 1 | 1 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.65 | 0.5915% | 2.269% | 1 | 1 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | 256, 512, 1024, 2048, 4096, 8192 | 0.7336 | 0.7329 to 0.7336 |
| FD-FFT all | 256, 512, 1024, 2048, 4096, 8192 | 0.7129 | 0.7088 to 0.7194 |
| FD MG-PCG all | 256, 512, 1024, 2048 | 0.4846 | 0.4699 to 0.4875 |
| FD CG all | 256, 512, 1024 | 0.7170 | 0.7164 to 0.7268 |

#### Earlier step count

![Navier–Stokes 2D · vortex pair historical continuity](figures/easy-continuity.png)

![Navier–Stokes 2D · vortex pair historical continuity snapshots](figures/easy-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 65,536 | Spectral | 256 | 640 | direct | 30.236 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 256† | 65,536 | FD-FFT | 256 | 640 | pressure 0, viscous 0 | 53.316 | 0.02922% | 0.02927% | 0 | 0 | met |
| 256† | 65,536 | FD MG-PCG | 256 | 640 | pressure 5, viscous 2 | 432.7 | 0.02922% | 0.02927% | 0 | 0 | met |
| 256† | 65,536 | FD CG | 256 | 640 | pressure 211, viscous 2 | 3967.4 | 0.02922% | 0.02927% | 0 | 0 | met |
| 512† | 262,144 | Spectral | 512 | 640 | direct | 53.269 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 512† | 262,144 | FD-FFT | 512 | 640 | pressure 0, viscous 0 | 84.642 | 0.007278% | 0.007286% | 0 | 0 | met |
| 512† | 262,144 | FD MG-PCG | 512 | 640 | pressure 5.35, viscous 2 | 629.71 | 0.007278% | 0.007287% | 0 | 0 | met |
| 512† | 262,144 | FD CG | 512 | 640 | pressure 426, viscous 2.52 | 7985.5 | 0.007278% | 0.007287% | 0 | 0 | met |
| 1024† | 1,048,576 | Spectral | 1024 | 640 | direct | 185.47 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 1024† | 1,048,576 | FD-FFT | 1024 | 640 | pressure 0, viscous 0 | 250.13 | 0.001795% | 0.001799% | 0 | 0 | met |
| 1024† | 1,048,576 | FD MG-PCG | 1024 | 640 | pressure 5.92, viscous 2 | 1265.6 | 0.001796% | 0.001799% | 0 | 0 | met |
| 1024† | 1,048,576 | FD CG | 1024 | 640 | pressure 861, viscous 4.24 | 28037 | 0.001796% | 0.001799% | 0 | 0 | met |
| 2048† | 4,194,304 | Spectral | 2048 | 640 | direct | 718.11 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 2048† | 4,194,304 | FD-FFT | 2048 | 640 | pressure 0, viscous 0 | 957.03 | 0.0004244% | 0.000436% | 0 | 0 | met |
| 2048† | 4,194,304 | FD MG-PCG | 2048 | 640 | pressure 6, viscous 2 | 3564.9 | 0.0004248% | 0.0004362% | 0 | 0 | met |
| 4096† | 16,777,216 | Spectral | 4096 | 640 | direct | 2808.1 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 640 | pressure 0, viscous 0 | 3708.1 | 9.038e-05% | 0.0001093% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 640 | direct | 11922 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 640 | pressure 0, viscous 0 | 15822 | 6.527e-05% | 9.299e-05% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | 256, 512, 1024, 2048, 4096, 8192 | 0.8890 | 0.8882 to 0.8890 |
| FD-FFT all | 256, 512, 1024, 2048, 4096, 8192 | 0.8480 | 0.8479 to 0.8488 |
| FD MG-PCG all | 256, 512, 1024, 2048 | 0.5067 | 0.5043 to 0.5108 |
| FD CG all | 256, 512, 1024 | 0.7053 | 0.7048 to 0.7055 |

| Reason | Method | Output n |
| --- | --- | --- |
| native and continuity budget cap | CG | 2048, 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | MGPCG | 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | CNAB2 | 16384, 32768, 65536 |
| native and continuity budget cap | FD-FFT | 16384, 32768, 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 32768 | 32768 | Model | projected memory | dense output 103.1 + initial field 17.18 + complex FFT and frame workspaces 85.9 | 206.16 |
| 65536 | 16 | CNAB2 | projected memory | dense output 412.3 + initial field 4.096e-06 + coarse fields 2.458e-05 + scalar-frame transfer scratch 68.72 + solver workspace estimate 6.554e-05 | 481.04 |
| 65536 | 64 | CG, FD-FFT, MGPCG | projected memory | dense output 412.3 + initial field 6.554e-05 + coarse fields 0.0003932 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.001049 | 481.04 |
| 65536 | 65536 | Model | projected memory | dense output 412.3 + initial field 68.72 + complex FFT and frame workspaces 343.6 | 824.63 |

### Navier–Stokes 2D · double shear

#### Native grid

![Navier–Stokes 2D · double shear historical native](figures/shear-native.png)

![Navier–Stokes 2D · double shear historical native snapshots](figures/shear-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 262,144 | Spectral | 512 | 10 | direct | 2.6692 | 0.7784% | 0.9889% | 0 | 0 | met |
| 512 | 262,144 | Strip | 512 | 10 | direct | 1.936 | 0.7784% | 0.9889% | 0 | 0 | met |
| 1024 | 1,048,576 | Spectral | 1024 | 10 | direct | 5.3788 | 0.7942% | 1.003% | 1 | 0 | met |
| 1024 | 1,048,576 | Strip | 1024 | 10 | direct | 2.2995 | 0.7942% | 1.003% | 1 | 0 | met |
| 1024 | 1,048,576 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.3133 | 0.993% | 1.139% | 1 | 0 | met |
| 1024 | 1,048,576 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.189 | 0.993% | 1.139% | 1 | 0 | met |
| 1024 | 1,048,576 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 217.09 | 0.993% | 1.139% | 1 | 0 | met |
| 2048† | 4,194,304 | Spectral | 2048 | 10 | direct | 16.557 | 0.7885% | 1.001% | 1 | 0 | met |
| 2048† | 4,194,304 | Strip | 2048 | 10 | direct | 3.3547 | 0.7885% | 1.001% | 1 | 0 | met |
| 2048† | 4,194,304 | FD-FFT | 2048 | 10 | pressure 0, viscous 0 | 17.34 | 0.8016% | 0.9689% | 0 | 0 | met |
| 2048† | 4,194,304 | FD MG-PCG | 2048 | 10 | pressure 6.8, viscous 4 | 80.151 | 0.8019% | 0.9697% | 0 | 0 | met |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.478 | 0.7884% | 1.001% | 1 | 0 | met |
| 4096† | 16,777,216 | Strip | 4096 | 10 | direct | 9.4351 | 0.7884% | 1.001% | 1 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.463 | 0.7835% | 0.9855% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.45 | 0.7884% | 1.001% | 1 | 0 | met |
| 8192† | 67,108,864 | Strip | 8192 | 10 | direct | 35.087 | 0.7884% | 1.001% | 1 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.44 | 0.7864% | 0.9965% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | 512, 1024, 2048, 4096, 8192 | 0.8360 | 0.8323 to 0.8460 |
| Strip all | 512, 1024, 2048, 4096, 8192 | 0.5198 | 0.5140 to 0.5542 |
| FD-FFT all | 1024, 2048, 4096, 8192 | 0.9408 | 0.9378 to 0.9418 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

#### Earlier step count

![Navier–Stokes 2D · double shear historical continuity](figures/shear-continuity.png)

![Navier–Stokes 2D · double shear historical continuity snapshots](figures/shear-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 65,536 | Spectral | 256 | 800 | direct | 37.768 | 2.139% | 2.145% | 3 | 0 | above |
| 256 | 65,536 | Strip | 256 | 800 | direct | 27.027 | 2.139% | 2.145% | 3 | 0 | above |
| 256 | 65,536 | FD-FFT | 256 | 800 | pressure 0, viscous 0 | 66.088 | 4.892% | 5.094% | 3 | 0 | above |
| 256 | 65,536 | FD MG-PCG | 256 | 800 | pressure 4.86, viscous 3 | 617.17 | 4.892% | 5.094% | 3 | 0 | above |
| 256 | 65,536 | FD CG | 256 | 800 | pressure 96.3, viscous 2 | 2318.7 | 4.892% | 5.094% | 3 | 0 | above |
| 512 | 262,144 | Spectral | 512 | 800 | direct | 67.495 | 0.2507% | 0.2655% | 0 | 0 | met |
| 512 | 262,144 | Strip | 512 | 800 | direct | 29.703 | 0.2507% | 0.2655% | 0 | 0 | met |
| 512 | 262,144 | FD-FFT | 512 | 800 | pressure 0, viscous 0 | 105.4 | 1.991% | 2.067% | 3 | 0 | above |
| 512 | 262,144 | FD MG-PCG | 512 | 800 | pressure 4.92, viscous 3 | 867.26 | 1.991% | 2.067% | 3 | 0 | above |
| 512 | 262,144 | FD CG | 512 | 800 | pressure 164, viscous 2 | 3931.8 | 1.991% | 2.067% | 3 | 0 | above |
| 1024 | 1,048,576 | Spectral | 1024 | 800 | direct | 231.1 | 0.003599% | 0.004034% | 0 | 0 | met |
| 1024 | 1,048,576 | Strip | 1024 | 800 | direct | 43.048 | 0.003599% | 0.004034% | 0 | 0 | met |
| 1024 | 1,048,576 | FD-FFT | 1024 | 800 | pressure 0, viscous 0 | 312.36 | 0.5959% | 0.6356% | 0 | 0 | met |
| 1024 | 1,048,576 | FD MG-PCG | 1024 | 800 | pressure 5, viscous 2 | 1440.3 | 0.5959% | 0.6357% | 0 | 0 | met |
| 1024 | 1,048,576 | FD CG | 1024 | 800 | pressure 306, viscous 2 | 12206 | 0.5959% | 0.6356% | 0 | 0 | met |
| 2048† | 4,194,304 | Spectral | 2048 | 800 | direct | 896.76 | 8.061e-05% | 9.836e-05% | 0 | 0 | met |
| 2048† | 4,194,304 | Strip | 2048 | 800 | direct | 114.16 | 8.061e-05% | 9.836e-05% | 0 | 0 | met |
| 2048† | 4,194,304 | FD-FFT | 2048 | 800 | pressure 0, viscous 0 | 1193.7 | 0.1671% | 0.1682% | 0 | 0 | met |
| 2048† | 4,194,304 | FD MG-PCG | 2048 | 800 | pressure 5, viscous 2 | 4065.4 | 0.1671% | 0.1682% | 0 | 0 | met |
| 4096† | 16,777,216 | Spectral | 4096 | 800 | direct | 3505.2 | 8.062e-05% | 9.832e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | Strip | 4096 | 800 | direct | 435.73 | 8.062e-05% | 9.832e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 800 | pressure 0, viscous 0 | 4634.1 | 0.0424% | 0.04348% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 800 | direct | 14902 | nonfinite | nonfinite | — | — | nonfinite |
| 8192† | 67,108,864 | Strip | 8192 | 800 | direct | 1804.1 | nonfinite | nonfinite | — | — | nonfinite |
| 8192† | 67,108,864 | FD-FFT | 8192 | 800 | pressure 0, viscous 0 | 19743 | 0.01064% | 0.01096% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | 256, 512, 1024, 2048, 4096 | 0.8402 | 0.8394 to 0.8402 |
| Strip all | 256, 512, 1024, 2048, 4096 | 0.4982 | 0.4978 to 0.4982 |
| FD-FFT all | 256, 512, 1024, 2048, 4096, 8192 | 0.8489 | 0.8489 to 0.8490 |
| FD MG-PCG all | 256, 512, 1024, 2048 | 0.4445 | 0.4444 to 0.4799 |
| FD CG all | 256, 512, 1024 | 0.5991 | 0.5940 to 0.6026 |

| Reason | Method | Output n |
| --- | --- | --- |
| source larger than output | CNAB2 | 256 |
| source larger than output | Strip | 256 |
| source larger than output | FD-FFT | 256, 512 |
| source larger than output | MGPCG | 256, 512 |
| source larger than output | CG | 256, 512 |
| no eligible native schedule | CNAB2 | 256 |
| no eligible native schedule | Strip | 256 |
| no eligible native schedule | FD-FFT | 256, 512 |
| no eligible native schedule | MGPCG | 256, 512 |
| no eligible native schedule | CG | 256, 512 |
| native and continuity budget cap | CG | 2048, 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | MGPCG | 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | CNAB2 | 16384, 32768, 65536 |
| native and continuity budget cap | Strip | 16384, 32768, 65536 |
| native and continuity budget cap | FD-FFT | 16384, 32768, 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 32768 | 32768 | Model | projected memory | dense output 103.1 + initial field 17.18 + complex FFT and frame workspaces 17.18 | 137.44 |
| 65536 | 512 | CNAB2, Strip | projected memory | dense output 412.3 + initial field 0.004194 + coarse fields 0.02517 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.06711 | 481.13 |
| 65536 | 1024 | CG, FD-FFT, MGPCG | projected memory | dense output 412.3 + initial field 0.01678 + coarse fields 0.1007 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.2684 | 481.42 |
| 65536 | 65536 | Model | projected memory | dense output 412.3 + initial field 68.72 + complex FFT and frame workspaces 68.72 | 549.76 |

### Navier–Stokes 3D · family B

#### Native grid

![Navier–Stokes 3D · family B historical native](figures/hard-native.png)

![Navier–Stokes 3D · family B historical native snapshots](figures/hard-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | Spectral | 128 | 80 | direct | 131.34 | 0.1262% | 3.783% | 1 | 1 | met |
| 256† | 16,777,216 | Spectral | 256 | 160 | direct | 1931.1 | 0.03023% | 0.03951% | 0 | 0 | met |
| 256† | 16,777,216 | FD-FFT | 256 | 80 | pressure 0, viscous 0 | 664.7 | nonfinite | nonfinite | — | — | nonfinite |
| 256† | 16,777,216 | FD MG-PCG | 256 | 80 | pressure 8.03, viscous 3.83 | 2864.7 | 0.289% | 2.131e+142% | 1 | 1 | error above unity |
| 512† | 134,217,728 | FD-FFT | 512 | 160 | pressure 0, viscous 0 | 10909 | 0.07186% | 0.07205% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| FD-FFT all | — | — | too few sizes |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

#### Earlier step count

![Navier–Stokes 3D · family B historical continuity](figures/hard-continuity.png)

![Navier–Stokes 3D · family B historical continuity snapshots](figures/hard-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | Spectral | 128 | 160 | direct | 258.35 | 0.03053% | 0.03978% | 0 | 0 | met |
| 128 | 2,097,152 | FD-FFT | 128 | 160 | pressure 0, viscous 0 | 187.23 | 1.234% | 1.25% | 3 | 0 | above |
| 128 | 2,097,152 | FD MG-PCG | 128 | 160 | pressure 7.81, viscous 3 | 760.01 | 1.234% | 1.25% | 3 | 0 | above |
| 128 | 2,097,152 | FD CG | 128 | 160 | pressure 163, viscous 3 | 2338.6 | 1.234% | 1.25% | 3 | 0 | above |
| 256† | 16,777,216 | Spectral | 256 | 160 | direct | 1931.1 | 0.03023% | 0.03951% | 0 | 0 | met |
| 256† | 16,777,216 | FD-FFT | 256 | 160 | pressure 0, viscous 0 | 1323.1 | 0.2993% | 0.3025% | 0 | 0 | met |
| 256† | 16,777,216 | FD MG-PCG | 256 | 160 | pressure 8.01, viscous 3 | 5053.2 | 0.2993% | 0.3025% | 0 | 0 | met |
| 512† | 134,217,728 | Spectral | 512 | 160 | direct | 14516 | nonfinite | nonfinite | — | — | nonfinite |
| 512† | 134,217,728 | FD-FFT | 512 | 160 | pressure 0, viscous 0 | 10909 | 0.07186% | 0.07205% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| FD-FFT all | 128, 256, 512 | 0.9774 | 0.9774 to 0.9774 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| no eligible coarse source | CG | — |
| source larger than output | FD-FFT | 128 |
| source larger than output | MGPCG | 128 |
| no eligible native schedule | FD-FFT | 128, 1024 |
| no eligible native schedule | MGPCG | 128 |
| no eligible native schedule | CG | 128 |
| native and continuity budget cap | CG | 256, 512, 1024 |
| no eligible native schedule | CNAB2 | 512, 1024 |
| native and continuity budget cap | MGPCG | 512, 1024 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 1024 | 64 | CNAB2 | projected memory | dense output 154.6 + initial field 0.006291 + coarse fields 0.03775 + scalar-frame transfer scratch 17.18 + solver workspace estimate 0.08808 | 171.93 |
| 1024 | 256 | FD-FFT, MGPCG | projected memory | dense output 154.6 + initial field 0.4027 + coarse fields 2.416 + scalar-frame transfer scratch 17.18 + solver workspace estimate 5.637 | 180.25 |
| 1024 | 1024 | CNAB2, FD-FFT | projected memory | dense output 154.6 + initial field 25.77 + solver workspace estimate 360.8 | 541.17 |
| 1024 | 1024 | Head, Span | projected memory | dense output 154.6 + initial field 25.77 + three complex frame workspaces 154.6 | 335.01 |

### Vlasov–Poisson 4D · Landau

#### Native grid

![Vlasov–Poisson 4D · Landau historical native](figures/landau-native.png)

![Vlasov–Poisson 4D · Landau historical native snapshots](figures/landau-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 64 | direct | 14.498 | 0.555% | 0.5875% | 0 | 0 | met |
| 64† | 16,777,216 | Spectral Strang | 64 | 64 | direct | 151.42 | 0.555% | 0.5875% | 0 | 0 | met |
| 96† | 84,934,656 | Spectral Strang | 96 | 64 | direct | 783.8 | 0.555% | 0.5875% | 0 | 0 | met |
| 96† | 84,934,656 | Centered Strang | 96 | 64 | direct | 783.07 | 0.8373% | 0.845% | 0 | 0 | met |
| 128† | 268,435,456 | Spectral Strang | 128 | 64 | direct | 2228.6 | 0.555% | 0.5875% | 0 | 0 | met |
| 128† | 268,435,456 | Centered Strang | 128 | 64 | direct | 2228.7 | 0.49% | 0.5036% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 160 | 64 | direct | 5416.4 | 0.555% | 0.5875% | 0 | 0 | met |
| 160† | 655,360,000 | Centered Strang | 160 | 64 | direct | 5416.5 | 0.468% | 0.4997% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 192 | 64 | direct | 11241 | 0.555% | 0.5875% | 0 | 0 | met |
| 192† | 1,358,954,496 | Centered Strang | 192 | 64 | direct | 11241 | 0.4835% | 0.5162% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral Strang below 192 | 32, 64, 96, 128, 160 | 0.9229 | 0.9228 to 0.9234 |
| Spectral Strang 192 and up | — | — | too few sizes |
| Centered Strang below 192 | 96, 128, 160 | 0.9447 | 0.9446 to 0.9447 |
| Centered Strang 192 and up | — | — | too few sizes |

#### Earlier step count

![Vlasov–Poisson 4D · Landau historical continuity](figures/landau-continuity.png)

![Vlasov–Poisson 4D · Landau historical continuity snapshots](figures/landau-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 64 | direct | 14.498 | 0.555% | 0.5875% | 0 | 0 | met |
| 32 | 1,048,576 | Centered Strang | 32 | 64 | direct | 14.621 | 8.459% | 8.48% | 3 | 0 | above |
| 64† | 16,777,216 | Spectral Strang | 64 | 64 | direct | 151.42 | 0.555% | 0.5875% | 0 | 0 | met |
| 64† | 16,777,216 | Centered Strang | 64 | 64 | direct | 151.27 | 1.994% | 1.996% | 3 | 0 | above |
| 96† | 84,934,656 | Spectral Strang | 96 | 64 | direct | 783.8 | 0.555% | 0.5875% | 0 | 0 | met |
| 96† | 84,934,656 | Centered Strang | 96 | 64 | direct | 783.07 | 0.8373% | 0.845% | 0 | 0 | met |
| 128† | 268,435,456 | Spectral Strang | 128 | 64 | direct | 2228.6 | 0.555% | 0.5875% | 0 | 0 | met |
| 128† | 268,435,456 | Centered Strang | 128 | 64 | direct | 2228.7 | 0.49% | 0.5036% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 160 | 64 | direct | 5416.4 | 0.555% | 0.5875% | 0 | 0 | met |
| 160† | 655,360,000 | Centered Strang | 160 | 64 | direct | 5416.5 | 0.468% | 0.4997% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 192 | 64 | direct | 11241 | 0.555% | 0.5875% | 0 | 0 | met |
| 192† | 1,358,954,496 | Centered Strang | 192 | 64 | direct | 11241 | 0.4835% | 0.5162% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral Strang below 192 | 32, 64, 96, 128, 160 | 0.9229 | 0.9228 to 0.9234 |
| Spectral Strang 192 and up | — | — | too few sizes |
| Centered Strang below 192 | 32, 64, 96, 128, 160 | 0.9216 | 0.9212 to 0.9230 |
| Centered Strang 192 and up | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| source larger than output | Centered | 32, 64 |
| no eligible native schedule | Centered | 32, 64, 224, 256, 288, 320 |
| no eligible native schedule | Strang | 224, 256, 288, 320 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 224 | 224 | Centered, Strang | projected memory | dense output 40.28 + solver workspace estimate 201.4 | 241.69 |
| 256 | 256 | Centered, Strang | projected memory | dense output 68.72 + solver workspace estimate 343.6 | 412.32 |
| 288 | 288 | Centered, Strang | projected memory | dense output 110.1 + solver workspace estimate 550.4 | 660.45 |
| 320 | 32 | Strang | projected memory | dense output 167.8 + coarse fields 0.01678 + last transform input and transpose 1.049 + solver excess above transfer peak 0 | 168.84 |
| 320 | 96 | Centered | projected memory | dense output 167.8 + coarse fields 1.359 + last transform input and transpose 3.146 + solver excess above transfer peak 0 | 172.28 |
| 320 | 320 | Model | projected memory | dense output 167.8 + factors and tile allowance 2.147 | 169.92 |
| 320 | 320 | Centered, Strang | projected memory | dense output 167.8 + solver workspace estimate 838.9 | 1006.6 |

### Vlasov–Poisson 4D · two-stream

#### Native grid

![Vlasov–Poisson 4D · two-stream historical native](figures/stream-native.png)

![Vlasov–Poisson 4D · two-stream historical native snapshots](figures/stream-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 96 | direct | 20.938 | 0.5711% | 0.5816% | 0 | 0 | met |
| 64† | 16,777,216 | Spectral Strang | 64 | 96 | direct | 226.52 | 0.5687% | 0.5789% | 0 | 0 | met |
| 96† | 84,934,656 | Spectral Strang | 96 | 96 | direct | 1177 | 0.5687% | 0.5788% | 0 | 0 | met |
| 128† | 268,435,456 | Spectral Strang | 128 | 96 | direct | 3352.2 | 0.5687% | 0.5788% | 0 | 0 | met |
| 128† | 268,435,456 | Centered Strang | 128 | 48 | direct | 1706.9 | 0.7458% | 0.7729% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 160 | 96 | direct | 8043.1 | 0.5687% | 0.5788% | 0 | 0 | met |
| 160† | 655,360,000 | Centered Strang | 160 | 64 | direct | 5412.9 | 0.3543% | 0.3552% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 192 | 96 | direct | 17017 | 0.5687% | 0.5788% | 0 | 0 | met |
| 192† | 1,358,954,496 | Centered Strang | 192 | 64 | direct | 11448 | 0.5716% | 0.5901% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral Strang below 192 | 32, 64, 96, 128, 160 | 0.9278 | 0.9266 to 0.9311 |
| Spectral Strang 192 and up | — | — | too few sizes |
| Centered Strang below 192 | — | — | too few sizes |
| Centered Strang 192 and up | — | — | too few sizes |

#### Earlier step count

![Vlasov–Poisson 4D · two-stream historical continuity](figures/stream-continuity.png)

![Vlasov–Poisson 4D · two-stream historical continuity snapshots](figures/stream-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 64 | direct | 14.527 | 1.293% | 1.316% | 3 | 0 | above |
| 32 | 1,048,576 | Centered Strang | 32 | 64 | direct | 14.555 | 23.31% | 23.36% | 3 | 0 | above |
| 64† | 16,777,216 | Spectral Strang | 64 | 64 | direct | 152.7 | 1.292% | 1.315% | 3 | 0 | above |
| 64† | 16,777,216 | Centered Strang | 64 | 64 | direct | 152.84 | 5.536% | 5.536% | 3 | 0 | above |
| 96† | 84,934,656 | Spectral Strang | 96 | 64 | direct | 792.08 | 1.292% | 1.315% | 3 | 0 | above |
| 96† | 84,934,656 | Centered Strang | 96 | 64 | direct | 792.01 | 1.845% | 1.873% | 3 | 0 | above |
| 128† | 268,435,456 | Spectral Strang | 128 | 64 | direct | 2255.8 | 1.292% | 1.315% | 3 | 0 | above |
| 128† | 268,435,456 | Centered Strang | 128 | 64 | direct | 2255.6 | 0.7068% | 0.7577% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 160 | 64 | direct | 5412.8 | 1.292% | 1.315% | 3 | 0 | above |
| 160† | 655,360,000 | Centered Strang | 160 | 64 | direct | 5412.9 | 0.3543% | 0.3552% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 192 | 64 | direct | 11449 | 1.292% | 1.315% | 3 | 0 | above |
| 192† | 1,358,954,496 | Centered Strang | 192 | 64 | direct | 11448 | 0.5716% | 0.5901% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral Strang below 192 | 32, 64, 96, 128, 160 | 0.9232 | 0.9232 to 0.9234 |
| Spectral Strang 192 and up | — | — | too few sizes |
| Centered Strang below 192 | 32, 64, 96, 128, 160 | 0.9229 | 0.9228 to 0.9233 |
| Centered Strang 192 and up | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| source larger than output | Centered | 32, 64, 96 |
| no eligible native schedule | Centered | 32, 64, 96, 224, 256, 288, 320 |
| no eligible native schedule | Strang | 224, 256, 288, 320 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 224 | 224 | Centered, Strang | projected memory | dense output 40.28 + solver workspace estimate 201.4 | 241.69 |
| 256 | 256 | Centered, Strang | projected memory | dense output 68.72 + solver workspace estimate 343.6 | 412.32 |
| 288 | 288 | Centered, Strang | projected memory | dense output 110.1 + solver workspace estimate 550.4 | 660.45 |
| 320 | 32 | Strang | projected memory | dense output 167.8 + coarse fields 0.01678 + last transform input and transpose 1.049 + solver excess above transfer peak 0 | 168.84 |
| 320 | 128 | Centered | projected memory | dense output 167.8 + coarse fields 4.295 + last transform input and transpose 4.194 + solver excess above transfer peak 0 | 176.26 |
| 320 | 320 | Model | projected memory | dense output 167.8 + factors and tile allowance 2.147 | 169.92 |
| 320 | 320 | Centered, Strang | projected memory | dense output 167.8 + solver workspace estimate 838.9 | 1006.6 |

### Navier–Stokes 2D · vortex pair · tiled

#### Native grid

![Navier–Stokes 2D · vortex pair · tiled historical native](figures/easyx-native.png)

![Navier–Stokes 2D · vortex pair · tiled historical native snapshots](figures/easyx-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.341 | 0.5915% | 2.269% | 1 | 1 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.214 | 0.5914% | 2.268% | 1 | 1 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.89 | 0.5915% | 2.269% | 1 | 1 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.31 | 0.5915% | 2.269% | 1 | 1 | met |
| 16384† | 268,435,456 | FD-FFT | 16384 | 10 | pressure 0, viscous 0 | 1122.2 | 0.5915% | 2.269% | 1 | 1 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| FD-FFT all | 4096, 8192, 16384 | 1.0375 | 1.0371 to 1.0381 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

#### Earlier step count

![Navier–Stokes 2D · vortex pair · tiled historical continuity](figures/easyx-continuity.png)

![Navier–Stokes 2D · vortex pair · tiled historical continuity snapshots](figures/easyx-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 640 | direct | 2807.6 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 640 | pressure 0, viscous 0 | 3709.3 | 9.038e-05% | 0.0001093% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 640 | direct | 11920 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 640 | pressure 0, viscous 0 | 15817 | 6.527e-05% | 9.299e-05% | 0 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 16384 | 640 | pressure 0, viscous 0 | 67342 | 6.959e-05% | 9.635e-05% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| FD-FFT all | 4096, 8192, 16384 | 1.0456 | 1.0456 to 1.0456 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| native and continuity budget cap | MGPCG | 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | CG | 4096, 8192, 16384, 32768, 65536 |
| no eligible native schedule | CNAB2 | 16384, 32768 |
| no eligible native schedule | FD-FFT | 32768 |
| native and continuity budget cap | CNAB2 | 65536 |
| native and continuity budget cap | FD-FFT | 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 16384 | 16384 | CNAB2 | compiled memory | dense output 25.77 + initial field 4.295 + solver workspace estimate 68.72, compiled 133.1 before reserve | 98.784 |
| 32768 | 32768 | CNAB2, FD-FFT | projected memory | dense output 103.1 + initial field 17.18 + solver workspace estimate 274.9 | 395.14 |
| 65536 | 16 | CNAB2 | projected memory | dense output 412.3 + initial field 4.096e-06 + coarse fields 2.458e-05 + scalar-frame transfer scratch 68.72 + solver workspace estimate 6.554e-05 | 481.04 |
| 65536 | 64 | CG, FD-FFT, MGPCG | projected memory | dense output 412.3 + initial field 6.554e-05 + coarse fields 0.0003932 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.001049 | 481.04 |
| 65536 | 65536 | Model | projected memory | dense output 412.3 + initial field 68.72 + slabs and Fourier coefficients 4.295 | 485.33 |

### Navier–Stokes 2D · double shear · tiled

#### Native grid

![Navier–Stokes 2D · double shear · tiled historical native](figures/shearx-native.png)

![Navier–Stokes 2D · double shear · tiled historical native snapshots](figures/shearx-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.437 | 0.7884% | 1.001% | 1 | 0 | met |
| 4096† | 16,777,216 | Strip | 4096 | 10 | direct | 9.2685 | 0.7884% | 1.001% | 1 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.263 | 0.7835% | 0.9855% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.57 | 0.7884% | 1.001% | 1 | 0 | met |
| 8192† | 67,108,864 | Strip | 8192 | 10 | direct | 35.011 | 0.7884% | 1.001% | 1 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.48 | 0.7864% | 0.9965% | 0 | 0 | met |
| 16384† | 268,435,456 | Strip | 16384 | 10 | direct | 148.93 | 0.7884% | 1.001% | 1 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 16384 | 10 | pressure 0, viscous 0 | 1119.8 | 0.7879% | 0.9998% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| Strip all | 4096, 8192, 16384 | 1.0015 | 1.0003 to 1.0019 |
| FD-FFT all | 4096, 8192, 16384 | 1.0364 | 1.0361 to 1.0367 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

#### Earlier step count

![Navier–Stokes 2D · double shear · tiled historical continuity](figures/shearx-continuity.png)

![Navier–Stokes 2D · double shear · tiled historical continuity snapshots](figures/shearx-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 800 | direct | 3506.2 | 8.062e-05% | 9.832e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | Strip | 4096 | 800 | direct | 435.59 | 8.062e-05% | 9.832e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 800 | pressure 0, viscous 0 | 4636.6 | 0.0424% | 0.04348% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 800 | direct | 14905 | nonfinite | nonfinite | — | — | nonfinite |
| 8192† | 67,108,864 | Strip | 8192 | 800 | direct | 1803.6 | nonfinite | nonfinite | — | — | nonfinite |
| 8192† | 67,108,864 | FD-FFT | 8192 | 800 | pressure 0, viscous 0 | 19765 | 0.01064% | 0.01096% | 0 | 0 | met |
| 16384† | 268,435,456 | Strip | 16384 | 800 | direct | 7843.9 | nonfinite | nonfinite | — | — | nonfinite |
| 16384† | 268,435,456 | FD-FFT | 16384 | 800 | direct | 83857 | nonfinite | nonfinite | — | — | nonfinite |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| Strip all | — | — | too few sizes |
| FD-FFT all | — | — | too few sizes |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| native and continuity budget cap | MGPCG | 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | CG | 4096, 8192, 16384, 32768, 65536 |
| no eligible native schedule | CNAB2 | 16384, 32768 |
| no eligible native schedule | Strip | 32768 |
| no eligible native schedule | FD-FFT | 32768 |
| native and continuity budget cap | CNAB2 | 65536 |
| native and continuity budget cap | Strip | 65536 |
| native and continuity budget cap | FD-FFT | 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 16384 | 16384 | CNAB2 | compiled memory | dense output 25.77 + initial field 4.295 + solver workspace estimate 68.72, compiled 133.1 before reserve | 98.784 |
| 32768 | 32768 | CNAB2, FD-FFT, Strip | projected memory | dense output 103.1 + initial field 17.18 + solver workspace estimate 274.9 | 395.14 |
| 65536 | 512 | CNAB2, Strip | projected memory | dense output 412.3 + initial field 0.004194 + coarse fields 0.02517 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.06711 | 481.13 |
| 65536 | 1024 | CG, FD-FFT, MGPCG | projected memory | dense output 412.3 + initial field 0.01678 + coarse fields 0.1007 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.2684 | 481.42 |
| 65536 | 65536 | Model | projected memory | dense output 412.3 + initial field 68.72 + slabs and Fourier coefficients 4.295 | 485.33 |

### Burgers 3D · fresh cases

Separate fresh-case replication after the original Burgers miss. It used the original cases for development. Its clocks remain separate.

| n | Direct ms | Model median / worst* | CC | CC n | CC ms | CC median / worst* | Direct / CC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 799.95 | 0.2683% / 0.5781% | coarse | 32 | 25.752 | 0.4589% / 0.5022% | 31.06× |
| 256† | 6472.3 | 0.2683% / 0.5781% | coarse | 32 | 26.537 | 0.4589% / 0.5022% | 243.90× |
| 512† | 51244 | 0.2683% / 0.5781% | coarse | 32 | 32.454 | 0.4589% / 0.5022% | 1,578.97× |
| 1024† | 408,800 | 0.2683% / 0.5781% | coarse | 32 | 78.806 | 0.4589% / 0.5022% | 5,187.43× |

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 32 | 27 | newton 2, bicgstab 6.11 | 25.397 | 0.35626 | 25.752 | 0.4589% | 0.5022% | 0 | 0 | met |
| 128 | 2,097,152 | UB | 128 | 100 | newton 2, bicgstab 4.9 | 423.77 | 0 | 423.77 | 0.5402% | 0.691% | 0 | 0 | met |
| 256† | 16,777,216 | CC | 32 | 27 | newton 2, bicgstab 6.11 | 25.317 | 1.2289 | 26.537 | 0.4589% | 0.5022% | 0 | 0 | met |
| 256† | 16,777,216 | UB | 128 | 100 | newton 2, bicgstab 4.9 | 423.28 | 2.7663 | 426.04 | 0.5402% | 0.691% | 0 | 0 | met |
| 512† | 134,217,728 | CC | 32 | 27 | newton 2, bicgstab 6.11 | 24.979 | 7.474 | 32.454 | 0.4589% | 0.5022% | 0 | 0 | met |
| 512† | 134,217,728 | UB | 128 | 100 | newton 2, bicgstab 4.9 | 424.45 | 12.151 | 436.61 | 0.5402% | 0.691% | 0 | 0 | met |
| 1024† | 1,073,741,824 | CC | 32 | 27 | newton 2, bicgstab 6.11 | 24.958 | 53.848 | 78.806 | 0.4589% | 0.5022% | 0 | 0 | met |
| 1024† | 1,073,741,824 | UB | 128 | 100 | newton 2, bicgstab 4.9 | 423.02 | 71.198 | 494.2 | 0.5402% | 0.691% | 0 | 0 | met |

## Glossary

- **Family, case and seed** describe a problem distribution, one initial condition and the number used to reproduce the draw. Development cases select settings. Evaluation cases check the choices and can trigger a fallback.
- **Side $n$, source, output and points** give the count per axis, the solver grid, the requested return grid and $N=n^d$ for dimension $d$. Burgers counts intervals and returns both walls. Components and times do not multiply the plotted count. A dagger means the reference is no finer.
- **Bank, width and span** mean the frozen list of learned fields, its retained length $R$ and all their linear combinations. A head is a learned map from a smaller vector into coefficients. Encoding finds initial coefficients. Solving advances them. Decoding turns them into full fields.
- **Rule, quadrature and tests** specify how the equations are integrated and compared against smooth functions. $m$ counts integration sites and $M$ counts tests. Fibonacci, Gauss and lattice specify point placements. A coverage rule retains enough tests to see a prescribed share of each field. Compression removes redundant test directions.
- **Weak solve and LSPG** mean fitting the equations after integrating against tests. Least-squares Petrov–Galerkin minimizes the resulting residual. A residual measures the mismatch in the equations. Fixed sweeps are prescribed updates without a convergence certificate.
- **CC and UB** are centered differences with Crank–Nicolson time stepping and upwind differences with backward Euler. CC replaces its opening pair of steps with four half steps. Newton updates a nonlinear equation. BiCGStab iteratively solves the linear system in each update.
- **NS, spectral, strip and CN/AB2** refer to Navier–Stokes, solving in Fourier waves, using only the repeated part of the shear flow, and Crank–Nicolson diffusion with Adams–Bashforth transport. Fourier modes are periodic waves. Aliasing means a fine wave looks like a different wave on a coarse grid.
- **FD-FFT, FD CG and FD MG-PCG** use finite differences and respectively a fast Fourier transform, conjugate gradients or conjugate gradients aided by a hierarchy of grids. Pressure and viscous counts are mean iterations per step, then median over cases. Direct indicates no iterative linear solve.
- **VP, Strang and centered Strang** mean Vlasov–Poisson, an alternating transport and electric field update, and that split with a centered finite-difference transport symbol. Equilibrium is the unperturbed particle distribution. The ripple is the deviation from it.
- **Steps, iterations, source solve and interpolation** count actual time advances, solver updates per advance, time on the source grid and time to evaluate the answer on the requested grid. The nominal count precedes any startup subdivision. An identity transfer costs zero. Median stage times need not sum to the median total.
- **ms, total and gap** are milliseconds, independently measured complete latency and relative difference between the stage sum and that total. A missing group of bars indicates a failed timing check. The log axis places equal factors equally far apart.
- **Median, worst, over, outliers and gate** give the middle peak error, largest peak error, count over target, count above three times the median and whether the cell passed validation and accuracy. Starred errors are sampled against a finite reference. Dev denotes development. A solver gate checks residuals, iteration status and replay. A dash means unavailable. Nonfinite means a value was undefined or infinite.
- **Historical native, coarse and continuity** mean solving directly on the output grid, solving on the coarsest qualifying development grid with interpolation charged, and using the earlier nominal step count. The new comparison ranks all admissible schedules by time to the common grid.
- **Exponent $\alpha$ and case interval** describe a power fit against total grid count and the range of estimates when whole cases are resampled. These intervals cannot resolve hardware variation or represent the whole population.
- **Attempt, job, state, commit and GPU seconds** identify one isolated run, its scheduler ID, how it ended, the exact source revision and the time for which the graphics processor was allocated. GB uses decimal bytes. An estimated workspace includes temporary arrays. A projected stop is a planning limit.
- **Admitted, rejected, samples, maxima and minima** count validated cells, excluded cells and distinct archived returns used in verification. Maxima bound score or reconstruction differences. Minima measure the smallest score change after deliberately misassigning the case or output time. An affinity warning concerns CPU thread placement.
- **Transfer and direct** distinguish evaluating the bank on a smaller source with interpolation from evaluating it at the requested output size. In A4, decode included both bank evaluation and interpolation. In A7 these are timed separately. A tile or slab is a strip of the output array.
- **Own grid and charged input** mean the initial field is already on the solver's working grid or it has to be converted from the requested grid inside the clock. A persistence control returns the initial field at all times.
- **Aligned and shifted** refer to a regular subset of grid nodes and another subset displaced from the first. An anchor is the grid used to select settings. A source witness is a higher-resolution or longer-schedule development check. A bracket requires tested alternatives on both sides of the selected setting.
- **Fallback, ratio, margin and tie** mean switching to a replacement after an evaluation miss, standard time divided by model time, the percentage of standard time saved, and a difference inside the timing band. A negative margin means extra time spent. A case interval resamples the same evaluation cases across sizes.
- **Float64 and float32** denote double and single precision. Highest refers to the matrix multiplication setting. SHA256 is a file fingerprint. A cell ID locates the matching raw evidence within one job.

- **Before output, core or non-shared time** covers the work specific to one method, ending on the agreed grid of side $K$. Native time in the new split ends at that method's own source $m$. Convert changes $m$ to $K$. Shared output changes $K$ to the requested $n$. Both methods execute that last operation separately.
- **Setting** lists the method, optional bank width prefixed by R, then source side / nominal steps. Bank is a linear span of learned fields. Span uses no learned coefficient map. Head uses the learned map. Strip exploits a repeating piece of the shear layer.
- **Blind and optimistic** distinguish a choice locked before evaluation from one that can be replaced after seeing an evaluation miss. A double dagger marks a replacement. A diagnostic is the minimum-error development miss and cannot win.
- **Spread and band** give the typical range of repeated measurements relative to their median and the tolerance for calling two timings a tie. A verdict of “only” means only that method met the error rule. A timing ratio then has no interpretation at the target.
- **Batch, gain and ↑** describe simultaneous requests, single latency divided by per-request batch time, and sensitivity to overhead or low device utilization. “Same” in a stage chart means an identity conversion.
- **Reference disagreement and !** mean maximum relative difference from a second reference, and a warning where this exceeds the registered threshold. A shifted sample includes nodes displaced in each coordinate. Combined error takes a maximum across the two sample sets.
- **A4, A7, A8 and A9** identify the previous protocol, primary fresh comparison, wider Burgers square search and larger three-dimensional flow search. Their clocks stay separate. **Kinetic** refers to the Vlasov–Poisson problems. **Nyquist** is the highest frequency represented on an even grid.
