## 2026-12-20

### Maximum resolution · blind comparison · exp/2026-12-19-max-resolution

At the 1% target every problem uses small working grids. Most of the extra cost at large sizes comes from returning the fields. We count one comparison for each family and model. The two models for the same flow share cases and a comparator.

**Both methods qualified in 3 of 8 comparisons** at the selection grid. The model was faster before output for Landau and two-stream. The standard solver was faster for the vortex pair. The other comparisons have no speed verdict at the target.

The new study used 9 H200 jobs and 6.2700 GPU-hours. Together with all previous attempts, 31 jobs used 27.4239 of 60 GPU-hours. The report links 82 figures.

**Blind evaluation on 8 fresh cases per family.** The primary rule uses median error ≤ 1%. A second selection requires every case to pass. All errors are provisional, measured at sampled locations. A failure on either side prevents a speed claim. The same settings recur across output sizes.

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

At the largest returned grids, the identical final interpolation accounts for 64.36% to 99.48% of measured total time across the blind median choices. Differences in grid conversion before that step remain charged to each method.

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

#### Median and worst reselected

**Both methods qualified in 4 of 8 comparisons** at the selection grid. The model was faster before output for Landau and two-stream. The standard solver was faster for Burgers 3D and the vortex pair. The other comparisons have no speed verdict at the target.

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

Double shear uses a common grid of side 512. Under the blind median rule, only the standard solver qualifies before output. At $n=32768$, only the standard solver qualifies after output. The same return operation took 340.49 ms for the model and 340.81 ms for the standard solver. The bank-only flow uses a common grid of side 80. Under the blind median rule, both methods miss the target before output. At $n=512$, both methods miss the target after output. The same return operation took 33.65 ms for the model and 33.643 ms for the standard solver.

| Blind comparison | Rule | Before output | n | Model total | Median / worst | Standard total | Median / worst | Band | Margin | Delivered outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Double shear | Median | standard only | 32768† | 343.54 | 1.086% / 1.67% | 342.6 | 0.9487% / 1.372% | 5% | — | standard only |
| Double shear | Median and worst | model only | 32768† | 347.71 | 0.4834% / 0.7313% | 342.6 | 0.9487% / 1.372% | 5% | — | model only |
| NS 3D span | Median | neither | 512† | 39.903 | 1.708% / 2.522% | 44.353 | 2.172% / 6.165% | 5% | — | neither |
| NS 3D span | Median and worst | neither | 512† | 42.184 | 0.6398% / 1.153% | 87.709 | 0.5999% / 1.326% | 5% | — | neither |

#### Batched queries

Time a vectorized batch of 16 requests containing two copies of the 8 cases. Divide by batch size. The repeated cases add no statistical information. Each returned field is separately interpolated and scored outside this batch clock. An upward arrow marks at least a doubling of throughput, evidence that dispatch overhead or low utilization matters for the single-query latency. It does not measure how much of that time is dispatch. Batching also changes kernel efficiency and iterative work. The choices were selected for single queries.

On the blind median choices, 12 of 15 distinct paths show this sensitivity, counting the shared flow comparator once. The paths below the threshold are Spectral on Navier–Stokes 3D · family B (1.2544×), Spectral Strang on Vlasov–Poisson 4D · Landau (0.96701×), Spectral Strang on Vlasov–Poisson 4D · two-stream (1.5817×).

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

#### Direct float32 diagnostic

| Family | Job | n | Width | Steps | Float32 matmul | Total ms | Spread | Median / worst | Replay gap | Gate | Highest / default |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A7 · Burgers 2D | 8494256 | 1024 | 128 | 10 | highest | 76.435 | 1.163% | 1.22% / 2.93% | 1.753e-06 | above | — |
| A7 · Burgers 2D | 8494256 | 1024 | 128 | 10 | default | 25.752 | 2.103% | 1.23% / 2.934% | 0.001897 | audit failed | — |
| A7 · Burgers 3D | 8494258 | 128 | 128 | 15 | highest | 830.97 | 0.093% | 1.339% / 3.085% | 1.109e-06 | above | — |
| A7 · Burgers 3D | 8494258 | 128 | 128 | 15 | default | 161.77 | 0.9661% | 1.339% / 3.083% | 0.0006691 | audit failed | — |
| A8 · Burgers 2D | 8494295 | 1024 | 128 | 10 | highest | 75.201 | 1.011% | 1.22% / 2.93% | 1.753e-06 | above | — |
| A8 · Burgers 2D | 8494295 | 1024 | 128 | 10 | default | 25.025 | 1.99% | 1.23% / 2.934% | 0.001897 | audit failed | — |

#### Optimistic replacements

After an evaluation miss at the anchor, try up to the next 3 fastest development passes, followed by the lowest-error pass. Stop at the first evaluation success. Reuse that choice for the ladder. A double dagger (‡) marks a change. Without a successful replacement the original choice remains visible. If development had no pass, display the minimum-error diagnostic and deny it eligibility. These optimistic results reuse evaluation outcomes. Unchanged plots are shown only once.

In the fresh Burgers cube test, the two blind median choices miss with errors of 1.351% and 1.082%. Requiring a worst-case pass changes the choices. CC takes 34.389 ms before output and the model takes 238.84 ms. The optimistic median replacements tie at every delivered size ($n=128, 256, 512, 1024$).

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

#### Separate Burgers square check

The first development screen reached its cheapest bank width and smallest CC grid. A separate allocation repeated the search on the same cases with narrower banks, smaller grids and shorter schedules. This sensitivity is outside the primary comparison. Its times are paired only within its own job.

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 96 | Bank R128 24/10 | 8.5856 | 2.6% | 1.174% / 2.742% | CC 32/25 | 20.374 | 1.923% | 1.236% / 2.698% | 7.799% | — | neither |

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 96 | Bank R192 20/15 | 13.922 | 2.618% | 0.5889% / 1.666% | CC 72/20 | 21.3 | 1.914% | 0.9087% / 1.175% | 7.854% | — | neither |

#### Separate flow cube check

In A7 the smallest development maximum for the spectral solver was 1.288% at Spectral 80/120. With no strict pass, its minimum-error setting is shown only as a diagnostic. After seeing that boundary we added larger sources for both sides in A9 and increased K from 80 to 128. The larger menu had 19 strict spectral development passes and a lowest maximum of 0.1803% at Spectral 128/160. This is a post-data sensitivity on the same cases. Within it, blind means the wider search selects on development alone. Its timings stay in their own allocation and its results do not change the primary counts.

In the post-data flow check, Spectral 88/80 passes the stricter rule on evaluation with median / worst error 0.3902% / 0.8826%. The learned head passes at 0.4343% / 0.6167%. Its time through K is 16.953 ms against 49.837 ms for the spectral solver (2.9398×). The bank-only choice misses at 0.6548% / 1.148%. These results reuse the original evaluation cases.

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span | 128 | Span R64 64/10 | 6.3788 | 2.61% | 1.214% / 2.136% | Spectral 60/40 | 11.101 | 2.889% | 2.165% / 6.165% | 8.667% | — | neither |
| NS 3D head | 128 | Head R96 128/10 | 16.953 | 1.628% | 0.4343% / 0.6167% | Spectral 60/40 | 11.101 | 2.889% | 2.165% / 6.165% | 8.667% | — | model only |

| Comparison | K | Model | ms | Spread | Median / worst | Standard | ms | Spread | Median / worst | Tie band | Ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NS 3D span | 128 | Span R96 64/15 | 8.7641 | 2.614% | 0.6548% / 1.148% | Spectral 88/80 | 49.837 | 0.6186% | 0.3902% / 0.8826% | 7.843% | — | standard only |
| NS 3D head | 128 | Head R96 128/10 | 16.953 | 1.628% | 0.4343% / 0.6167% | Spectral 88/80 | 49.837 | 0.6186% | 0.3902% / 0.8826% | 5% | 2.9398× | model |

#### Withdrawals and checks

The retired A4 headline counted 31 model wins, 18 standard wins and 1 tie across 50 deliveries. Those deliveries repeat the same problems. 26 used evaluation outcomes. Restricting the old count to pairs with neither side replaced leaves 13 model wins, 10 standard wins and 1 tie in 24 under the old timing rule. The standard exceeded the worst-case target in 34 pairs, including 18 of its wins. The model exceeded it in 8 pairs.

The original repeated totals had median spread 1.363% and 90th percentile 10.72%. Using the registered retrospective band of 32.16%, the old Burgers cube comparison ties at every side. The table gives the old standard/model ratios. Fresh results use their own paired spreads.

| n | Bank ms | Median / worst | CC ms | Median / worst | Ratio | Revised A4 |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 23.292 | 0.8114% / 1.03% | 21.919 | 0.8351% / 1.042% | 0.94106× | tie |
| 256 | 24.014 | 0.8114% / 1.034% | 22.89 | 0.8351% / 1.041% | 0.95322× | tie |
| 512 | 28.799 | 0.8114% / 1.032% | 28.826 | 0.8351% / 1.042% | 1.0009× | tie |
| 1024 | 73.279 | 0.8114% / 1.033% | 74.149 | 0.8351% / 1.041% | 1.0119× | tie |

**Withdrawal.** The first study's aligned-only coarse-source Vlasov errors are withdrawn as measures of the delivered field. Sampling only original nodes can entirely miss interpolation error. A4 added shifted nodes but used an interpolated side-64 reference. At $n=256$ the Landau bank decoded at side 64 scored 0.5386%, versus 1.284% when evaluated directly. A4 cannot reliably discriminate at 1% above side 64. Its earlier fine-grid Landau verdicts are superseded.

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

Across the new jobs, 2,143 cells passed the numerical checks and 81 failed, counting development screens. For 10,052 saved returns the largest double-precision reconstruction discrepancy was 2.69e-11. The largest admitted float32 discrepancy was 1.75e-06. The largest independent score difference was 1.11e-16. Swapping the case or shifting the time changed scores by at least 0.0729 and 0.0682, respectively. The largest stage-sum gap among numerically accepted cells was 5.767%.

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

The Tufts namespace is `max-resolution`. Reproduction files are in `experiments/max-resolution/`. The main uncertainties are the small sample, finite menus, overhead sensitivity and lack of fine-grid truth. † marks outputs with no finer reference. Above the reference side the aligned nodes repeat. The displaced nodes use the interpolated finite reference. These scores measure consistency with that reference. They cannot establish that all scales on the larger grid are resolved.
