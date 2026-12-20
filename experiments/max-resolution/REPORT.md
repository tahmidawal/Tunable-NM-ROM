# Which method delivers a full grid sooner at the 1% sampled error target?

Of 50 eligible comparisons, the model was faster in **31** and the standard solver in **18**. **1** fell within the timing tie band. 2 of the 52 requested comparisons lacked a qualifying pair.

The primary experiment gives both methods a sampled initial field on their own working grid. Both can generate a coarse trajectory and pay to interpolate it to the requested size. Vlasov–Poisson solvers both start from parameters. Each comparison uses one H200 allocation. Each grid size contributes one comparison per model, including the two models for the same three-dimensional flow.

**Provisional sampled errors.** The 1% target applies to the median only. Tables show median / worst. A star denotes finite-reference error. A dagger means the output has no finer reference. The 3 evaluation cases were already used in the first study. In 26 eligible comparisons a selected method used a replacement (‡). Fallback choices use evaluation outcomes, so these are optimistic comparisons.

Ratio equals standard time divided by model time. Above 1.01 favors the model. Within a factor of 1.01 is a timing tie. Margin is the percentage of standard time saved by the model. The times include interpolation. Different errors can both pass. A missing source or a target miss prevents a speed claim.

![Symmetric comparison by size and timing ratio](figures/overview.png)

| Family and model | Model faster at n | Standard faster at n | Ties | Outside comparison | Decode first exceeds solve |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D · Bank | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | — | — | — | 32768 |
| Burgers 3D · Bank | 1024 | 128, 256 | 512 | — | 1024 |
| Navier–Stokes 2D · vortex pair · Bank | — | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | — | — | 8192 |
| Navier–Stokes 2D · double shear · Bank | 8192, 16384, 32768 | 512, 1024, 2048, 4096 | — | 256 | 4096 |
| Navier–Stokes 3D · family B · Span | 128, 256 | 512 | — | — | 128 |
| Navier–Stokes 3D · family B · Head | — | 128, 256, 512 | — | — | 128 |
| Vlasov–Poisson 4D · Landau · Bank | 64, 96, 128, 160, 192, 224, 256, 288 | — | — | 32 | 160 |
| Vlasov–Poisson 4D · two-stream · Bank | 32, 64, 96, 128, 160, 192, 224, 256, 288 | — | — | — | 160 |

**Separate smallest-grid checks.** The unpaired outputs above were screened again at their own size. These jobs scored every node and are outside the primary count.

**Vlasov–Poisson 4D · Landau, $n=32$.** The bank took 20.455 ms at 0.5294% / 0.6668%*. Spectral Strang took 13.045 ms at 0.7278% / 0.7706%*. The standard solver was faster with a ratio of 0.63774× and a model margin of -56.8%. **Navier–Stokes 2D · double shear, $n=256$.** The bank took 3.8856 ms at 0.8405% / 1.23%*. No standard solver qualified. The lowest development median was 1.857%*.

## Largest returned grids

| Family | n | Model ms | Median / worst* | Standard | Standard ms | Median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D · Bank | 32768† | 66.982 | 0.4446% / 0.5602% | CC | 76.661 | 0.2885% / 1.63% | 1.1445× | +12.63% | model |
| Burgers 3D · Bank | 1024† | 73.279 | 0.8114% / 1.033% | CC | 74.149 | 0.8351% / 1.041% | 1.0119× | +1.173% | model |
| Navier–Stokes 2D · vortex pair · Bank | 32768† | 143.18 | 0.7616% / 0.7744% | Spectral | 140.45 | 0.8984% / 1.085% | 0.98094× | -1.943% | standard |
| Navier–Stokes 2D · double shear · Bank | 32768† | 236.16 | 0.7378% / 0.7561% | Strip | 287.16 | 0.9448% / 1.14% | 1.216× | +17.76% | model |
| Navier–Stokes 3D · family B · Span | 512† | 47.682 | 0.9407% / 1.037% | Spectral | 42.555 | 0.9908% / 1.255% | 0.89249× | -12.05% | standard |
| Navier–Stokes 3D · family B · Head | 512† | 49.168 | 0.6935% / 0.9902% | Spectral | 42.555 | 0.9908% / 1.255% | 0.86551× | -15.54% | standard |
| Vlasov–Poisson 4D · Landau · Bank | 288† | 118.42 | 0.5334% / 0.6712% | Spectral Strang | 123.68 | 0.7289% / 0.7717% | 1.0444× | +4.254% | model |
| Vlasov–Poisson 4D · two-stream · Bank | 288† | 71.467 | 0.805% / 0.8127% | Spectral Strang | 79.724 | 0.8861% / 0.9374% | 1.1155× | +10.36% | model |

The revision used 10 H200 jobs and 9.8028 GPU-hours. Including the first study and all excluded attempts, 22 jobs used 21.1539 of 60 GPU-hours. There are 69 figures.

These are the largest grids returned on the registered ladders. The next output is a memory projection where shown. The native limits come from the original aligned scores and include the tiled extensions. A dash means no qualifying run or no larger size on the ladder. Detailed memory estimates and omitted runs appear with the original data.

| Family | Returned n | Largest native n meeting the original median target | Next n | Output alone GB | Stop |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D | 32768† | CC 16384†, UB 16384† | 65536 | 206.16 | projected memory |
| Burgers 3D | 1024† | CC 512†, UB 512† | — | — | end of ladder |
| Navier–Stokes 2D · vortex pair | 32768† | Spectral 8192†, FD-FFT 16384†, FD MG-PCG 2048†, FD CG 1024† | 65536 | 412.32 | projected memory |
| Navier–Stokes 2D · double shear | 32768† | Spectral 8192†, Strip 16384†, FD-FFT 16384†, FD MG-PCG 2048†, FD CG 1024 | 65536 | 412.32 | projected memory |
| Navier–Stokes 3D · family B | 512† | Spectral 256†, FD-FFT 512†, FD MG-PCG —, FD CG — | 1024 | 154.62 | projected memory |
| Vlasov–Poisson 4D · Landau | 288† | Spectral Strang 192†, Centered Strang 192† | 320 | 167.77 | projected memory |
| Vlasov–Poisson 4D · two-stream | 288† | Spectral Strang 192†, Centered Strang 192† | 320 | 167.77 | projected memory |

## What changed from the first report

The original 10 of 45 count is retired. It charged the model for evaluating every point, gave the comparator a coarse output option and treated small differences as wins. The revised comparison also changes working inputs, grids, schedules and sampled nodes. Its change in win count cannot be assigned to a single modification.

Burgers in three dimensions was a **loss for full bank evaluation**. Originally CC on side 32 scored 1.185%* on evaluation, so the no-fallback rule left the comparison unclassified. Native CC beat the direct model wherever both qualified. On fresh cases at $n$ = 128, 256, 512, 1024 the direct model took 31.06× to 5,187.43× as long as coarse CC. With coarse output on both sides at $n=1024$, the bank margin is +1.173% (ratio 1.0119×). Charging both sides for input conversion changes that margin to +0.4768% (ratio 1.0048×). The narrow advantage depends on input staging.

In a paired check on job 8491904, the tiled vortex decoder was 8.366× to 13.709× faster on the largest three common sizes. At $n=4096$ decode fell from 54.311 to 3.9616 ms. The old implementation scattered modes into a full complex grid for a two-dimensional inverse transform. The replacement uses a one-dimensional inverse transform and evaluates the other coordinate by matrix multiplication. Large fields are returned in strips. The change also reduces workspace. The old flat vortex decode fit is withdrawn.

| n | Old decode ms | Tiled decode ms | Speed factor | Old total ms | Tiled total ms | Old median / worst* | Tiled median / worst* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 53.472 | 0.18265 | 292.751× | 60.86 | 7.5191 | 0.09171% / 0.09583% | 0.09171% / 0.09583% |
| 512 | 52.46 | 0.21264 | 246.712× | 60.017 | 7.367 | 0.09171% / 0.09583% | 0.09171% / 0.09583% |
| 1024 | 52.909 | 0.28447 | 185.992× | 60.46 | 7.6656 | 0.09171% / 0.09583% | 0.09171% / 0.09583% |
| 2048 | 52.759 | 3.7933 | 13.908× | 60.356 | 10.38 | 0.09171% / 0.09583% | 0.09171% / 0.09583% |
| 4096 | 54.311 | 3.9616 | 13.709× | 61.11 | 11.515 | 0.09171% / 0.09583% | 0.09171% / 0.09583% |
| 8192 | 81.921 | 8.6124 | 9.512× | 88.835 | 15.32 | 0.09171% / 0.09583% | 0.09171% / 0.09583% |
| 16384 | 224.65 | 26.852 | 8.366× | 231.67 | 34.216 | 0.09171% / 0.09583% | 0.09171% / 0.09583% |

## Which side was faster at each size?

Each row compares the bank with the fastest standard solver meeting the sampled median target. Bank n and source n are the two sides before interpolation. A double dagger marks a replacement after a miss or a source too large for the requested output.

### Burgers 2D · Bank

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 24 | 20.91 | 0.4428% / 0.5531% | CC | 48 | 30.408 | 0.2885% / 1.624% | 1.4542× | +31.24% | model |
| 512 | 24 | 21.024 | 0.4445% / 0.5611% | CC | 48 | 30.378 | 0.2881% / 1.63% | 1.4449× | +30.79% | model |
| 1024 | 24 | 21.112 | 0.4444% / 0.5586% | CC | 48 | 30.404 | 0.2885% / 1.629% | 1.4401× | +30.56% | model |
| 2048† | 24 | 21.186 | 0.4446% / 0.5605% | CC | 48 | 31.001 | 0.2884% / 1.63% | 1.4633× | +31.66% | model |
| 4096† | 24 | 21.862 | 0.4446% / 0.5598% | CC | 48 | 31.126 | 0.2885% / 1.63% | 1.4238× | +29.76% | model |
| 8192† | 24 | 23.913 | 0.4446% / 0.5602% | CC | 48 | 33.978 | 0.2885% / 1.63% | 1.4209× | +29.62% | model |
| 16384† | 24 | 32.651 | 0.4446% / 0.5601% | CC | 48 | 41.945 | 0.2885% / 1.63% | 1.2847× | +22.16% | model |
| 32768† | 24 | 66.982 | 0.4446% / 0.5602% | CC | 48 | 76.661 | 0.2885% / 1.63% | 1.1445× | +12.63% | model |

### Burgers 3D · Bank

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 16 | 23.292 | 0.8114% / 1.03% | CC | 28 | 21.919 | 0.8351% / 1.042% | 0.94106× | -6.263% | standard |
| 256† | 16 | 24.014 | 0.8114% / 1.034% | CC | 28 | 22.89 | 0.8351% / 1.041% | 0.95322× | -4.907% | standard |
| 512† | 16 | 28.799 | 0.8114% / 1.032% | CC | 28 | 28.826 | 0.8351% / 1.042% | 1.0009× | +0.09133% | tie |
| 1024† | 16 | 73.279 | 0.8114% / 1.033% | CC | 28 | 74.149 | 0.8351% / 1.041% | 1.0119× | +1.173% | model |

### Navier–Stokes 2D · vortex pair · Bank

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 12 | 4.6484 | 0.7616% / 0.7744% | Spectral | 16 | 1.492 | 0.8984% / 1.085% | 0.32097× | -211.6% | standard |
| 512† | 12 | 4.6099 | 0.7616% / 0.7744% | Spectral | 16 | 1.6784 | 0.8984% / 1.085% | 0.36408× | -174.7% | standard |
| 1024† | 12 | 4.7144 | 0.7616% / 0.7744% | Spectral | 16 | 1.7438 | 0.8984% / 1.085% | 0.36988× | -170.4% | standard |
| 2048† | 12 | 5.29 | 0.7616% / 0.7744% | Spectral | 16 | 2.0281 | 0.8984% / 1.085% | 0.38338× | -160.8% | standard |
| 4096† | 12 | 6.5284 | 0.7616% / 0.7744% | Spectral | 16 | 3.3333 | 0.8984% / 1.085% | 0.51059× | -95.85% | standard |
| 8192† | 12 | 13.485 | 0.7616% / 0.7744% | Spectral | 16 | 10.266 | 0.8984% / 1.085% | 0.76126× | -31.36% | standard |
| 16384† | 12 | 38.938 | 0.7616% / 0.7744% | Spectral | 16 | 35.774 | 0.8984% / 1.085% | 0.91873× | -8.845% | standard |
| 32768† | 12 | 143.18 | 0.7616% / 0.7744% | Spectral | 16 | 140.45 | 0.8984% / 1.085% | 0.98094× | -1.943% | standard |

### Navier–Stokes 2D · double shear · Bank

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 256‡ | 4.4203 | 0.6893% / 0.7378% | — | — | — | — | — | — | standard miss |
| 512 | 256‡ | 4.3866 | 0.7378% / 0.7392% | Strip | 384 | 1.9305 | 0.9611% / 1.131% | 0.4401× | -127.2% | standard |
| 1024 | 256‡ | 4.6605 | 0.7378% / 0.7443% | Strip | 384 | 2.0241 | 0.9303% / 1.144% | 0.4343× | -130.3% | standard |
| 2048† | 256‡ | 4.9262 | 0.7378% / 0.7553% | Strip | 384 | 2.9309 | 0.9506% / 1.137% | 0.59496× | -68.08% | standard |
| 4096† | 256‡ | 7.4746 | 0.7378% / 0.7548% | Strip | 384 | 5.9086 | 0.941% / 1.142% | 0.79048× | -26.5% | standard |
| 8192† | 256‡ | 18.616 | 0.7378% / 0.7562% | Strip | 384 | 19.615 | 0.946% / 1.14% | 1.0537× | +5.096% | model |
| 16384† | 256‡ | 61.821 | 0.7378% / 0.7558% | Strip | 384 | 72.384 | 0.9435% / 1.141% | 1.1709× | +14.59% | model |
| 32768† | 256‡ | 236.16 | 0.7378% / 0.7561% | Strip | 384 | 287.16 | 0.9448% / 1.14% | 1.216× | +17.76% | model |

### Navier–Stokes 3D · family B · Span

| Output n | Bank n | Span ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 128‡ | 8.0287 | 0.9407% / 1.037% | Spectral‡ | 56 | 11.56 | 0.9908% / 1.255% | 1.4399× | +30.55% | model |
| 256† | 128‡ | 13.492 | 0.9484% / 1.037% | Spectral‡ | 56 | 14.416 | 0.9908% / 1.255% | 1.0685× | +6.407% | model |
| 512† | 128‡ | 47.682 | 0.9407% / 1.037% | Spectral‡ | 56 | 42.555 | 0.9908% / 1.255% | 0.89249× | -12.05% | standard |

### Navier–Stokes 3D · family B · Head

| Output n | Bank n | Head ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 40 | 19.627 | 0.7013% / 1.015% | Spectral‡ | 56 | 11.56 | 0.9908% / 1.255% | 0.589× | -69.78% | standard |
| 256† | 40 | 22.721 | 0.7052% / 0.962% | Spectral‡ | 56 | 14.416 | 0.9908% / 1.255% | 0.63446× | -57.61% | standard |
| 512† | 40 | 49.168 | 0.6935% / 0.9902% | Spectral‡ | 56 | 42.555 | 0.9908% / 1.255% | 0.86551× | -15.54% | standard |

### Vlasov–Poisson 4D · Landau · Bank

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | — | — | — | — | — | — | — | — | — | unavailable |
| 64† | 64‡ | 20.928 | 0.5294% / 0.6668% | Spectral Strang | 48 | 48.523 | 0.7278% / 0.7706% | 2.3185× | +56.87% | model |
| 96† | 64‡ | 24.287 | 0.5294% / 0.6668% | Spectral Strang | 48 | 50.124 | 0.7278% / 0.7706% | 2.0638× | +51.55% | model |
| 128† | 64‡ | 29.727 | 0.5483% / 0.6899% | Spectral Strang | 48 | 55.901 | 0.732% / 0.775% | 1.8805× | +46.82% | model |
| 160† | 64‡ | 39.561 | 0.5367% / 0.6752% | Spectral Strang | 48 | 63.982 | 0.7297% / 0.7725% | 1.6173× | +38.17% | model |
| 192† | 64‡ | 45.936 | 0.5543% / 0.6977% | Spectral Strang | 48 | 65.623 | 0.7329% / 0.776% | 1.4286× | +30% | model |
| 224† | 64‡ | 61.796 | 0.5456% / 0.6863% | Spectral Strang | 48 | 79.474 | 0.7315% / 0.7744% | 1.2861× | +22.24% | model |
| 256† | 64‡ | 80.049 | 0.5386% / 0.6775% | Spectral Strang | 48 | 94.733 | 0.7301% / 0.7729% | 1.1834× | +15.5% | model |
| 288† | 64‡ | 118.42 | 0.5334% / 0.6712% | Spectral Strang | 48 | 123.68 | 0.7289% / 0.7717% | 1.0444× | +4.254% | model |

### Vlasov–Poisson 4D · two-stream · Bank

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 32 | 12.56 | 0.7484% / 0.8073% | Spectral Strang | 32 | 17.866 | 0.8242% / 0.8391% | 1.4224× | +29.7% | model |
| 64† | 32 | 12.653 | 0.8168% / 0.8263% | Spectral Strang‡ | 32 | 21.695 | 0.8945% / 0.9469% | 1.7145× | +41.68% | model |
| 96† | 32 | 14.346 | 0.768% / 0.8283% | Spectral Strang‡ | 32 | 23.239 | 0.8269% / 0.8717% | 1.6199× | +38.27% | model |
| 128† | 32 | 19.485 | 0.7484% / 0.8073% | Spectral Strang | 32 | 24.817 | 0.9548% / 0.9887% | 1.2737× | +21.49% | model |
| 160† | 32 | 26.224 | 0.7832% / 0.8073% | Spectral Strang‡ | 32 | 34.974 | 0.8681% / 0.9174% | 1.3337× | +25.02% | model |
| 192† | 32 | 24.083 | 0.7484% / 0.8073% | Spectral Strang | 32 | 29.43 | 0.8902% / 0.9151% | 1.222× | +18.17% | model |
| 224† | 32 | 36.273 | 0.7484% / 0.8073% | Spectral Strang | 32 | 41.668 | 0.9823% / 1.02% | 1.1487× | +12.95% | model |
| 256† | 32 | 45.242 | 0.7663% / 0.8073% | Spectral Strang‡ | 32 | 53.87 | 0.854% / 0.9016% | 1.1907× | +16.02% | model |
| 288† | 32 | 71.467 | 0.805% / 0.8127% | Spectral Strang‡ | 32 | 79.724 | 0.8861% / 0.9374% | 1.1155× | +10.36% | model |

### Charging both methods for input conversion

| Family | Model | n | Own-grid inputs | Charged conversion |
| --- | --- | --- | --- | --- |
| Burgers 3D | Bank | 1024 | model | tie |
| Navier–Stokes 2D · double shear | Bank | 512, 1024 | standard | standard miss |

### When the bank is evaluated at every output point

Of 47 eligible comparisons, the model was faster in **18** and the standard solver in **29**. **0** fell within the timing tie band. 5 of the 52 requested comparisons lacked a qualifying pair.

![Full direct bank evaluation against the coarse comparator](figures/direct-overview.png)

| Family and model | Model faster at n | Standard faster at n | Ties | Outside comparison | Decode first exceeds solve |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D · Bank | 256 | 512, 1024, 2048, 4096, 8192, 16384, 32768 | — | — | 1024 |
| Burgers 3D · Bank | — | 128, 256, 512, 1024 | — | — | 128 |
| Navier–Stokes 2D · vortex pair · Bank | 16384, 32768 | 256, 512, 1024, 2048, 4096, 8192 | — | — | 2048 |
| Navier–Stokes 2D · double shear · Bank | 8192, 16384, 32768 | 512, 1024, 2048, 4096 | — | 256 | 2048 |
| Navier–Stokes 3D · family B · Span | 128 | 256, 512 | — | — | 128 |
| Navier–Stokes 3D · family B · Head | — | 128, 256, 512 | — | — | 128 |
| Vlasov–Poisson 4D · Landau · Bank | 64, 96, 128, 224, 288 | — | — | 32, 160, 192, 256 | 224 |
| Vlasov–Poisson 4D · two-stream · Bank | 32, 64, 96, 128, 160, 192 | 224, 256, 288 | — | — | 160 |

### Cost of each output method on the largest grid

| Family | n | Output method | Bank n | Decode ms | Total ms | Median / worst* | Ratio | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D · Bank | 32768† | Coarse + lift | 24 | 45.935 | 66.982 | 0.4446% / 0.5602% | 1.1445× | model |
| Burgers 2D · Bank | 32768† | Direct float64 | 32768 | 68124 | 68136 | 0.1187% / 0.2963% | 0.0011251× | standard |
| Burgers 2D · Bank | 32768† | Direct float32 | 32768 | 65558 | 65584 | 0.1187% / 0.2963% | 0.0011689× | standard |
| Burgers 3D · Bank | 1024† | Coarse + lift | 16 | 52.195 | 73.279 | 0.8114% / 1.033% | 1.0119× | model |
| Burgers 3D · Bank | 1024† | Direct float64 | 1024 | 408,871 | 408,888 | 0.8397% / 0.9324% | 0.00018134× | standard |
| Burgers 3D · Bank | 1024† | Direct float32 | 1024 | 409,951 | 410,228 | 0.8397% / 0.9324% | 0.00018075× | standard |
| Navier–Stokes 2D · vortex pair · Bank | 32768† | Coarse + lift | 12 | 138.87 | 143.18 | 0.7616% / 0.7744% | 0.98094× | standard |
| Navier–Stokes 2D · vortex pair · Bank | 32768† | Direct float64 | 32768 | 96.61 | 100.86 | 0.4014% / 0.7191% | 1.3925× | model |
| Navier–Stokes 2D · double shear · Bank | 32768† | Coarse + lift | 256 | 232.15 | 236.16 | 0.7378% / 0.7561% | 1.216× | model |
| Navier–Stokes 2D · double shear · Bank | 32768† | Direct float64 | 32768 | 94.673 | 98.246 | 0.4742% / 0.6423% | 2.9229× | model |
| Navier–Stokes 3D · family B · Span | 512† | Coarse + lift | 128 | 43.196 | 47.682 | 0.9407% / 1.037% | 0.89249× | standard |
| Navier–Stokes 3D · family B · Span | 512† | Direct float64 | 512 | 110.3 | 114.58 | 0.9407% / 1.037% | 0.37139× | standard |
| Navier–Stokes 3D · family B · Head | 512† | Coarse + lift | 40 | 42.009 | 49.168 | 0.6935% / 0.9902% | 0.86551× | standard |
| Navier–Stokes 3D · family B · Head | 512† | Direct float64 | 512 | 119.42 | 126.83 | 0.3797% / 0.4997% | 0.33553× | standard |
| Vlasov–Poisson 4D · Landau · Bank | 288† | Coarse + lift | 64 | 98.661 | 118.42 | 0.5334% / 0.6712% | 1.0444× | model |
| Vlasov–Poisson 4D · Landau · Bank | 288† | Direct float64 | 288 | 83.051 | 102.54 | 0.953% / 1.042% | 1.2062× | model |
| Vlasov–Poisson 4D · two-stream · Bank | 288† | Coarse + lift | 32 | 59.226 | 71.467 | 0.805% / 0.8127% | 1.1155× | model |
| Vlasov–Poisson 4D · two-stream · Bank | 288† | Direct float64 | 288 | 83.017 | 94.56 | 0.8017% / 0.8565% | 0.8431× | standard |

The direct results use the same bank and schedule choices as the transfer comparison where they are available. Float32 changes only the Burgers decoder. Both precision conversions are inside the measurement. At the largest Burgers sizes changing precision alone saves little or no time. The earlier near-linear decode observation was specific to direct evaluation of the Burgers coordinate network.

## Accuracy and scope

The median-only rule matters even for native spectral solves. Navier–Stokes 2D · vortex pair at $n=2048$ took 16.404 ms with median / worst 0.5915% / 2.269%*. Navier–Stokes 3D · family B at $n=128$ took 131.34 ms with median / worst 0.1262% / 3.783%*.

For each case score every returned positive time on each sampled lattice. Take the maximum over both time and lattice, $e=\max_{j,\ell}\|y_{j,\ell}-r_{j,\ell}\|_2/D_{j,\ell}$. For fluids $D_{j,\ell}=\|r_{0,\ell}\|_2$. For Vlasov–Poisson use $D_{j,\ell}=\|r_{j,\ell}-F_{\ell}\|_2$ with analytic equilibrium $F$. The two lattice columns give separate medians. The target column takes each case maximum before the median.

Above the reference resolution the aligned nodes repeat. They check consistency with the anchor. The second lattice has half as many points per axis and starts near one third of its stride, at an output index coprime to the side. This tests interpolated values, including between the source nodes. At a fully scored output there is no second lattice. The reference at displaced nodes is itself interpolated using wall-aware cubic or periodic Fourier interpolation. **Neither check establishes that the large grids resolve additional physics.**

## Choosing settings and measuring time

The [design and amendments](DESIGN.md) and [expanded menus](symmetric.json) define 2 development cases. For each bank setting screen a high source first, then search ascending sources through the first pass. Compare those coarsest choices by complete query time. For each classical method screen at a cheap step count and a more resolved one, then a midpoint on failure. Search passing sources from fewer to more steps and try a larger source. The primary classical choice is the smallest passing side and then the fewest passing advances there.

In the main development searches the chosen settings for the bank and the fastest qualifying standard solver have tested alternatives on both sides of the source grid and step count. Each adjustable bank width is also interior. For the model these checks concern the menu of width and schedule combinations. The learned head has a fixed width. The slower upwind method in the Burgers cube reaches the source cap. Plain conjugate gradients in the flow cube had no qualifying development setting. Some evaluation replacements use the highest bank grid tested. They are upper witnesses, with no search of every intermediate grid after an evaluation miss.

| Family | Model | Upper bank n | Output n using this replacement |
| --- | --- | --- | --- |
| Navier–Stokes 3D · family B | Span | 128 | 128, 256, 512 |
| Vlasov–Poisson 4D · Landau | Bank | 64 | 64, 96, 128, 160, 192, 224, 256, 288 |

After a miss or an oversized source, try remaining development passes in increasing development time. Keep the first passing evaluation choice. Use the fastest eligible standard method per output. These are finite searches. A bracket refers to sampled menu entries, with no guarantee of a global minimum. Short planar schedules pay for linear time interpolation to the requested frames. Both sides pay for the same final spatial transfer. The shared spatial transfer uses four-point cubic interpolation at walls and Fourier interpolation with the Nyquist mode split on periodic domains. The charged-input comparison starts from the same output-grid field and includes subsampling or cubic conversion to the working grid, holding choices fixed.

Run in float64 at highest matmul precision except for the labelled decoder. Warm up and burn for 0.2 seconds before each timed block. Synchronize the results and report medians across 3 repetitions per evaluation case, then across cases. The model stages and the whole query are separate calls. Standard times include synchronized solve and transfer. Compilation, reusable geometric tables, validation and host copies are outside the clock. Iterations are per advance. Step counts in the new tables are nominal. The historical native and continuity tables give actual counts.

Fit $\log t=a+\alpha\log N$ against $N=n^d$ over at least three numerically admitted sizes. The 95% intervals use 2,000 paired resamples of only 3 cases. They condition on the chosen settings. A change of source or schedule also changes the slope. Kinetic fits split where slab delivery begins. The crossover is the first measured size at which decode exceeds solve. An earlier crossing is possible. Times in the tables are milliseconds throughout.

## Training and evaluation draws

| Family | Case seed | Training seeds checked | Rows per seed | Smallest parameter distance |
| --- | --- | --- | --- | --- |
| Burgers 2D | 20261219201 | 0, 1000 | 576, 4032 | 0.02956 |
| Burgers 3D | 20261219202 | 923701 | 1536 | 0.2308 |
| Navier–Stokes 2D · vortex pair | 20261219203 | 2026121801 | 512 | 0.01206 |
| Navier–Stokes 2D · double shear | 20261219204 | 2026121901 | 512 | 0.01019 |
| Navier–Stokes 3D · family B | 20261219205 | 2026111111, 2026111131, 2026111141 | 1024, 1024, 1024 | 0.05792 |
| Vlasov–Poisson 4D · Landau | 20261219206 | 2026121801 | 10 | 0.0009299 |
| Vlasov–Poisson 4D · two-stream | 20261219207 | 2026121811 | 10 | 0.0001419 |

No listed training seed equals its evaluation seed. The regenerated parameter rows had no matches. Distance is the smallest maximum absolute coordinate difference over comparisons against the draw, including development. Burgers uses the canonical and extra planar draws and the cube training manifest. Flow seeds are from the frozen studies. The hard case includes the sibling training seeds from the prior audit. The kinetic seeds are the training draws in the physics module.

## Execution and checks

Across the new jobs, 1,750 cells passed the numerical checks and 283 failed, counting development screens. For 3,940 saved returns the largest double-precision reconstruction discrepancy was 5.06e-12. The largest float32 discrepancy was 1.28e-06. The largest independent score difference was 3.33e-16. Swapping the case or shifting the time changed scores by at least 0.000448 and 6.68e-06, respectively. The largest stage-sum gap in the comparison was 23.12%.

Stage sums must be within 20% of the independent total. When this fails, only the total counts. The component bars and the corresponding stage fit observations are omitted. Excluded splits include Navier–Stokes 2D · double shear · Bank · Charged input conversion · $n=256$ (23.12%).

Every admitted timing has its own measured error. Saved state replay reconstructs model values independently. The local verifier checks samples, both lattice scores, every timing repetition, selection order, manifests, Git content, GPU preflight and Slurm receipts. Replay limits were 1e-08 in double precision and 3e-05 for the single-precision diagnostic. Both negative controls had to change scores by more than 1e-07. Nonfinite values, solver failures and any case above unit relative error veto the setting. Persistence is a deliberate negative control and cannot pass a shifted-time check.

| Attempt | Job | State | GPU seconds | Use | Commit | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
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

| Family | Cases | Rejected | Nonfinite | Error above unity | Solver failed | Audit failed | Methods affected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Navier–Stokes 2D · vortex pair | development | 1 | 0 | 0 | 0 | 1 | No advance |
| Navier–Stokes 2D · double shear | development | 1 | 0 | 0 | 0 | 1 | No advance |
| Navier–Stokes 3D · family B | development | 82 | 14 | 68 | 0 | 0 | FD CG, FD MG-PCG, FD-FFT, Spectral |
| Vlasov–Poisson 4D · Landau | development | 84 | 0 | 84 | 0 | 0 | Bank, Centered Strang, Spectral Strang |
| Vlasov–Poisson 4D · two-stream | development | 56 | 0 | 56 | 0 | 0 | Bank, Centered Strang, Spectral Strang |
| Vlasov–Poisson 4D · Landau · endpoint | development | 58 | 0 | 58 | 0 | 0 | Bank, Centered Strang, Spectral Strang |
| Navier–Stokes 2D · double shear · endpoint | development | 1 | 0 | 0 | 0 | 1 | No advance |

The [point table](points.csv) includes development screens, attempt IDs, settings, solver iterations, both lattice errors and the chosen comparisons. CSV errors are fractions. The [raw archive hashes](LARGE_FILES.sha256) and [verification instructions](README.md) accompany the table.

## What the offset sample caught

For each affected method this table shows the development setting with the smallest aligned median among those that exceeded the target on the shifted sample. The physical distribution, including equilibrium, is interpolated in the kinetic experiments. The error denominator is the smaller perturbation norm. This can make interpolation error large even when source-node error is small.

| Family | Method | Cell | Source n | Output n | Steps | Aligned* | Shifted* | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Navier–Stokes 2D · double shear | Bank | cell0007 | 256 | 1024 | 3 | 0.9864% | 1.029% | above |
| Navier–Stokes 3D · family B | Spectral | cell0103 | 56 | 128 | 35 | 0.9559% | 1.028% | above |
| Vlasov–Poisson 4D · Landau | Bank | cell0047 | 32 | 64 | 512 | 0.2643% | 158.6% | error above unity |
| Vlasov–Poisson 4D · Landau | Spectral Strang | cell0074 | 32 | 64 | 128 | 0.161% | 158.8% | error above unity |

## Checks at the two smallest unpaired grids

The larger development grid left no eligible pair here. These separate jobs repeated selection at the requested output and scored every returned node. Each source had to fit that output, so an identity transfer can sit at the upper grid limit. These checks do not enter the main count or fits.

### Vlasov–Poisson 4D · Landau · job 8492404

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | cell0012 | 16 | 96 | 256 | 30 / 32 / — | 0.4399% / 0.4635% | 20.028 | source edge |
| Spectral Strang | cell0065 | — | — | 56 | 30 / 32 / — | 0.8626% / 0.93% | 13.13 | source edge |
| Centered Strang | cell0090 | — | — | 64 | 32 | 8.358% / 8.398% | 14.912 | best miss, excluded |

All available first choices passed on evaluation.

#### Own-grid inputs

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 32 | 20.455 | 0.5294% / 0.6668% | Spectral Strang | 32 | 13.045 | 0.7278% / 0.7706% | 0.63774× | -56.8% | standard |

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 16 | 256 | 32 | 0.076384 | 19.941 | 0.54652 | 0 | 0.55416 | 20.455 | 0.5683% | model 2 | 0.5294% | — | 0.5294% | 0.6668% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | Spectral Strang | 32 | 56 | direct | 13.045 | 0 | 13.045 | 0.7278% | — | 0.7278% | 0.7706% | 0 | 0 | met |

#### Bank evaluated at every output point

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 32 | 20.489 | 0.5294% / 0.6668% | Spectral Strang | 32 | 13.045 | 0.7278% / 0.7706% | 0.63669× | -57.06% | standard |

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 16 | 256 | 32 | 0.072089 | 19.976 | 0.53561 | 0 | 0.54443 | 20.489 | 0.5047% | model 2 | 0.5294% | — | 0.5294% | 0.6668% | 0 | 0 | met |

### Navier–Stokes 2D · double shear · job 8492407

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | cell0003 | 8 | 1024 | 3 | 192 / 256 / — | 0.9864% / 1.262% | 3.2624 | source edge |
| Spectral | cell0066 | — | — | 20 | 256 | 1.857% / 1.997% | 3.4217 | best miss, excluded |
| Strip | cell0078 | — | — | 20 | 256 | 1.857% / 1.997% | 1.9131 | best miss, excluded |
| FD-FFT | cell0090 | — | — | 20 | 256 | 4.646% / 4.9% | 2.9631 | best miss, excluded |
| FD MG-PCG | cell0102 | — | — | 20 | 256 | 4.646% / 4.9% | 18.856 | best miss, excluded |
| FD CG | cell0114 | — | — | 20 | 256 | 4.646% / 4.9% | 66.816 | best miss, excluded |

The no-advance control scored 11.62% / 11.69%* (median / worst). It cannot pass the time-shift test.

| n | Solver | Dev cell | Source | Steps | ms | Median / worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | Bank | cell0003 | 256 | 3 | 3.4933 | 1.062% / 1.716% | above | skipped |
| 256 | Bank | cell0007 | 256 | 5 | 3.8856 | 0.8405% / 1.23% | met | used |

#### Own-grid inputs

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 256‡ | 3.8856 | 0.8405% / 1.23% | — | — | — | — | — | — | standard miss |

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 8 | 5 | 256 | 0.10987 | 3.5831 | 0.1591 | 0 | 0.1694 | 3.8856 | 0.5961% | model 3.6 | 0.8405% | — | 0.8405% | 1.23% | 1 | 0 | met |

No eligible source.

#### Charged input conversion

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 256‡ | 3.8471 | 0.7871% / 1.641% | — | — | — | — | — | — | standard miss |

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 8 | 5 | 256 | 0.85671 | 2.7298 | 0.17145 | 0 | 0.18568 | 3.8471 | 1.949% | model 3.6 | 0.7871% | — | 0.7871% | 1.641% | 1 | 0 | met |

No eligible source.

#### Bank evaluated at every output point

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 256‡ | 3.8758 | 0.8405% / 1.23% | — | — | — | — | — | — | standard miss |

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 8 | 5 | 256 | 0.10845 | 3.6669 | 0.16869 | 0 | 0.17827 | 3.8758 | 2.006% | model 3.6 | 0.8405% | — | 0.8405% | 1.23% | 1 | 0 | met |

## Burgers 2D

The CC reference uses side 2048 and 200 nominal steps. The anchor is 256. At the largest output the two sampled lattices have sides 129, 64 and together cover 0.001931% of the nodes. The aligned sample alone covers 0.00155%. All 5 positive output times through $T=0.25$ count. Source, input and output settings are in [the job record](runs/b2s_1/archive/output/result.json).

The initial field is ready on each model's working grid (Bank on side 256). Each standard solver receives its own source grid. In the charged comparison both begin at the requested output size.

### Development choices

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | cell0013 | 256 | gauss96 | 25 | 20 / 24 / 128 | 0.7193% / 1.352% | 22.6 | interior |
| CC | cell0061 | — | — | 35 | 40 / 48 / 56 | 0.8631% / 1.628% | 29.6 | interior |
| UB | cell0132 | — | — | 150 | 256 / 384 / 512 | 0.9247% / 1.675% | 139.06 | interior |

### Evaluation and replacements

All available first choices passed on evaluation.

### Own-grid inputs

![Burgers 2D · Bank · Own-grid inputs](figures/b2-transfer.png)

![Burgers 2D time and error at fixed resolutions](figures/b2-transfer-snapshots.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 256 | 25 | 24 | 0.15488 | 20.501 | 0.19148 | 0.11967 | 0.31013 | 20.91 | 0.2711% | model 1.2 | 0.4314% | 0.4428% | 0.4428% | 0.5531% | 0 | 0 | met |
| Bank | 512 | 256 | 25 | 24 | 0.15202 | 20.637 | 0.19547 | 0.12344 | 0.3157 | 21.024 | 0.3847% | model 1.2 | 0.4314% | 0.4445% | 0.4445% | 0.5611% | 0 | 0 | met |
| Bank | 1024 | 256 | 25 | 24 | 0.15373 | 20.662 | 0.1934 | 0.17154 | 0.36478 | 21.112 | 0.3247% | model 1.2 | 0.4314% | 0.4444% | 0.4444% | 0.5586% | 0 | 0 | met |
| Bank | 2048† | 256 | 25 | 24 | 0.14842 | 20.61 | 0.19253 | 0.31678 | 0.50854 | 21.186 | 0.3847% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5605% | 0 | 0 | met |
| Bank | 4096† | 256 | 25 | 24 | 0.15499 | 20.632 | 0.19456 | 0.85715 | 1.0517 | 21.862 | 0.1071% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5598% | 0 | 0 | met |
| Bank | 8192† | 256 | 25 | 24 | 0.15716 | 20.631 | 0.19291 | 2.9956 | 3.1886 | 23.913 | 0.2656% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5602% | 0 | 0 | met |
| Bank | 16384† | 256 | 25 | 24 | 0.17095 | 20.602 | 0.21093 | 11.544 | 11.755 | 32.651 | 0.3765% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5601% | 0 | 0 | met |
| Bank | 32768† | 256 | 25 | 24 | 0.16613 | 20.889 | 0.22059 | 45.716 | 45.935 | 66.982 | 0.01184% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5602% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.265 | 0.13124 | 30.408 | 0.2881% | 0.2885% | 0.2885% | 1.624% | 1 | 1 | met |
| 512 | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.227 | 0.14838 | 30.378 | 0.2881% | 0.2881% | 0.2881% | 1.63% | 1 | 1 | met |
| 512 | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 140.47 | 0.13996 | 140.61 | 0.5403% | 0.5393% | 0.5403% | 1.801% | 1 | 1 | met |
| 1024 | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.22 | 0.17752 | 30.404 | 0.2881% | 0.2885% | 0.2885% | 1.629% | 1 | 1 | met |
| 1024 | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 138.81 | 0.19487 | 139 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 2048† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.671 | 0.33376 | 31.001 | 0.2881% | 0.2884% | 0.2884% | 1.63% | 1 | 1 | met |
| 2048† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 139.29 | 0.35748 | 139.64 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 4096† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.254 | 0.87991 | 31.126 | 0.2881% | 0.2885% | 0.2885% | 1.63% | 1 | 1 | met |
| 4096† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 140.44 | 0.92185 | 141.38 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 8192† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.956 | 3.019 | 33.978 | 0.2881% | 0.2885% | 0.2885% | 1.63% | 1 | 1 | met |
| 8192† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 139.93 | 3.1142 | 143.04 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 16384† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.378 | 11.567 | 41.945 | 0.2881% | 0.2885% | 0.2885% | 1.63% | 1 | 1 | met |
| 16384† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 139.26 | 11.74 | 150.98 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 32768† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.913 | 45.752 | 76.661 | 0.2881% | 0.2885% | 0.2885% | 1.63% | 1 | 1 | met |
| 32768† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 139.94 | 46.059 | 186 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0010 | 0.0010 to 0.0019 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5178 | 0.5151 to 0.5179 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0924 | 0.0792 to 0.0931 |
| CC total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0723 | 0.0593 to 0.0780 |
| UB total | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0265 | 0.0218 to 0.0291 |

### Charged input conversion

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 24 | 20.97 | 0.4428% / 0.5531% | CC | 48 | 30.471 | 0.2885% / 1.624% | 1.4531× | +31.18% | model |
| 512 | 24 | 21.158 | 0.4445% / 0.5611% | CC | 48 | 30.469 | 0.2881% / 1.63% | 1.4401× | +30.56% | model |
| 1024 | 24 | 21.024 | 0.4444% / 0.5586% | CC | 48 | 30.568 | 0.2885% / 1.629% | 1.454× | +31.22% | model |
| 2048† | 24 | 21.165 | 0.4446% / 0.5605% | CC | 48 | 30.68 | 0.2884% / 1.63% | 1.4496× | +31.02% | model |
| 4096† | 24 | 21.803 | 0.4446% / 0.5598% | CC | 48 | 31.271 | 0.2885% / 1.63% | 1.4342× | +30.28% | model |
| 8192† | 24 | 23.843 | 0.4446% / 0.5602% | CC | 48 | 33.262 | 0.2885% / 1.63% | 1.3951× | +28.32% | model |
| 16384† | 24 | 32.363 | 0.4446% / 0.5601% | CC | 48 | 42.172 | 0.2885% / 1.63% | 1.3031× | +23.26% | model |
| 32768† | 24 | 66.676 | 0.4446% / 0.5602% | CC | 48 | 76.697 | 0.2885% / 1.63% | 1.1503× | +13.07% | model |

![Burgers 2D · Bank · Charged input conversion](figures/b2-restriction.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 256 | 25 | 24 | 0.18307 | 20.652 | 0.18727 | 0.11798 | 0.30141 | 20.97 | 0.7969% | model 1.2 | 0.4314% | 0.4428% | 0.4428% | 0.5531% | 0 | 0 | met |
| Bank | 512 | 256 | 25 | 24 | 0.18391 | 20.729 | 0.19632 | 0.11882 | 0.31437 | 21.158 | 0.3269% | model 1.2 | 0.4314% | 0.4445% | 0.4445% | 0.5611% | 0 | 0 | met |
| Bank | 1024 | 256 | 25 | 24 | 0.18627 | 20.526 | 0.18699 | 0.16964 | 0.35586 | 21.024 | 0.2074% | model 1.2 | 0.4314% | 0.4444% | 0.4444% | 0.5586% | 0 | 0 | met |
| Bank | 2048† | 256 | 25 | 24 | 0.18379 | 20.652 | 0.18966 | 0.31773 | 0.50671 | 21.165 | 0.8394% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5605% | 0 | 0 | met |
| Bank | 4096† | 256 | 25 | 24 | 0.18809 | 20.583 | 0.19538 | 0.86106 | 1.0549 | 21.803 | 0.1058% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5598% | 0 | 0 | met |
| Bank | 8192† | 256 | 25 | 24 | 0.18909 | 20.528 | 0.19723 | 2.9973 | 3.1947 | 23.843 | 0.2895% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5602% | 0 | 0 | met |
| Bank | 16384† | 256 | 25 | 24 | 0.18439 | 20.609 | 0.19211 | 11.536 | 11.729 | 32.363 | 0.4929% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5601% | 0 | 0 | met |
| Bank | 32768† | 256 | 25 | 24 | 0.21164 | 20.683 | 0.20618 | 45.708 | 45.92 | 66.676 | 0.2086% | model 1.2 | 0.4314% | 0.4446% | 0.4446% | 0.5602% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.336 | 0.13296 | 30.471 | 0.2881% | 0.2885% | 0.2885% | 1.624% | 1 | 1 | met |
| 512 | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.319 | 0.15168 | 30.469 | 0.2881% | 0.2881% | 0.2881% | 1.63% | 1 | 1 | met |
| 512 | UB | 384 | 150 | newton 2.01, bicgstab 5.67 | 140.38 | 0.14506 | 140.53 | 0.5401% | 0.5391% | 0.5401% | 1.801% | 1 | 1 | met |
| 1024 | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.387 | 0.18162 | 30.568 | 0.2881% | 0.2885% | 0.2885% | 1.629% | 1 | 1 | met |
| 1024 | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 140.45 | 0.19827 | 140.66 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 2048† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.342 | 0.33712 | 30.68 | 0.2881% | 0.2884% | 0.2884% | 1.63% | 1 | 1 | met |
| 2048† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 141.5 | 0.356 | 141.86 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 4096† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.399 | 0.88017 | 31.271 | 0.2881% | 0.2885% | 0.2885% | 1.63% | 1 | 1 | met |
| 4096† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 140.56 | 0.92071 | 141.48 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 8192† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.239 | 3.026 | 33.262 | 0.2881% | 0.2885% | 0.2885% | 1.63% | 1 | 1 | met |
| 8192† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 140.78 | 3.109 | 143.88 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 16384† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.597 | 11.572 | 42.172 | 0.2881% | 0.2885% | 0.2885% | 1.63% | 1 | 1 | met |
| 16384† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 140.86 | 11.73 | 152.58 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |
| 32768† | CC | 48 | 35 | newton 2, bicgstab 6.84 | 30.964 | 45.746 | 76.697 | 0.2881% | 0.2885% | 0.2885% | 1.63% | 1 | 1 | met |
| 32768† | UB | 384 | 150 | newton 2.01, bicgstab 5.68 | 141.37 | 46.103 | 187.42 | 0.5403% | 0.5392% | 0.5403% | 1.802% | 1 | 1 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0002 | -0.0003 to 0.0005 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5204 | 0.5198 to 0.5214 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0913 | 0.0786 to 0.0927 |
| CC total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0718 | 0.0589 to 0.0777 |
| UB total | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0268 | 0.0220 to 0.0290 |

### Bank evaluated at every output point

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 256 | 26.32 | 0.1206% / 0.2963% | CC | 48 | 30.408 | 0.2885% / 1.624% | 1.1553× | +13.44% | model |
| 512 | 512 | 37.169 | 0.1159% / 0.2972% | CC | 48 | 30.378 | 0.2881% / 1.63% | 0.81729× | -22.36% | standard |
| 1024 | 1024 | 81.727 | 0.1197% / 0.2963% | CC | 48 | 30.404 | 0.2885% / 1.629% | 0.37202× | -168.8% | standard |
| 2048† | 2048 | 272.11 | 0.1182% / 0.2963% | CC | 48 | 31.001 | 0.2884% / 1.63% | 0.11393× | -777.7% | standard |
| 4096† | 4096 | 1081.2 | 0.119% / 0.2963% | CC | 48 | 31.126 | 0.2885% / 1.63% | 0.028788× | -3374% | standard |
| 8192† | 8192 | 4266.4 | 0.1186% / 0.2963% | CC | 48 | 33.978 | 0.2885% / 1.63% | 0.0079641× | -1.246e+04% | standard |
| 16384† | 16384 | 17038 | 0.1188% / 0.2963% | CC | 48 | 41.945 | 0.2885% / 1.63% | 0.0024618× | -4.052e+04% | standard |
| 32768† | 32768 | 68136 | 0.1187% / 0.2963% | CC | 48 | 76.661 | 0.2885% / 1.63% | 0.0011251× | -8.878e+04% | standard |

![Burgers 2D · Bank · Bank evaluated at every output point](figures/b2-direct.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 256 | 25 | 256 | 0.15138 | 20.876 | 5.578 | 0 | 5.5857 | 26.32 | 1.113% | model 1.2 | 0.1087% | 0.1206% | 0.1206% | 0.2963% | 0 | 0 | met |
| Bank | 512 | 256 | 25 | 512 | 0.1555 | 20.789 | 16.459 | 0 | 16.467 | 37.169 | 0.6536% | model 1.2 | 0.1087% | 0.1159% | 0.1159% | 0.2972% | 0 | 0 | met |
| Bank | 1024 | 256 | 25 | 1024 | 0.15464 | 20.693 | 61.324 | 0 | 61.331 | 81.727 | 0.5523% | model 1.2 | 0.1087% | 0.1197% | 0.1197% | 0.2963% | 0 | 0 | met |
| Bank | 2048† | 256 | 25 | 2048 | 0.16392 | 20.694 | 250.55 | 0 | 250.56 | 272.11 | 0.2512% | model 1.2 | 0.1087% | 0.1182% | 0.1182% | 0.2963% | 0 | 0 | met |
| Bank | 4096† | 256 | 25 | 4096 | 0.16546 | 20.66 | 1061.8 | 0 | 1061.8 | 1081.2 | 0.1308% | model 1.2 | 0.1087% | 0.119% | 0.119% | 0.2963% | 0 | 0 | met |
| Bank | 8192† | 256 | 25 | 8192 | 0.17838 | 20.73 | 4249 | 0 | 4249 | 4266.4 | 0.08198% | model 1.2 | 0.1087% | 0.1186% | 0.1186% | 0.2963% | 0 | 0 | met |
| Bank | 16384† | 256 | 25 | 16384 | 0.20357 | 21.528 | 17005 | 0 | 17005 | 17038 | 0.06552% | model 1.2 | 0.1087% | 0.1188% | 0.1188% | 0.2963% | 0 | 0 | met |
| Bank | 32768† | 256 | 25 | 32768 | 0.30596 | 22.34 | 68124 | 0 | 68124 | 68136 | 0.01535% | model 1.2 | 0.1087% | 0.1187% | 0.1187% | 0.2963% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0056 | 0.0044 to 0.0080 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.9852 | 0.9851 to 0.9852 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.8493 | 0.8301 to 0.8510 |

### Direct float32 decoder

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 256 | 27.668 | 0.1206% / 0.2963% | CC | 48 | 30.408 | 0.2885% / 1.624% | 1.099× | +9.012% | model |
| 512 | 512 | 39.785 | 0.1159% / 0.2973% | CC | 48 | 30.378 | 0.2881% / 1.63% | 0.76355× | -30.97% | standard |
| 1024 | 1024 | 87.46 | 0.1197% / 0.2963% | CC | 48 | 30.404 | 0.2885% / 1.629% | 0.34763× | -187.7% | standard |
| 2048† | 2048 | 279.3 | 0.1182% / 0.2963% | CC | 48 | 31.001 | 0.2884% / 1.63% | 0.11099× | -800.9% | standard |
| 4096† | 4096 | 1049 | 0.119% / 0.2963% | CC | 48 | 31.126 | 0.2885% / 1.63% | 0.029672× | -3270% | standard |
| 8192† | 8192 | 4117.2 | 0.1186% / 0.2963% | CC | 48 | 33.978 | 0.2885% / 1.63% | 0.0082528× | -1.202e+04% | standard |
| 16384† | 16384 | 16418 | 0.1188% / 0.2963% | CC | 48 | 41.945 | 0.2885% / 1.63% | 0.0025548× | -3.904e+04% | standard |
| 32768† | 32768 | 65584 | 0.1187% / 0.2963% | CC | 48 | 76.661 | 0.2885% / 1.63% | 0.0011689× | -8.545e+04% | standard |

![Burgers 2D · Bank · Direct float32 decoder](figures/b2-float32.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 256 | 25 | 256 | 0.15043 | 20.509 | 7.0971 | 0 | 7.108 | 27.668 | 0.3596% | model 1.2 | 0.1087% | 0.1206% | 0.1206% | 0.2963% | 0 | 0 | met |
| Bank | 512 | 256 | 25 | 512 | 0.15198 | 20.476 | 19.088 | 0 | 19.1 | 39.785 | 0.146% | model 1.2 | 0.1087% | 0.1159% | 0.1159% | 0.2973% | 0 | 0 | met |
| Bank | 1024 | 256 | 25 | 1024 | 0.1578 | 20.478 | 67.013 | 0 | 67.025 | 87.46 | 0.2287% | model 1.2 | 0.1087% | 0.1197% | 0.1197% | 0.2963% | 0 | 0 | met |
| Bank | 2048† | 256 | 25 | 2048 | 0.15987 | 20.298 | 258.73 | 0 | 258.74 | 279.3 | 0.03775% | model 1.2 | 0.1087% | 0.1182% | 0.1182% | 0.2963% | 0 | 0 | met |
| Bank | 4096† | 256 | 25 | 4096 | 0.15348 | 20.664 | 1027.7 | 0 | 1027.7 | 1049 | 0.04863% | model 1.2 | 0.1087% | 0.119% | 0.119% | 0.2963% | 0 | 0 | met |
| Bank | 8192† | 256 | 25 | 8192 | 0.15368 | 20.706 | 4099.4 | 0 | 4099.4 | 4117.2 | 0.07535% | model 1.2 | 0.1087% | 0.1186% | 0.1186% | 0.2963% | 0 | 0 | met |
| Bank | 16384† | 256 | 25 | 16384 | 0.35462 | 21.705 | 16385 | 0 | 16385 | 16418 | 0.0643% | model 1.2 | 0.1087% | 0.1188% | 0.1188% | 0.2963% | 0 | 0 | met |
| Bank | 32768† | 256 | 25 | 32768 | 0.43373 | 22.182 | 65558 | 0 | 65558 | 65584 | 0.004616% | model 1.2 | 0.1087% | 0.1187% | 0.1187% | 0.2963% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0077 | 0.0065 to 0.0077 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.9566 | 0.9564 to 0.9567 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.8363 | 0.8172 to 0.8369 |

## Burgers 3D

The CC reference uses side 256 and 100 nominal steps. The anchor is 128. At the largest output the two sampled lattices have sides 65, 32 and together cover 0.02854% of the nodes. The aligned sample alone covers 0.0255%. All 5 positive output times through $T=0.25$ count. Source, input and output settings are in [the job record](runs/b3s_1/archive/output/result.json).

The initial field is ready on each model's working grid (Bank on side 128). Each standard solver receives its own source grid. In the charged comparison both begin at the requested output size.

### Development choices

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | cell0008 | 256 | gl24 | 10 | 12 / 16 / 64 | 0.8631% / 0.9788% | 21.529 | interior |
| CC | cell0046 | — | — | 20 | 24 / 28 / 32 | 0.9238% / 1.019% | 26.774 | interior |
| UB | cell0113 | — | — | 50 | 256 / 512 / — | 0.9409% / 1.095% | 20233 | source edge |

### Evaluation and replacements

All available first choices passed on evaluation.

### Own-grid inputs

![Burgers 3D · Bank · Own-grid inputs](figures/b3-transfer.png)

![Burgers 3D time and error at fixed resolutions](figures/b3-transfer-snapshots.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 128 | 256 | 10 | 16 | 0.28736 | 20.541 | 1.8295 | 0.23736 | 2.074 | 23.292 | 1.67% | model 2.6 | 0.8114% | 0.8094% | 0.8114% | 1.03% | 1 | 0 | met |
| Bank | 256† | 256 | 10 | 16 | 0.28671 | 20.435 | 1.8248 | 1.0036 | 2.8296 | 24.014 | 1.926% | model 2.6 | 0.8114% | 0.8063% | 0.8114% | 1.034% | 1 | 0 | met |
| Bank | 512† | 256 | 10 | 16 | 0.28532 | 20.428 | 1.8131 | 6.5379 | 8.3503 | 28.799 | 0.9188% | model 2.6 | 0.8114% | 0.8077% | 0.8114% | 1.032% | 1 | 0 | met |
| Bank | 1024† | 256 | 10 | 16 | 0.31275 | 22.118 | 1.8527 | 50.341 | 52.195 | 73.279 | 1.838% | model 2.6 | 0.8114% | 0.8069% | 0.8114% | 1.033% | 1 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | CC | 28 | 20 | newton 2.05, bicgstab 6.82 | 21.579 | 0.3394 | 21.919 | 0.8351% | 0.8346% | 0.8351% | 1.042% | 1 | 0 | met |
| 256† | CC | 28 | 20 | newton 2.05, bicgstab 6.82 | 21.705 | 1.1783 | 22.89 | 0.8351% | 0.8348% | 0.8351% | 1.041% | 1 | 0 | met |
| 512† | CC | 28 | 20 | newton 2.05, bicgstab 6.82 | 21.511 | 7.3131 | 28.826 | 0.8351% | 0.8347% | 0.8351% | 1.042% | 1 | 0 | met |
| 512† | UB | 512 | 50 | newton 2, bicgstab 6.54 | 14903 | 0 | 14903 | 0.9108% | 0.9108% | 0.9108% | 1.01% | 1 | 0 | met |
| 1024† | CC | 28 | 20 | newton 2.05, bicgstab 6.82 | 21.29 | 52.858 | 74.149 | 0.8351% | 0.8347% | 0.8351% | 1.041% | 1 | 0 | met |
| 1024† | UB | 512 | 50 | newton 2, bicgstab 6.54 | 14880 | 292.26 | 15171 | 0.9108% | 0.9108% | 0.9108% | 1.01% | 1 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 128, 256, 512, 1024 | 0.0107 | 0.0018 to 0.0107 |
| Bank decode | 128, 256, 512, 1024 | 0.5174 | 0.5172 to 0.5179 |
| Bank total | 128, 256, 512, 1024 | 0.1741 | 0.1556 to 0.1794 |
| CC total | 128, 256, 512, 1024 | 0.1869 | 0.1714 to 0.1994 |
| UB total | — | — | too few sizes |

### Charged input conversion

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 16 | 22.633 | 0.8114% / 1.03% | CC | 28 | 21.915 | 0.8351% / 1.042% | 0.96827× | -3.277% | standard |
| 256† | 16 | 23.284 | 0.8114% / 1.034% | CC | 28 | 22.768 | 0.8351% / 1.041% | 0.97783× | -2.268% | standard |
| 512† | 16 | 28.795 | 0.8114% / 1.032% | CC | 28 | 28.846 | 0.8351% / 1.042% | 1.0018× | +0.1756% | tie |
| 1024† | 16 | 74.087 | 0.8114% / 1.033% | CC | 28 | 74.442 | 0.8351% / 1.041% | 1.0048× | +0.4768% | tie |

![Burgers 3D · Bank · Charged input conversion](figures/b3-restriction.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 128 | 256 | 10 | 16 | 0.32718 | 20.432 | 1.8128 | 0.2355 | 2.0505 | 22.633 | 0.7792% | model 2.6 | 0.8114% | 0.8094% | 0.8114% | 1.03% | 1 | 0 | met |
| Bank | 256† | 256 | 10 | 16 | 0.31301 | 21.082 | 1.8163 | 0.99171 | 2.8094 | 23.284 | 3.954% | model 2.6 | 0.8114% | 0.8063% | 0.8114% | 1.034% | 1 | 0 | met |
| Bank | 512† | 256 | 10 | 16 | 0.31476 | 20.269 | 1.8126 | 6.5253 | 8.3378 | 28.795 | 0.4381% | model 2.6 | 0.8114% | 0.8077% | 0.8114% | 1.032% | 1 | 0 | met |
| Bank | 1024† | 256 | 10 | 16 | 0.35525 | 20.765 | 1.8598 | 50.554 | 52.403 | 74.087 | 0.7597% | model 2.6 | 0.8114% | 0.8069% | 0.8114% | 1.033% | 1 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | CC | 28 | 20 | newton 2.05, bicgstab 6.82 | 21.576 | 0.33965 | 21.915 | 0.8351% | 0.8346% | 0.8351% | 1.042% | 1 | 0 | met |
| 256† | CC | 28 | 20 | newton 2.05, bicgstab 6.82 | 21.593 | 1.1819 | 22.768 | 0.8351% | 0.8348% | 0.8351% | 1.041% | 1 | 0 | met |
| 512† | CC | 28 | 20 | newton 2.05, bicgstab 6.82 | 21.522 | 7.32 | 28.846 | 0.8351% | 0.8347% | 0.8351% | 1.042% | 1 | 0 | met |
| 512† | UB | 512 | 50 | newton 2, bicgstab 6.54 | 14945 | 0 | 14945 | 0.9108% | 0.9108% | 0.9108% | 1.01% | 1 | 0 | met |
| 1024† | CC | 28 | 20 | newton 2.05, bicgstab 6.82 | 21.381 | 53.065 | 74.442 | 0.8351% | 0.8347% | 0.8351% | 1.041% | 1 | 0 | met |
| 1024† | UB | 512 | 50 | newton 2, bicgstab 6.54 | 14933 | 292.33 | 15226 | 0.9108% | 0.9108% | 0.9108% | 1.01% | 1 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 128, 256, 512, 1024 | 0.0004 | 0.0004 to 0.0057 |
| Bank decode | 128, 256, 512, 1024 | 0.5199 | 0.5180 to 0.5199 |
| Bank total | 128, 256, 512, 1024 | 0.1813 | 0.1589 to 0.1821 |
| CC total | 128, 256, 512, 1024 | 0.1878 | 0.1730 to 0.1997 |
| UB total | — | — | too few sizes |

### Bank evaluated at every output point

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 128 | 798.44 | 0.8397% / 0.9324% | CC | 28 | 21.919 | 0.8351% / 1.042% | 0.027452× | -3543% | standard |
| 256† | 256 | 6467.1 | 0.8397% / 0.9324% | CC | 28 | 22.89 | 0.8351% / 1.041% | 0.0035395× | -2.815e+04% | standard |
| 512† | 512 | 51274 | 0.8397% / 0.9324% | CC | 28 | 28.826 | 0.8351% / 1.042% | 0.00056219× | -1.778e+05% | standard |
| 1024† | 1024 | 408,888 | 0.8397% / 0.9324% | CC | 28 | 74.149 | 0.8351% / 1.041% | 0.00018134× | -5.513e+05% | standard |

![Burgers 3D · Bank · Bank evaluated at every output point](figures/b3-direct.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 128 | 256 | 10 | 128 | 0.29701 | 20.44 | 776.6 | 0 | 776.61 | 798.44 | 0.1373% | model 2.6 | 0.8397% | 0.8397% | 0.8397% | 0.9324% | 0 | 0 | met |
| Bank | 256† | 256 | 10 | 256 | 0.30064 | 20.418 | 6444.7 | 0 | 6444.7 | 6467.1 | 0.02602% | model 2.6 | 0.8397% | 0.8397% | 0.8397% | 0.9324% | 0 | 0 | met |
| Bank | 512† | 256 | 10 | 512 | 0.35227 | 21.506 | 51249 | 0 | 51249 | 51274 | 0.005926% | model 2.6 | 0.8397% | 0.8397% | 0.8397% | 0.9324% | 0 | 0 | met |
| Bank | 1024† | 256 | 10 | 1024 | 0.41067 | 22.099 | 408,871 | 0 | 408,871 | 408,888 | 0.001292% | model 2.6 | 0.8397% | 0.8397% | 0.8397% | 0.9324% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 128, 256, 512, 1024 | 0.0138 | 0.0093 to 0.0149 |
| Bank decode | 128, 256, 512, 1024 | 1.0037 | 1.0032 to 1.0038 |
| Bank total | 128, 256, 512, 1024 | 0.9996 | 0.9987 to 1.0000 |

### Direct float32 decoder

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 128 | 835.47 | 0.8397% / 0.9324% | CC | 28 | 21.919 | 0.8351% / 1.042% | 0.026235× | -3712% | standard |
| 256† | 256 | 6523.3 | 0.8397% / 0.9324% | CC | 28 | 22.89 | 0.8351% / 1.041% | 0.003509× | -2.84e+04% | standard |
| 512† | 512 | 51567 | 0.8397% / 0.9324% | CC | 28 | 28.826 | 0.8351% / 1.042% | 0.00055899× | -1.788e+05% | standard |
| 1024† | 1024 | 410,228 | 0.8397% / 0.9324% | CC | 28 | 74.149 | 0.8351% / 1.041% | 0.00018075× | -5.531e+05% | standard |

![Burgers 3D · Bank · Direct float32 decoder](figures/b3-float32.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 128 | 256 | 10 | 128 | 0.29836 | 20.602 | 814.77 | 0 | 814.78 | 835.47 | 0.02589% | model 2.6 | 0.8397% | 0.8397% | 0.8397% | 0.9324% | 0 | 0 | met |
| Bank | 256† | 256 | 10 | 256 | 0.30253 | 20.397 | 6502 | 0 | 6502 | 6523.3 | 0.01023% | model 2.6 | 0.8397% | 0.8397% | 0.8397% | 0.9324% | 0 | 0 | met |
| Bank | 512† | 256 | 10 | 512 | 0.40095 | 21.439 | 51549 | 0 | 51549 | 51567 | 0.007273% | model 2.6 | 0.8397% | 0.8397% | 0.8397% | 0.9324% | 0 | 0 | met |
| Bank | 1024† | 256 | 10 | 1024 | 0.40285 | 21.223 | 409,951 | 0 | 409,951 | 410,228 | 0.06222% | model 2.6 | 0.8397% | 0.8397% | 0.8397% | 0.9324% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 128, 256, 512, 1024 | 0.0067 | 0.0060 to 0.0084 |
| Bank decode | 128, 256, 512, 1024 | 0.9970 | 0.9969 to 0.9971 |
| Bank total | 128, 256, 512, 1024 | 0.9934 | 0.9925 to 0.9936 |

## Navier–Stokes 2D · vortex pair

The spectral CN/AB2 reference uses side 128 and 1600 nominal steps. The anchor is 256. At the largest output the two sampled lattices have sides 128, 64 and together cover 0.001907% of the nodes. The aligned sample alone covers 0.001526%. All 5 positive output times through $T=0.2$ count. Source, input and output settings are in [the job record](runs/easys_1/archive/output/result.json).

The initial field is ready on each model's working grid (Bank on side 64). Each standard solver receives its own source grid. In the charged comparison both begin at the requested output size.

### Development choices

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | cell0016 | 16 | 96 | 5 | 10 / 12 / 64 | 0.618% / 0.6448% | 3.798 | interior |
| Spectral | cell0084 | — | — | 10 | 14 / 16 / 18 | 0.8057% / 0.8769% | 1.4119 | interior |
| FD-FFT | cell0139 | — | — | 10 | 40 / 48 / 56 | 0.686% / 0.7025% | 2.9702 | interior |
| FD MG-PCG | cell0191 | — | — | 10 | 40 / 48 / 56 | 0.686% / 0.7025% | 8.2326 | interior |
| FD CG | cell0246 | — | — | 10 | 40 / 48 / 56 | 0.686% / 0.7025% | 13.548 | interior |

The no-advance control scored 29.62% / 30.01%* (median / worst). It cannot pass the time-shift test.

### Evaluation and replacements

All available first choices passed on evaluation.

### Own-grid inputs

![Navier–Stokes 2D · vortex pair · Bank · Own-grid inputs](figures/easy-transfer.png)

![Navier–Stokes 2D · vortex pair time and error at fixed resolutions](figures/easy-transfer-snapshots.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256† | 16 | 5 | 12 | 1.0141 | 3.3878 | 0.14933 | 0.18306 | 0.33242 | 4.6484 | 1.847% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 512† | 16 | 5 | 12 | 0.97065 | 3.3767 | 0.15128 | 0.19817 | 0.34945 | 4.6099 | 1.886% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 1024† | 16 | 5 | 12 | 1.0089 | 3.385 | 0.15109 | 0.27313 | 0.42353 | 4.7144 | 2.186% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 2048† | 16 | 5 | 12 | 1.0461 | 3.4281 | 0.14609 | 0.62771 | 0.7738 | 5.29 | 0.7935% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 4096† | 16 | 5 | 12 | 1.1628 | 3.3961 | 0.14751 | 1.9681 | 2.119 | 6.5284 | 2.289% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 8192† | 16 | 5 | 12 | 1.0785 | 3.4055 | 0.15272 | 8.8399 | 8.9951 | 13.485 | 0.04745% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 16384† | 16 | 5 | 12 | 1.0831 | 3.3967 | 0.16243 | 34.421 | 34.589 | 38.938 | 0.3352% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 32768† | 16 | 5 | 12 | 0.99611 | 3.3997 | 0.14698 | 138.73 | 138.87 | 143.18 | 0.06499% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | Spectral | 16 | 10 | direct | 1.3025 | 0.19241 | 1.492 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 256† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.6163 | 0.20942 | 1.8317 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 256† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.7377 | 0.2136 | 7.9544 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 256† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.047 | 0.21297 | 13.255 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 512† | Spectral | 16 | 10 | direct | 1.4651 | 0.21359 | 1.6784 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 512† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7534 | 0.23683 | 1.9875 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 512† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.7207 | 0.2398 | 7.9631 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 512† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.08 | 0.2436 | 13.312 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 1024† | Spectral | 16 | 10 | direct | 1.4563 | 0.28576 | 1.7438 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 1024† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.5297 | 0.34222 | 1.8719 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 1024† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.9706 | 0.34715 | 8.3166 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 1024† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.128 | 0.3459 | 13.469 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 2048† | Spectral | 16 | 10 | direct | 1.3931 | 0.63641 | 2.0281 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 2048† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.6281 | 0.72966 | 2.3591 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 2048† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.8345 | 0.73192 | 8.5776 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 2048† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.09 | 0.73321 | 13.822 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 4096† | Spectral | 16 | 10 | direct | 1.3687 | 1.9688 | 3.3333 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 4096† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7878 | 2.2408 | 4.0286 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 4096† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.9825 | 2.2417 | 10.227 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 4096† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.108 | 2.2324 | 15.338 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 8192† | Spectral | 16 | 10 | direct | 1.4134 | 8.8454 | 10.266 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 8192† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7354 | 9.671 | 11.4 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 8192† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.9352 | 9.6728 | 17.622 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 8192† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 12.996 | 9.688 | 22.692 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 16384† | Spectral | 16 | 10 | direct | 1.2265 | 34.547 | 35.774 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 16384† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.5266 | 37.805 | 39.345 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 16384† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.8674 | 37.814 | 45.682 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 16384† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.117 | 37.805 | 50.898 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 32768† | Spectral | 16 | 10 | direct | 1.3423 | 139.11 | 140.45 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 32768† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.5926 | 151.97 | 153.55 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 32768† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 8.046 | 151.94 | 159.99 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 32768† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.144 | 151.95 | 165.1 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0005 | -0.0001 to 0.0027 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6474 | 0.6461 to 0.6475 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3265 | 0.3205 to 0.3277 |
| Spectral total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4545 | 0.4497 to 0.4552 |
| FD-FFT total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4456 | 0.4434 to 0.4471 |
| FD MG-PCG total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.2763 | 0.2754 to 0.2772 |
| FD CG total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.2235 | 0.2210 to 0.2246 |

### Charged input conversion

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 12 | 4.7386 | 0.7616% / 0.7744% | Spectral | 16 | 1.5927 | 0.8984% / 1.085% | 0.3361× | -197.5% | standard |
| 512† | 12 | 4.671 | 0.7616% / 0.7744% | Spectral | 16 | 1.6338 | 0.8984% / 1.085% | 0.34977× | -185.9% | standard |
| 1024† | 12 | 4.8381 | 0.7616% / 0.7744% | Spectral | 16 | 1.5664 | 0.8984% / 1.085% | 0.32376× | -208.9% | standard |
| 2048† | 12 | 5.2627 | 0.7616% / 0.7744% | Spectral | 16 | 1.9625 | 0.8984% / 1.085% | 0.37291× | -168.2% | standard |
| 4096† | 12 | 6.5234 | 0.7616% / 0.7744% | Spectral | 16 | 3.3097 | 0.8984% / 1.085% | 0.50736× | -97.1% | standard |
| 8192† | 12 | 13.502 | 0.7616% / 0.7744% | Spectral | 16 | 10.444 | 0.8984% / 1.085% | 0.77352× | -29.28% | standard |
| 16384† | 12 | 39.003 | 0.7616% / 0.7744% | Spectral | 16 | 35.879 | 0.8984% / 1.085% | 0.91989× | -8.709% | standard |
| 32768† | 12 | 143.27 | 0.7616% / 0.7744% | Spectral | 16 | 140.53 | 0.8984% / 1.085% | 0.98089× | -1.948% | standard |

![Navier–Stokes 2D · vortex pair · Bank · Charged input conversion](figures/easy-restriction.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256† | 16 | 5 | 12 | 1.1061 | 3.3664 | 0.14704 | 0.18292 | 0.32868 | 4.7386 | 1.32% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 512† | 16 | 5 | 12 | 0.90093 | 3.4179 | 0.14617 | 0.19998 | 0.34631 | 4.671 | 0.1264% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 1024† | 16 | 5 | 12 | 0.94732 | 3.3885 | 0.14975 | 0.27398 | 0.42373 | 4.8381 | 1.624% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 2048† | 16 | 5 | 12 | 1.0637 | 3.4207 | 0.14569 | 0.62578 | 0.77146 | 5.2627 | 0.1295% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 4096† | 16 | 5 | 12 | 1.0667 | 3.4704 | 0.14773 | 1.9675 | 2.1213 | 6.5234 | 2.07% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 8192† | 16 | 5 | 12 | 1.1662 | 3.3804 | 0.14656 | 8.839 | 8.9873 | 13.502 | 0.2333% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 16384† | 16 | 5 | 12 | 0.99356 | 3.4953 | 0.15062 | 34.413 | 34.561 | 39.003 | 0.119% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |
| Bank | 32768† | 16 | 5 | 12 | 1.0693 | 3.5017 | 0.15378 | 138.74 | 138.9 | 143.27 | 0.1446% | model 3.8 | 0.7616% | 0.7616% | 0.7616% | 0.7744% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | Spectral | 16 | 10 | direct | 1.4043 | 0.19391 | 1.5927 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 256† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.659 | 0.20759 | 1.8666 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 256† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.7785 | 0.21848 | 7.9987 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 256† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.222 | 0.21639 | 13.44 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 512† | Spectral | 16 | 10 | direct | 1.4239 | 0.20987 | 1.6338 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 512† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7725 | 0.23909 | 2.0098 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 512† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.9059 | 0.24237 | 8.1503 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 512† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.068 | 0.24202 | 13.309 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 1024† | Spectral | 16 | 10 | direct | 1.2832 | 0.28737 | 1.5664 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 1024† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7482 | 0.34851 | 2.0925 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 1024† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.9748 | 0.35723 | 8.3442 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 1024† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.331 | 0.36698 | 13.698 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 2048† | Spectral | 16 | 10 | direct | 1.3228 | 0.6397 | 1.9625 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 2048† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7557 | 0.72569 | 2.4807 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 2048† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 8.0173 | 0.73712 | 8.7499 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 2048† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.287 | 0.73649 | 14.015 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 4096† | Spectral | 16 | 10 | direct | 1.3327 | 1.9694 | 3.3097 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 4096† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7724 | 2.2294 | 4.0077 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 4096† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 8.0447 | 2.2436 | 10.299 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 4096† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.053 | 2.2303 | 15.282 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 8192† | Spectral | 16 | 10 | direct | 1.6037 | 8.8435 | 10.444 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 8192† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7578 | 9.6706 | 11.454 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 8192† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.9571 | 9.6723 | 17.629 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 8192† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.115 | 9.6714 | 22.776 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 16384† | Spectral | 16 | 10 | direct | 1.3146 | 34.547 | 35.879 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 16384† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.6738 | 37.795 | 39.469 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 16384† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.943 | 37.786 | 45.73 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 16384† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.053 | 37.798 | 50.866 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 32768† | Spectral | 16 | 10 | direct | 1.4176 | 139.11 | 140.53 | 0.8984% | 0.8984% | 0.8984% | 1.085% | 1 | 0 | met |
| 32768† | FD-FFT | 48 | 10 | pressure 0, viscous 0 | 1.7853 | 151.93 | 153.71 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 32768† | FD MG-PCG | 48 | 10 | pressure 6.2, viscous 4 | 7.871 | 151.92 | 159.83 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |
| 32768† | FD CG | 48 | 10 | pressure 46.1, viscous 5.9 | 13.131 | 151.92 | 165.06 | 0.7198% | 0.7198% | 0.7198% | 0.8159% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0034 | 0.0015 to 0.0034 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6485 | 0.6476 to 0.6491 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3243 | 0.3203 to 0.3264 |
| Spectral total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4553 | 0.4529 to 0.4581 |
| FD-FFT total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4409 | 0.4389 to 0.4413 |
| FD MG-PCG total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.2748 | 0.2739 to 0.2750 |
| FD CG total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.2222 | 0.2200 to 0.2233 |

### Bank evaluated at every output point

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 256 | 4.5808 | 0.4014% / 0.7191% | Spectral | 16 | 1.492 | 0.8984% / 1.085% | 0.3257× | -207% | standard |
| 512† | 512 | 4.6109 | 0.4014% / 0.7191% | Spectral | 16 | 1.6784 | 0.8984% / 1.085% | 0.364× | -174.7% | standard |
| 1024† | 1024 | 4.6112 | 0.4014% / 0.7191% | Spectral | 16 | 1.7438 | 0.8984% / 1.085% | 0.37817× | -164.4% | standard |
| 2048† | 2048 | 8.0205 | 0.4014% / 0.7191% | Spectral | 16 | 2.0281 | 0.8984% / 1.085% | 0.25286× | -295.5% | standard |
| 4096† | 4096 | 8.2471 | 0.4014% / 0.7191% | Spectral | 16 | 3.3333 | 0.8984% / 1.085% | 0.40418× | -147.4% | standard |
| 8192† | 8192 | 12.986 | 0.4014% / 0.7191% | Spectral | 16 | 10.266 | 0.8984% / 1.085% | 0.79056× | -26.49% | standard |
| 16384† | 16384 | 30.945 | 0.4014% / 0.7191% | Spectral | 16 | 35.774 | 0.8984% / 1.085% | 1.156× | +13.5% | model |
| 32768† | 32768 | 100.86 | 0.4014% / 0.7191% | Spectral | 16 | 140.45 | 0.8984% / 1.085% | 1.3925× | +28.19% | model |

![Navier–Stokes 2D · vortex pair · Bank · Bank evaluated at every output point](figures/easy-direct.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256† | 16 | 5 | 256 | 1.0929 | 3.6048 | 0.15921 | 0 | 0.1687 | 4.5808 | 6.233% | model 3.8 | 0.4014% | 0.4014% | 0.4014% | 0.7191% | 0 | 0 | met |
| Bank | 512† | 16 | 5 | 512 | 0.91439 | 3.3578 | 0.19397 | 0 | 0.20315 | 4.6109 | 2.94% | model 3.8 | 0.4014% | 0.4014% | 0.4014% | 0.7191% | 0 | 0 | met |
| Bank | 1024† | 16 | 5 | 1024 | 0.88448 | 3.4039 | 0.29136 | 0 | 0.30157 | 4.6112 | 0.46% | model 3.8 | 0.4014% | 0.4014% | 0.4014% | 0.7191% | 0 | 0 | met |
| Bank | 2048† | 16 | 5 | 2048 | 0.9625 | 3.4204 | 3.7903 | 0 | 3.8172 | 8.0205 | 2.24% | model 3.8 | 0.4014% | 0.4014% | 0.4014% | 0.7191% | 0 | 0 | met |
| Bank | 4096† | 16 | 5 | 4096 | 1.0507 | 3.4171 | 3.887 | 0 | 3.9168 | 8.2471 | 1.669% | model 3.8 | 0.4014% | 0.4014% | 0.4014% | 0.7191% | 0 | 0 | met |
| Bank | 8192† | 16 | 5 | 8192 | 1.0868 | 3.4872 | 8.3845 | 0 | 8.5943 | 12.986 | 1.406% | model 3.8 | 0.4014% | 0.4014% | 0.4014% | 0.7191% | 0 | 0 | met |
| Bank | 16384† | 16 | 5 | 16384 | 0.82829 | 3.4548 | 26.608 | 0 | 26.82 | 30.945 | 0.5102% | model 3.8 | 0.4014% | 0.4014% | 0.4014% | 0.7191% | 0 | 0 | met |
| Bank | 32768† | 16 | 5 | 32768 | 0.86383 | 3.4399 | 96.429 | 0 | 96.61 | 100.86 | 0.05551% | model 3.8 | 0.4014% | 0.4014% | 0.4014% | 0.7191% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0010 | -0.0016 to 0.0023 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6779 | 0.6704 to 0.6794 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.2945 | 0.2927 to 0.2956 |

## Navier–Stokes 2D · double shear

The spectral strip reference uses side 2048 and 1600 nominal steps. The anchor is 1024. At the largest output the two sampled lattices have sides 256, 128 and together cover 0.007629% of the nodes. The aligned sample alone covers 0.006104%. All 5 positive output times through $T=0.04$ count. Source, input and output settings are in [the job record](runs/shears_1/archive/output/result.json).

The initial field is ready on each model's working grid (Bank on side 1024). Each standard solver receives its own source grid. In the charged comparison both begin at the requested output size.

### Development choices

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | cell0008 | 8 | 1024 | 3 | 256 / 320 / 1024 | 0.9097% / 1.237% | 3.3498 | interior |
| Spectral | cell0091 | — | — | 10 | 320 / 384 / 448 | 0.8645% / 0.9905% | 2.2929 | interior |
| Strip | cell0122 | — | — | 10 | 320 / 384 / 448 | 0.8645% / 0.9905% | 2.1151 | interior |
| FD-FFT | cell0166 | — | — | 20 | 640 / 768 / 896 | 0.9924% / 1.063% | 7.8562 | interior |
| FD MG-PCG | cell0210 | — | — | 20 | 640 / 768 / 896 | 0.9924% / 1.063% | 37.153 | interior |
| FD CG | cell0260 | — | — | 20 | 640 / 768 / 896 | 0.9924% / 1.063% | 235.5 | interior |

The no-advance control scored 11.84% / 11.91%* (median / worst). It cannot pass the time-shift test.

### Evaluation and replacements

| n | Solver | Dev cell | Source | Steps | ms | Median / worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | Bank | cell0023 | 256 | 5 | 4.4203 | 0.6893% / 0.7378% | met | used |
| 512 | Bank | cell0008 | 320 | 3 | 4.0101 | 1.142% / 1.696% | above | skipped |
| 512 | Bank | cell0023 | 256 | 5 | 4.3866 | 0.7378% / 0.7392% | met | used |
| 1024 | Bank | cell0008 | 320 | 3 | 4.4012 | 1.113% / 1.696% | above | skipped |
| 1024 | Bank | cell0003 | 1024 | 3 | 3.7329 | 1.119% / 1.695% | above | skipped |
| 1024 | Bank | cell0023 | 256 | 5 | 4.6605 | 0.7378% / 0.7443% | met | used |
| 1024 | FD-FFT | cell0166 | 768 | 20 | 7.8956 | 1.156% / 1.273% | above | skipped |
| 1024 | FD-FFT | cell0181 | 896 | 15 | 7.6928 | 0.9334% / 0.9912% | met | used |
| 1024 | FD MG-PCG | cell0210 | 768 | 20 | 37.583 | 1.156% / 1.273% | above | skipped |
| 1024 | FD MG-PCG | cell0225 | 896 | 15 | 32.274 | 0.9334% / 0.9911% | met | used |
| 1024 | FD CG | cell0260 | 768 | 20 | 258.3 | 1.156% / 1.273% | above | skipped |
| 1024 | FD CG | cell0275 | 896 | 15 | 229.5 | 0.9335% / 0.9912% | met | used |
| 2048† | Bank | cell0008 | 320 | 3 | 4.8601 | 1.135% / 1.696% | above | skipped |
| 2048† | Bank | cell0003 | 1024 | 3 | 6.7639 | 1.12% / 1.695% | above | skipped |
| 2048† | Bank | cell0023 | 256 | 5 | 4.9262 | 0.7378% / 0.7553% | met | used |
| 2048† | FD-FFT | cell0166 | 768 | 20 | 9.0891 | 1.223% / 1.246% | above | skipped |
| 2048† | FD-FFT | cell0181 | 896 | 15 | 9.2354 | 0.9542% / 0.9946% | met | used |
| 2048† | FD MG-PCG | cell0210 | 768 | 20 | 38.604 | 1.223% / 1.246% | above | skipped |
| 2048† | FD MG-PCG | cell0225 | 896 | 15 | 33.774 | 0.9542% / 0.9946% | met | used |
| 2048† | FD CG | cell0260 | 768 | 20 | 259.27 | 1.223% / 1.246% | above | skipped |
| 2048† | FD CG | cell0275 | 896 | 15 | 232.42 | 0.9542% / 0.9947% | met | used |
| 4096† | Bank | cell0008 | 320 | 3 | 7.3771 | 1.125% / 1.696% | above | skipped |
| 4096† | Bank | cell0003 | 1024 | 3 | 13.582 | 1.121% / 1.695% | above | skipped |
| 4096† | Bank | cell0023 | 256 | 5 | 7.4746 | 0.7378% / 0.7548% | met | used |
| 4096† | FD-FFT | cell0166 | 768 | 20 | 14.442 | 1.196% / 1.262% | above | skipped |
| 4096† | FD-FFT | cell0181 | 896 | 15 | 15.298 | 0.9476% / 0.9915% | met | used |
| 4096† | FD MG-PCG | cell0210 | 768 | 20 | 44.044 | 1.196% / 1.262% | above | skipped |
| 4096† | FD MG-PCG | cell0225 | 896 | 15 | 40.011 | 0.9476% / 0.9915% | met | used |
| 4096† | FD CG | cell0260 | 768 | 20 | 264.82 | 1.196% / 1.262% | above | skipped |
| 4096† | FD CG | cell0275 | 896 | 15 | 237.53 | 0.9477% / 0.9916% | met | used |
| 8192† | Bank | cell0008 | 320 | 3 | 19.795 | 1.13% / 1.696% | above | skipped |
| 8192† | Bank | cell0003 | 1024 | 3 | 40.753 | 1.121% / 1.695% | above | skipped |
| 8192† | Bank | cell0023 | 256 | 5 | 18.616 | 0.7378% / 0.7562% | met | used |
| 8192† | FD-FFT | cell0166 | 768 | 20 | 36.117 | 1.211% / 1.255% | above | skipped |
| 8192† | FD-FFT | cell0181 | 896 | 15 | 39.743 | 0.9515% / 0.9929% | met | used |
| 8192† | FD MG-PCG | cell0210 | 768 | 20 | 65.248 | 1.211% / 1.255% | above | skipped |
| 8192† | FD MG-PCG | cell0225 | 896 | 15 | 64.616 | 0.9515% / 0.9928% | met | used |
| 8192† | FD CG | cell0260 | 768 | 20 | 286.29 | 1.211% / 1.255% | above | skipped |
| 8192† | FD CG | cell0275 | 896 | 15 | 260.47 | 0.9516% / 0.9929% | met | used |
| 16384† | Bank | cell0008 | 320 | 3 | 67.904 | 1.128% / 1.696% | above | skipped |
| 16384† | Bank | cell0003 | 1024 | 3 | 149.63 | 1.121% / 1.695% | above | skipped |
| 16384† | Bank | cell0023 | 256 | 5 | 61.821 | 0.7378% / 0.7558% | met | used |
| 16384† | FD-FFT | cell0166 | 768 | 20 | 119.73 | 1.204% / 1.259% | above | skipped |
| 16384† | FD-FFT | cell0181 | 896 | 15 | 135.78 | 0.9497% / 0.9921% | met | used |
| 16384† | FD MG-PCG | cell0210 | 768 | 20 | 148.88 | 1.204% / 1.259% | above | skipped |
| 16384† | FD MG-PCG | cell0225 | 896 | 15 | 160.62 | 0.9497% / 0.9921% | met | used |
| 16384† | FD CG | cell0260 | 768 | 20 | 369.52 | 1.204% / 1.259% | above | skipped |
| 16384† | FD CG | cell0275 | 896 | 15 | 366.21 | 0.9498% / 0.9922% | met | used |
| 32768† | Bank | cell0008 | 320 | 3 | 261.92 | 1.129% / 1.696% | above | skipped |
| 32768† | Bank | cell0003 | 1024 | 3 | 583.48 | 1.121% / 1.695% | above | skipped |
| 32768† | Bank | cell0023 | 256 | 5 | 236.16 | 0.7378% / 0.7561% | met | used |
| 32768† | FD-FFT | cell0166 | 768 | 20 | 466.88 | 1.207% / 1.257% | above | skipped |
| 32768† | FD-FFT | cell0181 | 896 | 15 | 522.88 | 0.9507% / 0.9925% | met | used |
| 32768† | FD MG-PCG | cell0210 | 768 | 20 | 495.66 | 1.207% / 1.257% | above | skipped |
| 32768† | FD MG-PCG | cell0225 | 896 | 15 | 549.38 | 0.9507% / 0.9925% | met | used |
| 32768† | FD CG | cell0260 | 768 | 20 | 715.24 | 1.207% / 1.257% | above | skipped |
| 32768† | FD CG | cell0275 | 896 | 15 | 751.65 | 0.9508% / 0.9925% | met | used |

### Own-grid inputs

![Navier–Stokes 2D · double shear · Bank · Own-grid inputs](figures/shear-transfer.png)

![Navier–Stokes 2D · double shear time and error at fixed resolutions](figures/shear-transfer-snapshots.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 12 | 5 | 256 | 0.1064 | 4.1311 | 0.17357 | 0 | 0.18293 | 4.4203 | 0.003058% | model 3.6 | 0.6893% | — | 0.6893% | 0.7378% | 0 | 0 | met |
| Bank | 512 | 12 | 5 | 256 | 0.10103 | 3.8316 | 0.15801 | 0.28848 | 0.44435 | 4.3866 | 0.219% | model 3.6 | 0.6893% | 0.7143% | 0.7378% | 0.7392% | 0 | 0 | met |
| Bank | 1024 | 12 | 5 | 256 | 0.11077 | 3.8455 | 0.16126 | 0.43493 | 0.59373 | 4.6605 | 2.371% | model 3.6 | 0.6893% | 0.7215% | 0.7378% | 0.7443% | 0 | 0 | met |
| Bank | 2048† | 12 | 5 | 256 | 0.098874 | 3.5478 | 0.15139 | 1.1081 | 1.2583 | 4.9262 | 0.4298% | model 3.6 | 0.6893% | 0.7197% | 0.7378% | 0.7553% | 0 | 0 | met |
| Bank | 4096† | 12 | 5 | 256 | 0.10248 | 3.6483 | 0.14575 | 3.5659 | 3.7167 | 7.4746 | 0.09462% | model 3.6 | 0.6893% | 0.7214% | 0.7378% | 0.7548% | 0 | 0 | met |
| Bank | 8192† | 12 | 5 | 256 | 0.097515 | 3.6187 | 0.14785 | 14.769 | 14.917 | 18.616 | 0.09514% | model 3.6 | 0.6893% | 0.7207% | 0.7378% | 0.7562% | 0 | 0 | met |
| Bank | 16384† | 12 | 5 | 256 | 0.10491 | 3.8846 | 0.17446 | 57.695 | 57.858 | 61.821 | 0.04283% | model 3.6 | 0.6893% | 0.7211% | 0.7378% | 0.7558% | 0 | 0 | met |
| Bank | 32768† | 12 | 5 | 256 | 0.10855 | 3.6703 | 0.14349 | 232 | 232.15 | 236.16 | 0.09797% | model 3.6 | 0.6893% | 0.7209% | 0.7378% | 0.7561% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | Spectral | 384 | 10 | direct | 1.9779 | 0.33434 | 2.3093 | 0.8992% | 0.9611% | 0.9611% | 1.131% | 1 | 0 | met |
| 512 | Strip | 384 | 10 | direct | 1.586 | 0.3445 | 1.9305 | 0.8992% | 0.9611% | 0.9611% | 1.131% | 1 | 0 | met |
| 1024 | Spectral | 384 | 10 | direct | 1.9907 | 0.5661 | 2.563 | 0.8992% | 0.9303% | 0.9303% | 1.144% | 1 | 0 | met |
| 1024 | Strip | 384 | 10 | direct | 1.4506 | 0.56195 | 2.0241 | 0.8992% | 0.9303% | 0.9303% | 1.144% | 1 | 0 | met |
| 1024 | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.5692 | 1.1206 | 7.6928 | 0.8427% | 0.9334% | 0.9334% | 0.9912% | 0 | 0 | met |
| 1024 | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 31.131 | 1.1448 | 32.274 | 0.8427% | 0.9334% | 0.9334% | 0.9911% | 0 | 0 | met |
| 1024 | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 228.35 | 1.1453 | 229.5 | 0.8426% | 0.9335% | 0.9335% | 0.9912% | 0 | 0 | met |
| 2048† | Spectral | 384 | 10 | direct | 1.7669 | 1.3823 | 3.1474 | 0.8992% | 0.9506% | 0.9506% | 1.137% | 1 | 0 | met |
| 2048† | Strip | 384 | 10 | direct | 1.5433 | 1.3826 | 2.9309 | 0.8992% | 0.9506% | 0.9506% | 1.137% | 1 | 0 | met |
| 2048† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.4213 | 2.8155 | 9.2354 | 0.8427% | 0.9542% | 0.9542% | 0.9946% | 0 | 0 | met |
| 2048† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 30.947 | 2.8228 | 33.774 | 0.8427% | 0.9542% | 0.9542% | 0.9946% | 0 | 0 | met |
| 2048† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 229.57 | 2.8428 | 232.42 | 0.8426% | 0.9542% | 0.9542% | 0.9947% | 0 | 0 | met |
| 4096† | Spectral | 384 | 10 | direct | 1.7016 | 4.5111 | 6.2176 | 0.8992% | 0.941% | 0.941% | 1.142% | 1 | 0 | met |
| 4096† | Strip | 384 | 10 | direct | 1.3806 | 4.527 | 5.9086 | 0.8992% | 0.941% | 0.941% | 1.142% | 1 | 0 | met |
| 4096† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.3102 | 8.9898 | 15.298 | 0.8427% | 0.9476% | 0.9476% | 0.9915% | 0 | 0 | met |
| 4096† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 30.999 | 9.0108 | 40.011 | 0.8427% | 0.9476% | 0.9476% | 0.9915% | 0 | 0 | met |
| 4096† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 228.5 | 9.0347 | 237.53 | 0.8426% | 0.9477% | 0.9477% | 0.9916% | 0 | 0 | met |
| 8192† | Spectral | 384 | 10 | direct | 1.6372 | 18.328 | 19.96 | 0.8992% | 0.946% | 0.946% | 1.14% | 1 | 0 | met |
| 8192† | Strip | 384 | 10 | direct | 1.2947 | 18.325 | 19.615 | 0.8992% | 0.946% | 0.946% | 1.14% | 1 | 0 | met |
| 8192† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.5499 | 33.188 | 39.743 | 0.8427% | 0.9515% | 0.9515% | 0.9929% | 0 | 0 | met |
| 8192† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 31.38 | 33.224 | 64.616 | 0.8427% | 0.9515% | 0.9515% | 0.9928% | 0 | 0 | met |
| 8192† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 227.31 | 33.16 | 260.47 | 0.8426% | 0.9516% | 0.9516% | 0.9929% | 0 | 0 | met |
| 16384† | Spectral | 384 | 10 | direct | 1.7922 | 71.009 | 72.746 | 0.8992% | 0.9435% | 0.9435% | 1.141% | 1 | 0 | met |
| 16384† | Strip | 384 | 10 | direct | 1.3708 | 70.952 | 72.384 | 0.8992% | 0.9435% | 0.9435% | 1.141% | 1 | 0 | met |
| 16384† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.4647 | 129.39 | 135.78 | 0.8427% | 0.9497% | 0.9497% | 0.9921% | 0 | 0 | met |
| 16384† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 30.995 | 129.65 | 160.62 | 0.8427% | 0.9497% | 0.9497% | 0.9921% | 0 | 0 | met |
| 16384† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 236.16 | 129.63 | 366.21 | 0.8426% | 0.9498% | 0.9498% | 0.9922% | 0 | 0 | met |
| 32768† | Spectral | 384 | 10 | direct | 1.6902 | 286.15 | 287.78 | 0.8992% | 0.9448% | 0.9448% | 1.14% | 1 | 0 | met |
| 32768† | Strip | 384 | 10 | direct | 1.3628 | 285.93 | 287.16 | 0.8992% | 0.9448% | 0.9448% | 1.14% | 1 | 0 | met |
| 32768† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.4148 | 516.56 | 522.88 | 0.8427% | 0.9507% | 0.9507% | 0.9925% | 0 | 0 | met |
| 32768† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 31.119 | 518.27 | 549.38 | 0.8427% | 0.9507% | 0.9507% | 0.9925% | 0 | 0 | met |
| 32768† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 233.02 | 520.62 | 751.65 | 0.8426% | 0.9508% | 0.9508% | 0.9925% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0078 | -0.0098 to -0.0078 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7310 | 0.7273 to 0.7332 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3920 | 0.3916 to 0.3920 |
| Spectral total | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5929 | 0.5916 to 0.5939 |
| Strip total | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6199 | 0.6126 to 0.6434 |
| FD-FFT total | 1024, 2048, 4096, 8192, 16384, 32768 | 0.6207 | 0.6198 to 0.6218 |
| FD MG-PCG total | 1024, 2048, 4096, 8192, 16384, 32768 | 0.3984 | 0.3982 to 0.3986 |
| FD CG total | 1024, 2048, 4096, 8192, 16384, 32768 | 0.1523 | 0.1516 to 0.1536 |

### Charged input conversion

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 256‡ | 4.4714 | 0.7863% / 1.479% | — | — | — | — | — | — | standard miss |
| 512 | 256‡ | 4.467 | 0.7223% / 0.7608% | — | — | — | — | — | — | standard miss |
| 1024 | 256‡ | 4.5429 | 0.7378% / 0.7443% | — | — | — | — | — | — | standard miss |
| 2048† | 256‡ | 4.982 | 0.7378% / 0.7553% | Strip | 384 | 2.8747 | 0.9392% / 1.135% | 0.57701× | -73.31% | standard |
| 4096† | 256‡ | 7.3787 | 0.7378% / 0.7548% | Strip | 384 | 5.9149 | 0.9397% / 1.14% | 0.80162× | -24.75% | standard |
| 8192† | 256‡ | 18.633 | 0.7378% / 0.7562% | Strip | 384 | 19.701 | 0.946% / 1.14% | 1.0573× | +5.421% | model |
| 16384† | 256‡ | 61.893 | 0.7378% / 0.7558% | Strip | 384 | 72.23 | 0.9435% / 1.141% | 1.167× | +14.31% | model |
| 32768† | 256‡ | 235.29 | 0.7378% / 0.7561% | Strip | 384 | 286.31 | 0.9448% / 1.14% | 1.2169× | +17.82% | model |

![Navier–Stokes 2D · double shear · Bank · Charged input conversion](figures/shear-restriction.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 12 | 5 | 256 | 1.1831 | 4.1342 | 0.17864 | 0 | 0.18787 | 4.4714 | 23.12% | model 3.6 | 0.7863% | — | 0.7863% | 1.479% | 1 | 0 | met |
| Bank | 512 | 12 | 5 | 256 | 0.15531 | 3.7766 | 0.1628 | 0.28951 | 0.44759 | 4.467 | 1.958% | model 3.6 | 0.7063% | 0.7223% | 0.7223% | 0.7608% | 0 | 0 | met |
| Bank | 1024 | 12 | 5 | 256 | 0.15071 | 3.7309 | 0.16421 | 0.43457 | 0.59707 | 4.5429 | 1.414% | model 3.6 | 0.6893% | 0.7215% | 0.7378% | 0.7443% | 0 | 0 | met |
| Bank | 2048† | 12 | 5 | 256 | 0.15262 | 3.7204 | 0.15212 | 1.1053 | 1.2638 | 4.982 | 3.108% | model 3.6 | 0.6893% | 0.7197% | 0.7378% | 0.7553% | 0 | 0 | met |
| Bank | 4096† | 12 | 5 | 256 | 0.12616 | 3.603 | 0.14743 | 3.5725 | 3.7161 | 7.3787 | 0.902% | model 3.6 | 0.6893% | 0.7214% | 0.7378% | 0.7548% | 0 | 0 | met |
| Bank | 8192† | 12 | 5 | 256 | 0.13329 | 3.6464 | 0.15977 | 14.778 | 14.937 | 18.633 | 0.4501% | model 3.6 | 0.6893% | 0.7207% | 0.7378% | 0.7562% | 0 | 0 | met |
| Bank | 16384† | 12 | 5 | 256 | 0.14959 | 3.8728 | 0.17108 | 57.666 | 57.858 | 61.893 | 0.02108% | model 3.6 | 0.6893% | 0.7211% | 0.7378% | 0.7558% | 0 | 0 | met |
| Bank | 32768† | 12 | 5 | 256 | 0.15147 | 3.7447 | 0.16856 | 231.4 | 231.57 | 235.29 | 0.07365% | model 3.6 | 0.6893% | 0.7209% | 0.7378% | 0.7561% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | Spectral | 384 | 10 | direct | 2.0074 | 0.33954 | 2.3496 | 18.66% | 18.72% | 18.72% | 25.13% | 3 | 0 | above |
| 512 | Strip | 384 | 10 | direct | 1.6684 | 0.3376 | 2.0155 | 18.66% | 18.72% | 18.72% | 25.13% | 3 | 0 | above |
| 1024 | Spectral | 384 | 10 | direct | 1.9733 | 0.56339 | 2.534 | 1.418% | 1.15% | 1.418% | 1.857% | 2 | 0 | above |
| 1024 | Strip | 384 | 10 | direct | 1.6504 | 0.56136 | 2.217 | 1.418% | 1.15% | 1.418% | 1.857% | 2 | 0 | above |
| 1024 | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.0387 | 1.1221 | 7.1929 | 12.61% | 11.84% | 12.61% | 17.01% | 3 | 0 | above |
| 1024 | FD MG-PCG | 896 | 15 | pressure 6.2, viscous 3.07 | 32.9 | 1.1336 | 34.031 | 12.61% | 11.84% | 12.61% | 17.01% | 3 | 0 | above |
| 1024 | FD CG | 896 | 15 | pressure 388, viscous 4.2 | 267.03 | 1.1407 | 268.17 | 12.61% | 11.84% | 12.61% | 17.01% | 3 | 0 | above |
| 2048† | Spectral | 384 | 10 | direct | 1.8425 | 1.3833 | 3.2239 | 0.902% | 0.9392% | 0.9392% | 1.135% | 1 | 0 | met |
| 2048† | Strip | 384 | 10 | direct | 1.4983 | 1.379 | 2.8747 | 0.902% | 0.9392% | 0.9392% | 1.135% | 1 | 0 | met |
| 2048† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.4906 | 2.8157 | 9.3025 | 2.656% | 3.026% | 3.026% | 3.856% | 3 | 0 | above |
| 2048† | FD MG-PCG | 896 | 15 | pressure 6.13, viscous 3 | 32.291 | 2.8263 | 35.114 | 2.656% | 3.026% | 3.026% | 3.856% | 3 | 0 | above |
| 2048† | FD CG | 896 | 15 | pressure 388, viscous 4.2 | 257.74 | 2.8387 | 260.58 | 2.656% | 3.026% | 3.026% | 3.856% | 3 | 0 | above |
| 4096† | Spectral | 384 | 10 | direct | 1.8638 | 4.5125 | 6.3798 | 0.8992% | 0.9397% | 0.9397% | 1.14% | 1 | 0 | met |
| 4096† | Strip | 384 | 10 | direct | 1.4264 | 4.505 | 5.9149 | 0.8992% | 0.9397% | 0.9397% | 1.14% | 1 | 0 | met |
| 4096† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.722 | 8.9912 | 15.714 | 0.844% | 0.9474% | 0.9474% | 0.9916% | 0 | 0 | met |
| 4096† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 32.322 | 9.0112 | 41.337 | 0.844% | 0.9474% | 0.9474% | 0.9916% | 0 | 0 | met |
| 4096† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 259 | 9.0374 | 268.03 | 0.8441% | 0.9474% | 0.9474% | 0.9915% | 0 | 0 | met |
| 8192† | Spectral | 384 | 10 | direct | 1.7915 | 18.329 | 20.126 | 0.8992% | 0.946% | 0.946% | 1.14% | 1 | 0 | met |
| 8192† | Strip | 384 | 10 | direct | 1.377 | 18.328 | 19.701 | 0.8992% | 0.946% | 0.946% | 1.14% | 1 | 0 | met |
| 8192† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.6311 | 33.148 | 39.779 | 0.8428% | 0.9515% | 0.9515% | 0.9928% | 0 | 0 | met |
| 8192† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 32.333 | 33.144 | 65.47 | 0.8428% | 0.9514% | 0.9514% | 0.9928% | 0 | 0 | met |
| 8192† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 258.65 | 33.184 | 291.86 | 0.8427% | 0.9515% | 0.9515% | 0.9929% | 0 | 0 | met |
| 16384† | Spectral | 384 | 10 | direct | 1.8951 | 70.813 | 72.708 | 0.8992% | 0.9435% | 0.9435% | 1.141% | 1 | 0 | met |
| 16384† | Strip | 384 | 10 | direct | 1.4131 | 70.79 | 72.23 | 0.8992% | 0.9435% | 0.9435% | 1.141% | 1 | 0 | met |
| 16384† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.4002 | 129.18 | 135.92 | 0.8427% | 0.9497% | 0.9497% | 0.9921% | 0 | 0 | met |
| 16384† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 32.152 | 128.66 | 160.75 | 0.8427% | 0.9497% | 0.9497% | 0.992% | 0 | 0 | met |
| 16384† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 265.01 | 129.43 | 394.59 | 0.8428% | 0.9497% | 0.9497% | 0.9921% | 0 | 0 | met |
| 32768† | Spectral | 384 | 10 | direct | 1.8032 | 286.11 | 287.89 | 0.8992% | 0.9448% | 0.9448% | 1.14% | 1 | 0 | met |
| 32768† | Strip | 384 | 10 | direct | 1.5164 | 284.88 | 286.31 | 0.8992% | 0.9448% | 0.9448% | 1.14% | 1 | 0 | met |
| 32768† | FD-FFT | 896 | 15 | pressure 0, viscous 0 | 6.4594 | 516.73 | 523.18 | 0.8427% | 0.9507% | 0.9507% | 0.9925% | 0 | 0 | met |
| 32768† | FD MG-PCG | 896 | 15 | pressure 6.07, viscous 3 | 32.46 | 518.4 | 551.18 | 0.8427% | 0.9507% | 0.9507% | 0.9925% | 0 | 0 | met |
| 32768† | FD CG | 896 | 15 | pressure 387, viscous 4.13 | 262.51 | 516.7 | 778.67 | 0.8427% | 0.9506% | 0.9506% | 0.9925% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0007 | -0.0015 to 0.0199 |
| Bank decode | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7822 | 0.7794 to 0.7835 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3908 | 0.3886 to 0.3927 |
| Spectral total | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5918 | 0.5876 to 0.5954 |
| Strip total | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6121 | 0.6092 to 0.6149 |
| FD-FFT total | 1024, 2048, 4096, 8192, 16384, 32768 | 0.6267 | 0.6213 to 0.6305 |
| FD MG-PCG total | 1024, 2048, 4096, 8192, 16384, 32768 | 0.3905 | 0.3899 to 0.3923 |
| FD CG total | 1024, 2048, 4096, 8192, 16384, 32768 | 0.1373 | 0.1370 to 0.1384 |

### Bank evaluated at every output point

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 256‡ | 4.461 | 0.6893% / 0.7378% | — | — | — | — | — | — | standard miss |
| 512 | 512‡ | 4.3432 | 0.4747% / 0.6473% | Strip | 384 | 1.9305 | 0.9611% / 1.131% | 0.4445× | -125% | standard |
| 1024 | 1024‡ | 4.3635 | 0.4742% / 0.6423% | Strip | 384 | 2.0241 | 0.9303% / 1.144% | 0.46386× | -115.6% | standard |
| 2048† | 2048‡ | 7.4116 | 0.4742% / 0.6423% | Strip | 384 | 2.9309 | 0.9506% / 1.137% | 0.39544× | -152.9% | standard |
| 4096† | 4096‡ | 7.4506 | 0.4742% / 0.6423% | Strip | 384 | 5.9086 | 0.941% / 1.142% | 0.79303× | -26.1% | standard |
| 8192† | 8192‡ | 11.87 | 0.4742% / 0.6423% | Strip | 384 | 19.615 | 0.946% / 1.14% | 1.6525× | +39.49% | model |
| 16384† | 16384‡ | 30.108 | 0.4742% / 0.6423% | Strip | 384 | 72.384 | 0.9435% / 1.141% | 2.4041× | +58.41% | model |
| 32768† | 32768‡ | 98.246 | 0.4742% / 0.6423% | Strip | 384 | 287.16 | 0.9448% / 1.14% | 2.9229× | +65.79% | model |

![Navier–Stokes 2D · double shear · Bank · Bank evaluated at every output point](figures/shear-direct.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 12 | 5 | 256 | 0.11199 | 4.049 | 0.1664 | 0 | 0.17444 | 4.461 | 2.815% | model 3.6 | 0.6893% | — | 0.6893% | 0.7378% | 0 | 0 | met |
| Bank | 512 | 12 | 5 | 512 | 0.12452 | 4.0321 | 0.21932 | 0 | 0.22883 | 4.3432 | 0.9725% | model 3.6 | 0.4747% | 0.456% | 0.4747% | 0.6473% | 0 | 0 | met |
| Bank | 1024 | 12 | 5 | 1024 | 0.11026 | 3.9322 | 0.28636 | 0 | 0.29646 | 4.3635 | 0.5636% | model 3.6 | 0.4742% | 0.473% | 0.4742% | 0.6423% | 0 | 0 | met |
| Bank | 2048† | 12 | 5 | 2048 | 0.098681 | 3.678 | 3.7018 | 0 | 3.7258 | 7.4116 | 1.225% | model 3.6 | 0.4742% | 0.4667% | 0.4742% | 0.6423% | 0 | 0 | met |
| Bank | 4096† | 12 | 5 | 4096 | 0.096311 | 3.5022 | 3.839 | 0 | 3.8635 | 7.4506 | 0.1529% | model 3.6 | 0.4742% | 0.4701% | 0.4742% | 0.6423% | 0 | 0 | met |
| Bank | 8192† | 12 | 5 | 8192 | 0.09673 | 3.6103 | 8.1918 | 0 | 8.3855 | 11.87 | 1.876% | model 3.6 | 0.4742% | 0.4684% | 0.4742% | 0.6423% | 0 | 0 | met |
| Bank | 16384† | 12 | 5 | 16384 | 0.10993 | 3.8605 | 26.157 | 0 | 26.35 | 30.108 | 0.7045% | model 3.6 | 0.4742% | 0.4692% | 0.4742% | 0.6423% | 0 | 0 | met |
| Bank | 32768† | 12 | 5 | 32768 | 0.10183 | 3.6976 | 94.473 | 0 | 94.673 | 98.246 | 0.2299% | model 3.6 | 0.4742% | 0.4688% | 0.4742% | 0.6423% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0099 | -0.0114 to -0.0075 |
| Bank decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6687 | 0.6615 to 0.6694 |
| Bank total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.2948 | 0.2905 to 0.2958 |

## Navier–Stokes 3D · family B

The spectral CN/AB2 reference uses side 256 and 800 nominal steps. The anchor is 128. At the largest output the two sampled lattices have sides 32, 16 and together cover 0.02747% of the nodes. The aligned sample alone covers 0.02441%. All 5 positive output times through $T=0.2$ count. Source, input and output settings are in [the job record](runs/hards_1/archive/output/result.json).

The span uses the bank on side 64. The head uses the larger bank. The span's first direct setting used 147,688 tests, compressed to 320 rows. The least-covered column retained 72.23% of its full energy. The test threshold is relative to the available test space. The models also differ in how they initialize and advance coefficients.

The initial field is ready on each model's working grid (Span on side 64, Head on side 128). Each standard solver receives its own source grid. In the charged comparison both begin at the requested output size.

### Development choices

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Head | cell0007 | 96 | 584 | 10 | 32 / 40 / 128 | 0.4876% / 0.575% | 18.574 | fixed width |
| Span | cell0044 | 80 | 0.98 | 10 | 32 / 40 / 128 | 0.8747% / 0.9929% | 6.1413 | interior |
| Spectral | cell0104 | — | — | 40 | 48 / 56 / 64 | 0.8716% / 0.9489% | 9.4371 | interior |
| FD-FFT | cell0162 | — | — | 60 | 128 / 160 / 192 | 0.6296% / 0.672% | 137.39 | interior |
| FD MG-PCG | cell0220 | — | — | 60 | 128 / 160 / 192 | 0.6296% / 0.672% | 591.78 | interior |
| FD CG | cell0270 | — | — | 80 | 128 | 1.043% / 1.133% | 1234.7 | best miss, excluded |

### Evaluation and replacements

| n | Solver | Dev cell | Source | Steps | ms | Median / worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | Span | cell0044 | 40 | 10 | 7.2317 | 1.146% / 1.236% | above | skipped |
| 128 | Span | cell0037 | 40 | 10 | 7.1233 | 1.267% / 1.397% | above | skipped |
| 128 | Span | cell0052 | 40 | 10 | 7.6671 | 1.107% / 1.204% | above | skipped |
| 128 | Span | cell0031 | 128 | 10 | 8.0287 | 0.9407% / 1.037% | met | used |
| 128 | Spectral | cell0104 | 56 | 40 | 9.4941 | 1.052% / 1.265% | above | skipped |
| 128 | Spectral | cell0105 | 56 | 50 | 11.56 | 0.9908% / 1.255% | met | used |
| 256† | Span | cell0044 | 40 | 10 | 10.045 | 1.092% / 1.153% | above | skipped |
| 256† | Span | cell0037 | 40 | 10 | 9.5704 | 1.175% / 1.319% | above | skipped |
| 256† | Span | cell0052 | 40 | 10 | 10.404 | 1.055% / 1.126% | above | skipped |
| 256† | Span | cell0031 | 128 | 10 | 13.492 | 0.9484% / 1.037% | met | used |
| 256† | Spectral | cell0104 | 56 | 40 | 12.543 | 1.059% / 1.265% | above | skipped |
| 256† | Spectral | cell0105 | 56 | 50 | 14.416 | 0.9908% / 1.255% | met | used |
| 512† | Span | cell0044 | 40 | 10 | 36.896 | 1.106% / 1.197% | above | skipped |
| 512† | Span | cell0037 | 40 | 10 | 36.813 | 1.223% / 1.334% | above | skipped |
| 512† | Span | cell0052 | 40 | 10 | 37.377 | 1.085% / 1.167% | above | skipped |
| 512† | Span | cell0031 | 128 | 10 | 47.682 | 0.9407% / 1.037% | met | used |
| 512† | Spectral | cell0104 | 56 | 40 | 40.61 | 1.052% / 1.265% | above | skipped |
| 512† | Spectral | cell0105 | 56 | 50 | 42.555 | 0.9908% / 1.255% | met | used |

### Own-grid inputs

![Navier–Stokes 3D · family B · Span · Own-grid inputs](figures/hard-transfer-span.png)

![Navier–Stokes 3D · family B · Head · Own-grid inputs](figures/hard-transfer-head.png)

![Navier–Stokes 3D · family B time and error at fixed resolutions](figures/hard-transfer-snapshots.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Span | 128 | 64 | 10 | 128 | 1.4538 | 3.3417 | 3.5391 | 0 | 3.5506 | 8.0287 | 3.952% | model 3 | 0.9407% | 0.9234% | 0.9407% | 1.037% | 1 | 0 | met |
| Span | 256† | 64 | 10 | 128 | 1.3737 | 3.3325 | 3.5483 | 5.6418 | 9.1906 | 13.492 | 2.998% | model 3 | 0.9407% | 0.9484% | 0.9484% | 1.037% | 1 | 0 | met |
| Span | 512† | 64 | 10 | 128 | 1.6683 | 3.3344 | 3.5537 | 39.642 | 43.196 | 47.682 | 1.085% | model 3 | 0.9407% | 0.9355% | 0.9407% | 1.037% | 1 | 0 | met |
| Head | 128 | 96 | 10 | 40 | 3.7893 | 3.7931 | 11.718 | 0.7919 | 12.503 | 19.627 | 2.335% | model 3 | 0.6793% | 0.7013% | 0.7013% | 1.015% | 1 | 0 | met |
| Head | 256† | 96 | 10 | 40 | 4.1167 | 3.7753 | 11.726 | 3.5983 | 15.324 | 22.721 | 2.177% | model 3 | 0.6793% | 0.7052% | 0.7052% | 0.962% | 0 | 0 | met |
| Head | 512† | 96 | 10 | 40 | 4.0325 | 3.8266 | 11.73 | 30.288 | 42.009 | 49.168 | 1.424% | model 3 | 0.6793% | 0.6935% | 0.6935% | 0.9902% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | Spectral | 56 | 50 | direct | 10.674 | 0.891 | 11.56 | 0.9908% | 0.9455% | 0.9908% | 1.255% | 1 | 0 | met |
| 256† | Spectral | 56 | 50 | direct | 10.485 | 3.9309 | 14.416 | 0.9908% | 0.9733% | 0.9908% | 1.255% | 1 | 0 | met |
| 256† | FD-FFT | 160 | 60 | pressure 0, viscous 0 | 130.59 | 6.9621 | 137.55 | 0.7569% | 0.7381% | 0.7569% | 3.092% | 1 | 1 | met |
| 256† | FD MG-PCG | 160 | 60 | pressure 8.02, viscous 3.68 | 563.68 | 7.0136 | 570.72 | 0.7569% | 0.7381% | 0.7569% | 3.092% | 1 | 1 | met |
| 512† | Spectral | 56 | 50 | direct | 10.556 | 31.991 | 42.555 | 0.9908% | 0.964% | 0.9908% | 1.255% | 1 | 0 | met |
| 512† | FD-FFT | 160 | 60 | pressure 0, viscous 0 | 130.53 | 44.439 | 174.95 | 0.7569% | 0.7434% | 0.7569% | 3.092% | 1 | 1 | met |
| 512† | FD MG-PCG | 160 | 60 | pressure 8.02, viscous 3.68 | 563.78 | 44.507 | 608.27 | 0.7569% | 0.7434% | 0.7569% | 3.092% | 1 | 1 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span solve | 128, 256, 512 | -0.0005 | -0.0007 to 0.0019 |
| Span decode | 128, 256, 512 | 0.6008 | 0.6002 to 0.6008 |
| Span total | 128, 256, 512 | 0.4284 | 0.4273 to 0.4346 |
| Head solve | 128, 256, 512 | 0.0021 | -0.0058 to 0.0053 |
| Head decode | 128, 256, 512 | 0.2914 | 0.2906 to 0.2914 |
| Head total | 128, 256, 512 | 0.2208 | 0.2204 to 0.2229 |
| Spectral total | 128, 256, 512 | 0.3134 | 0.3091 to 0.3135 |
| FD-FFT total | — | — | too few sizes |
| FD MG-PCG total | — | — | too few sizes |
| FD CG total | — | — | too few sizes |

### Charged input conversion

| Output n | Bank n | Span ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 128‡ | 8.3987 | 0.9407% / 1.037% | Spectral‡ | 56 | 11.488 | 0.991% / 1.255% | 1.3678× | +26.89% | model |
| 256† | 128‡ | 13.618 | 0.9484% / 1.037% | Spectral‡ | 56 | 15.164 | 0.9908% / 1.255% | 1.1135× | +10.2% | model |
| 512† | 128‡ | 47.347 | 0.9407% / 1.037% | Spectral‡ | 56 | 42.833 | 0.9908% / 1.255% | 0.90468× | -10.54% | standard |

![Navier–Stokes 3D · family B · Span · Charged input conversion](figures/hard-restriction-span.png)

| Output n | Bank n | Head ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 40 | 19.465 | 0.7013% / 1.015% | Spectral‡ | 56 | 11.488 | 0.991% / 1.255% | 0.59017× | -69.44% | standard |
| 256† | 40 | 22.641 | 0.7052% / 0.962% | Spectral‡ | 56 | 15.164 | 0.9908% / 1.255% | 0.66975× | -49.31% | standard |
| 512† | 40 | 49.825 | 0.6935% / 0.9902% | Spectral‡ | 56 | 42.833 | 0.9908% / 1.255% | 0.85969× | -16.32% | standard |

![Navier–Stokes 3D · family B · Head · Charged input conversion](figures/hard-restriction-head.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Span | 128 | 64 | 10 | 128 | 1.7834 | 3.331 | 3.553 | 0 | 3.5649 | 8.3987 | 3.342% | model 3 | 0.9407% | 0.9234% | 0.9407% | 1.037% | 1 | 0 | met |
| Span | 256† | 64 | 10 | 128 | 1.6401 | 3.3408 | 3.5498 | 5.6438 | 9.1924 | 13.618 | 4.08% | model 3 | 0.9407% | 0.9484% | 0.9484% | 1.037% | 1 | 0 | met |
| Span | 512† | 64 | 10 | 128 | 1.3632 | 3.553 | 3.703 | 39.629 | 43.332 | 47.347 | 1.904% | model 3 | 0.9407% | 0.9355% | 0.9407% | 1.037% | 1 | 0 | met |
| Head | 128 | 96 | 10 | 40 | 3.8182 | 3.7697 | 11.717 | 0.77942 | 12.494 | 19.465 | 3.168% | model 3 | 0.6793% | 0.7013% | 0.7013% | 1.015% | 1 | 0 | met |
| Head | 256† | 96 | 10 | 40 | 4.3126 | 3.806 | 11.736 | 3.6001 | 15.336 | 22.641 | 3.595% | model 3 | 0.6793% | 0.7052% | 0.7052% | 0.962% | 0 | 0 | met |
| Head | 512† | 96 | 10 | 40 | 4.2076 | 3.7881 | 11.736 | 30.266 | 41.995 | 49.825 | 0.3339% | model 3 | 0.6793% | 0.6935% | 0.6935% | 0.9902% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | Spectral | 56 | 50 | direct | 10.608 | 0.87858 | 11.488 | 0.991% | 0.9449% | 0.991% | 1.255% | 1 | 0 | met |
| 256† | Spectral | 56 | 50 | direct | 11.251 | 3.9174 | 15.164 | 0.9908% | 0.9733% | 0.9908% | 1.255% | 1 | 0 | met |
| 256† | FD-FFT | 160 | 60 | pressure 0, viscous 0 | 131.34 | 6.962 | 138.28 | 0.757% | 0.7379% | 0.757% | 3.031% | 1 | 1 | met |
| 256† | FD MG-PCG | 160 | 60 | pressure 8.02, viscous 3.68 | 565.49 | 7.0293 | 572.49 | 0.757% | 0.7379% | 0.757% | 3.031% | 1 | 1 | met |
| 512† | Spectral | 56 | 50 | direct | 10.736 | 32.073 | 42.833 | 0.9908% | 0.964% | 0.9908% | 1.255% | 1 | 0 | met |
| 512† | FD-FFT | 160 | 60 | pressure 0, viscous 0 | 139.91 | 44.463 | 184.35 | 0.7569% | 0.7434% | 0.7569% | 3.081% | 1 | 1 | met |
| 512† | FD MG-PCG | 160 | 60 | pressure 8.02, viscous 3.68 | 572.76 | 44.558 | 617.34 | 0.7569% | 0.7434% | 0.7569% | 3.081% | 1 | 1 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span solve | 128, 256, 512 | 0.0155 | 0.0029 to 0.0194 |
| Span decode | 128, 256, 512 | 0.6006 | 0.6006 to 0.6009 |
| Span total | 128, 256, 512 | 0.4158 | 0.4150 to 0.4160 |
| Head solve | 128, 256, 512 | 0.0012 | -0.0001 to 0.0029 |
| Head decode | 128, 256, 512 | 0.2915 | 0.2910 to 0.2917 |
| Head total | 128, 256, 512 | 0.2260 | 0.2234 to 0.2275 |
| Spectral total | 128, 256, 512 | 0.3164 | 0.3160 to 0.3168 |
| FD-FFT total | — | — | too few sizes |
| FD MG-PCG total | — | — | too few sizes |
| FD CG total | — | — | too few sizes |

### Bank evaluated at every output point

| Output n | Bank n | Span ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 128‡ | 8.2379 | 0.9407% / 1.037% | Spectral‡ | 56 | 11.56 | 0.9908% / 1.255% | 1.4033× | +28.74% | model |
| 256† | 256‡ | 19.852 | 0.9484% / 1.037% | Spectral‡ | 56 | 14.416 | 0.9908% / 1.255% | 0.72616× | -37.71% | standard |
| 512† | 512‡ | 114.58 | 0.9407% / 1.037% | Spectral‡ | 56 | 42.555 | 0.9908% / 1.255% | 0.37139× | -169.3% | standard |

![Navier–Stokes 3D · family B · Span · Bank evaluated at every output point](figures/hard-direct-span.png)

| Output n | Bank n | Head ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 128 | 17.51 | 0.3797% / 0.4997% | Spectral‡ | 56 | 11.56 | 0.9908% / 1.255% | 0.66021× | -51.47% | standard |
| 256† | 256 | 32.615 | 0.3797% / 0.4997% | Spectral‡ | 56 | 14.416 | 0.9908% / 1.255% | 0.442× | -126.2% | standard |
| 512† | 512 | 126.83 | 0.3797% / 0.4997% | Spectral‡ | 56 | 42.555 | 0.9908% / 1.255% | 0.33553× | -198% | standard |

![Navier–Stokes 3D · family B · Head · Bank evaluated at every output point](figures/hard-direct-head.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Span | 128 | 64 | 10 | 128 | 1.6237 | 3.3395 | 3.5482 | 0 | 3.5598 | 8.2379 | 3.461% | model 3 | 0.9407% | 0.9234% | 0.9407% | 1.037% | 1 | 0 | met |
| Span | 256† | 64 | 10 | 256 | 1.6936 | 3.3337 | 15.277 | 0 | 15.288 | 19.852 | 2.331% | model 3 | 0.9407% | 0.9484% | 0.9484% | 1.037% | 1 | 0 | met |
| Span | 512† | 64 | 10 | 512 | 1.3133 | 3.3424 | 110.29 | 0 | 110.3 | 114.58 | 0.3299% | model 3 | 0.9407% | 0.9355% | 0.9407% | 1.037% | 1 | 0 | met |
| Head | 128 | 96 | 10 | 128 | 3.8497 | 3.8117 | 10.273 | 0 | 10.285 | 17.51 | 2.494% | model 3 | 0.3797% | 0.3664% | 0.3797% | 0.4997% | 0 | 0 | met |
| Head | 256† | 96 | 10 | 256 | 4.0449 | 3.8065 | 25.325 | 0 | 25.338 | 32.615 | 1.76% | model 3 | 0.3797% | 0.3756% | 0.3797% | 0.4997% | 0 | 0 | met |
| Head | 512† | 96 | 10 | 512 | 4.2409 | 3.8159 | 119.4 | 0 | 119.42 | 126.83 | 0.5079% | model 3 | 0.3797% | 0.3709% | 0.3797% | 0.4997% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span solve | 128, 256, 512 | 0.0002 | -0.0098 to 0.0051 |
| Span decode | 128, 256, 512 | 0.8256 | 0.8251 to 0.8260 |
| Span total | 128, 256, 512 | 0.6330 | 0.6313 to 0.6354 |
| Head solve | 128, 256, 512 | 0.0003 | -0.0010 to 0.0010 |
| Head decode | 128, 256, 512 | 0.5896 | 0.5894 to 0.5897 |
| Head total | 128, 256, 512 | 0.4761 | 0.4739 to 0.4769 |

## Vlasov–Poisson 4D · Landau

The spectral Strang reference uses side 64 and 1024 nominal steps. The anchor is 64. At the largest output the two sampled lattices have sides 32, 16 and together cover 0.01619% of the nodes. The aligned sample alone covers 0.01524%. All 2 positive output times through $T=16$ count. Source, input and output settings are in [the job record](runs/landaus_1/archive/output/result.json).

Both methods start from parameters. The stage costs switch to slab delivery at the registered boundary. Error is relative to the perturbation about equilibrium.

### Development choices

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | cell0024 | 16 | 96 | 256 | 48 / 56 / 64 | 0.9892% / 1.023% | 20.84 | interior |
| Spectral Strang | cell0089 | — | — | 56 | 40 / 48 / 56 | 0.8626% / 0.93% | 48.684 | interior |
| Centered Strang | cell0149 | — | — | 56 | 80 / 96 / 112 | 0.9909% / 1.037% | 688.99 | interior |

### Evaluation and replacements

| n | Solver | Dev cell | Source | Steps | ms | Median / worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64† | Bank | cell0024 | 56 | 256 | 21.973 | 1.078% / 1.163% | above | skipped |
| 64† | Bank | cell0012 | 64 | 256 | 20.928 | 0.5294% / 0.6668% | met | used |
| 96† | Bank | cell0024 | 56 | 256 | 23.772 | 1.078% / 1.163% | above | skipped |
| 96† | Bank | cell0012 | 64 | 256 | 24.287 | 0.5294% / 0.6668% | met | used |
| 128† | Bank | cell0024 | 56 | 256 | 29.119 | 1.15% / 1.261% | above | skipped |
| 128† | Bank | cell0012 | 64 | 256 | 29.727 | 0.5483% / 0.6899% | met | used |
| 160† | Bank | cell0024 | 56 | 256 | 38.413 | 1.078% / 1.163% | above | skipped |
| 160† | Bank | cell0012 | 64 | 256 | 39.561 | 0.5367% / 0.6752% | met | used |
| 192† | Bank | cell0024 | 56 | 256 | 46.327 | 1.248% / 1.346% | above | skipped |
| 192† | Bank | cell0012 | 64 | 256 | 45.936 | 0.5543% / 0.6977% | met | used |
| 224† | Bank | cell0024 | 56 | 256 | 63.125 | 1.106% / 1.222% | above | skipped |
| 224† | Bank | cell0012 | 64 | 256 | 61.796 | 0.5456% / 0.6863% | met | used |
| 256† | Bank | cell0024 | 56 | 256 | 80.059 | 1.078% / 1.163% | above | skipped |
| 256† | Bank | cell0012 | 64 | 256 | 80.049 | 0.5386% / 0.6775% | met | used |
| 288† | Bank | cell0024 | 56 | 256 | 114.72 | 1.078% / 1.163% | above | skipped |
| 288† | Bank | cell0012 | 64 | 256 | 118.42 | 0.5334% / 0.6712% | met | used |

### Own-grid inputs

![Vlasov–Poisson 4D · Landau · Bank · Own-grid inputs](figures/landau-transfer.png)

![Vlasov–Poisson 4D · Landau time and error at fixed resolutions](figures/landau-transfer-snapshots.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 64† | 16 | 256 | 64 | 0.066523 | 19.527 | 1.3332 | 0 | 1.3416 | 20.928 | 0.03049% | model 2 | 0.5294% | 0.5293% | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 96† | 16 | 256 | 64 | 0.068084 | 19.63 | 1.3333 | 3.2877 | 4.6201 | 24.287 | 0.1302% | model 2 | 0.5294% | 0.5158% | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 128† | 16 | 256 | 64 | 0.075121 | 19.762 | 1.3497 | 8.8571 | 10.203 | 29.727 | 1.053% | model 2 | 0.5294% | 0.5483% | 0.5483% | 0.6899% | 0 | 0 | met |
| Bank | 160† | 16 | 256 | 64 | 0.074891 | 19.575 | 1.3445 | 18.438 | 19.786 | 39.561 | 0.3166% | model 2 | 0.5294% | 0.5367% | 0.5367% | 0.6752% | 0 | 0 | met |
| Bank | 192† | 16 | 256 | 64 | 0.064285 | 19.572 | 1.3225 | 25.116 | 26.453 | 45.936 | 0.3342% | model 2 | 0.5294% | 0.5543% | 0.5543% | 0.6977% | 0 | 0 | met |
| Bank | 224† | 16 | 256 | 64 | 0.065361 | 19.635 | 1.3242 | 40.857 | 42.181 | 61.796 | 0.1386% | model 2 | 0.5294% | 0.5456% | 0.5456% | 0.6863% | 0 | 0 | met |
| Bank | 256† | 16 | 256 | 64 | 0.066296 | 19.266 | 1.3329 | 59.441 | 60.796 | 80.049 | 0.09954% | model 2 | 0.5294% | 0.5386% | 0.5386% | 0.6775% | 0 | 0 | met |
| Bank | 288† | 16 | 256 | 64 | 0.066225 | 19.599 | 1.3182 | 97.348 | 98.661 | 118.42 | 0.08272% | model 2 | 0.5294% | 0.5334% | 0.5334% | 0.6712% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64† | Spectral Strang | 48 | 56 | direct | 47.762 | 0.75636 | 48.523 | 0.7278% | 0.7278% | 0.7278% | 0.7706% | 0 | 0 | met |
| 96† | Spectral Strang | 48 | 56 | direct | 47.435 | 2.6796 | 50.124 | 0.7278% | 0.725% | 0.7278% | 0.7706% | 0 | 0 | met |
| 96† | Centered Strang | 96 | 56 | direct | 688.58 | 0 | 688.58 | 0.837% | 0.8916% | 0.8916% | 0.9243% | 0 | 0 | met |
| 128† | Spectral Strang | 48 | 56 | direct | 48.076 | 7.8324 | 55.901 | 0.7278% | 0.732% | 0.732% | 0.775% | 0 | 0 | met |
| 128† | Centered Strang | 96 | 56 | direct | 696.22 | 12.393 | 708.63 | 0.837% | 0.7629% | 0.837% | 0.851% | 0 | 0 | met |
| 160† | Spectral Strang | 48 | 56 | direct | 47.813 | 16.17 | 63.982 | 0.7278% | 0.7297% | 0.7297% | 0.7725% | 0 | 0 | met |
| 160† | Centered Strang | 96 | 56 | direct | 695.84 | 25.644 | 721.48 | 0.837% | 0.8052% | 0.837% | 0.851% | 0 | 0 | met |
| 192† | Spectral Strang | 48 | 56 | direct | 47.423 | 18.251 | 65.623 | 0.7278% | 0.7329% | 0.7329% | 0.776% | 0 | 0 | met |
| 192† | Centered Strang | 96 | 56 | direct | 695.73 | 47.831 | 743.61 | 0.837% | 0.7443% | 0.837% | 0.851% | 0 | 0 | met |
| 224† | Spectral Strang | 48 | 56 | direct | 47.759 | 31.763 | 79.474 | 0.7278% | 0.7315% | 0.7315% | 0.7744% | 0 | 0 | met |
| 224† | Centered Strang | 96 | 56 | direct | 696.17 | 71.911 | 768.21 | 0.837% | 0.772% | 0.837% | 0.851% | 0 | 0 | met |
| 256† | Spectral Strang | 48 | 56 | direct | 47.846 | 46.887 | 94.733 | 0.7278% | 0.7301% | 0.7301% | 0.7729% | 0 | 0 | met |
| 256† | Centered Strang | 96 | 56 | direct | 695.79 | 98.84 | 794.65 | 0.837% | 0.7972% | 0.837% | 0.851% | 0 | 0 | met |
| 288† | Spectral Strang | 48 | 56 | direct | 47.794 | 75.816 | 123.68 | 0.7278% | 0.7289% | 0.7289% | 0.7717% | 0 | 0 | met |
| 288† | Centered Strang | 96 | 56 | direct | 696.28 | 174.52 | 870.8 | 0.837% | 0.8187% | 0.837% | 0.851% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve · below 192 | 64, 96, 128, 160 | 0.0015 | 0.0006 to 0.0020 |
| Bank solve · 192 and up | 192, 224, 256, 288 | -0.0031 | -0.0083 to 0.0013 |
| Bank decode · below 192 | 64, 96, 128, 160 | 0.7311 | 0.7311 to 0.7321 |
| Bank decode · 192 and up | 192, 224, 256, 288 | 0.7958 | 0.7958 to 0.7966 |
| Bank total · below 192 | 64, 96, 128, 160 | 0.1675 | 0.1669 to 0.1688 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.5697 | 0.5674 to 0.5699 |
| Spectral Strang total · below 192 | 64, 96, 128, 160 | 0.0733 | 0.0721 to 0.0737 |
| Spectral Strang total · 192 and up | 192, 224, 256, 288 | 0.3815 | 0.3796 to 0.3815 |
| Centered Strang total · below 192 | 96, 128, 160 | 0.0229 | 0.0221 to 0.0230 |
| Centered Strang total · 192 and up | 192, 224, 256, 288 | 0.0922 | 0.0921 to 0.0926 |

### Bank evaluated at every output point

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 32 | 20.074 | 0.5294% / 0.6668% | — | — | — | — | — | — | standard miss |
| 64† | 64‡ | 20.951 | 0.5294% / 0.6668% | Spectral Strang | 48 | 48.523 | 0.7278% / 0.7706% | 2.316× | +56.82% | model |
| 96† | 96‡ | 22.445 | 0.9772% / 1.077% | Spectral Strang | 48 | 50.124 | 0.7278% / 0.7706% | 2.2332× | +55.22% | model |
| 128† | 128‡ | 26.806 | 0.6342% / 0.7574% | Spectral Strang | 48 | 55.901 | 0.732% / 0.775% | 2.0854× | +52.05% | model |
| 160† | 160‡ | 34.946 | 1.242% / 1.319% | Spectral Strang | 48 | 63.982 | 0.7297% / 0.7725% | — | — | model miss |
| 192† | 192‡ | 37.007 | 1.079% / 1.157% | Spectral Strang | 48 | 65.623 | 0.7329% / 0.776% | — | — | model miss |
| 224† | 224‡ | 51.026 | 0.7884% / 0.8963% | Spectral Strang | 48 | 79.474 | 0.7315% / 0.7744% | 1.5575× | +35.8% | model |
| 256† | 256‡ | 76.759 | 1.284% / 1.361% | Spectral Strang | 48 | 94.733 | 0.7301% / 0.7729% | — | — | model miss |
| 288† | 288‡ | 102.54 | 0.953% / 1.042% | Spectral Strang | 48 | 123.68 | 0.7289% / 0.7717% | 1.2062× | +17.09% | model |

![Vlasov–Poisson 4D · Landau · Bank · Bank evaluated at every output point](figures/landau-direct.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 16 | 256 | 32 | 0.065738 | 19.503 | 0.52958 | 0 | 0.53803 | 20.074 | 0.1603% | model 2 | 0.5294% | — | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 64† | 16 | 256 | 64 | 0.065557 | 19.675 | 1.3321 | 0 | 1.3402 | 20.951 | 0.6198% | model 2 | 0.5294% | 0.5293% | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 96† | 16 | 256 | 96 | 0.071341 | 19.474 | 3.0435 | 0 | 3.052 | 22.445 | 0.6812% | model 2 | 0.5294% | 0.9772% | 0.9772% | 1.077% | 1 | 0 | met |
| Bank | 128† | 16 | 256 | 128 | 0.068205 | 19.673 | 7.0154 | 0 | 7.0244 | 26.806 | 0.1525% | model 2 | 0.5294% | 0.6342% | 0.6342% | 0.7574% | 0 | 0 | met |
| Bank | 160† | 16 | 256 | 160 | 0.066292 | 19.531 | 15.49 | 0 | 15.498 | 34.946 | 0.4279% | model 2 | 0.5294% | 1.242% | 1.242% | 1.319% | 3 | 0 | above |
| Bank | 192† | 16 | 256 | 192 | 0.064637 | 19.663 | 17.332 | 0 | 17.498 | 37.007 | 0.5919% | model 2 | 0.5294% | 1.079% | 1.079% | 1.157% | 3 | 0 | above |
| Bank | 224† | 16 | 256 | 224 | 0.06586 | 19.727 | 31.287 | 0 | 31.446 | 51.026 | 0.417% | model 2 | 0.5294% | 0.7884% | 0.7884% | 0.8963% | 0 | 0 | met |
| Bank | 256† | 16 | 256 | 256 | 0.063491 | 19.548 | 57.221 | 0 | 57.395 | 76.759 | 0.323% | model 2 | 0.5294% | 1.284% | 1.284% | 1.361% | 3 | 0 | above |
| Bank | 288† | 16 | 256 | 288 | 0.063473 | 19.604 | 82.886 | 0 | 83.051 | 102.54 | 0.173% | model 2 | 0.5294% | 0.953% | 0.953% | 1.042% | 1 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve · below 192 | 32, 64, 96, 128, 160 | 0.0003 | -0.0009 to 0.0008 |
| Bank solve · 192 and up | 192, 224, 256, 288 | -0.0033 | -0.0065 to -0.0025 |
| Bank decode · below 192 | 32, 64, 96, 128, 160 | 0.5101 | 0.5097 to 0.5105 |
| Bank decode · 192 and up | 192, 224, 256, 288 | 0.9784 | 0.9780 to 0.9785 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.0758 | 0.0750 to 0.0760 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.6402 | 0.6386 to 0.6412 |

## Vlasov–Poisson 4D · two-stream

The spectral Strang reference uses side 64 and 1024 nominal steps. The anchor is 64. At the largest output the two sampled lattices have sides 32, 16 and together cover 0.01619% of the nodes. The aligned sample alone covers 0.01524%. All 2 positive output times through $T=16$ count. Source, input and output settings are in [the job record](runs/streams_1/archive/output/result.json).

Both methods start from parameters. The stage costs switch to slab delivery at the registered boundary. Error is relative to the perturbation about equilibrium.

### Development choices

| Solver | First choice | Width | Rule | Nominal steps | Lower / source / higher n | Dev median / worst* | Dev ms | Menu position |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | cell0015 | 12 | 96 | 128 | 30 / 32 / 64 | 0.7271% / 0.8378% | 12.142 | interior |
| Spectral Strang | cell0086 | — | — | 80 | 30 / 32 / 36 | 0.9807% / 1.092% | 18.185 | interior |
| Centered Strang | cell0154 | — | — | 48 | 112 / 128 / 144 | 0.6951% / 0.7561% | 1717.8 | interior |

### Evaluation and replacements

| n | Solver | Dev cell | Source | Steps | ms | Median / worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64† | Spectral Strang | cell0086 | 32 | 80 | 18.269 | 1.074% / 1.124% | above | skipped |
| 64† | Spectral Strang | cell0087 | 32 | 96 | 21.695 | 0.8945% / 0.9469% | met | used |
| 96† | Spectral Strang | cell0086 | 32 | 80 | 19.802 | 1.019% / 1.062% | above | skipped |
| 96† | Spectral Strang | cell0087 | 32 | 96 | 23.239 | 0.8269% / 0.8717% | met | used |
| 160† | Spectral Strang | cell0086 | 32 | 80 | 31.724 | 1.052% / 1.098% | above | skipped |
| 160† | Spectral Strang | cell0087 | 32 | 96 | 34.974 | 0.8681% / 0.9174% | met | used |
| 256† | Spectral Strang | cell0086 | 32 | 80 | 50.765 | 1.04% / 1.085% | above | skipped |
| 256† | Spectral Strang | cell0087 | 32 | 96 | 53.87 | 0.854% / 0.9016% | met | used |
| 288† | Spectral Strang | cell0086 | 32 | 80 | 76.481 | 1.067% / 1.115% | above | skipped |
| 288† | Spectral Strang | cell0087 | 32 | 96 | 79.724 | 0.8861% / 0.9374% | met | used |

### Own-grid inputs

![Vlasov–Poisson 4D · two-stream · Bank · Own-grid inputs](figures/stream-transfer.png)

![Vlasov–Poisson 4D · two-stream time and error at fixed resolutions](figures/stream-transfer-snapshots.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 12 | 128 | 32 | 0.066194 | 11.812 | 0.51623 | 0 | 0.52434 | 12.56 | 1.257% | model 2.93 | 0.7484% | — | 0.7484% | 0.8073% | 0 | 0 | met |
| Bank | 64† | 12 | 128 | 32 | 0.065418 | 11.589 | 0.52093 | 0.56589 | 1.0899 | 12.653 | 0.7225% | model 2.93 | 0.7484% | 0.8168% | 0.8168% | 0.8263% | 0 | 0 | met |
| Bank | 96† | 12 | 128 | 32 | 0.067363 | 11.902 | 0.53049 | 2.1039 | 2.6335 | 14.346 | 1.788% | model 2.93 | 0.7484% | 0.768% | 0.768% | 0.8283% | 0 | 0 | met |
| Bank | 128† | 12 | 128 | 32 | 0.063499 | 11.781 | 0.51232 | 6.9658 | 7.4806 | 19.485 | 0.8205% | model 2.93 | 0.7484% | 0.7254% | 0.7484% | 0.8073% | 0 | 0 | met |
| Bank | 160† | 12 | 128 | 32 | 0.066648 | 11.887 | 0.51544 | 13.856 | 14.369 | 26.224 | 0.3751% | model 2.93 | 0.7484% | 0.7832% | 0.7832% | 0.8073% | 0 | 0 | met |
| Bank | 192† | 12 | 128 | 32 | 0.063994 | 11.896 | 0.5212 | 11.699 | 12.218 | 24.083 | 0.3901% | model 2.93 | 0.7484% | 0.7196% | 0.7484% | 0.8073% | 0 | 0 | met |
| Bank | 224† | 12 | 128 | 32 | 0.063641 | 11.943 | 0.51413 | 23.927 | 24.435 | 36.273 | 0.4642% | model 2.93 | 0.7484% | 0.7284% | 0.7484% | 0.8073% | 0 | 0 | met |
| Bank | 256† | 12 | 128 | 32 | 0.067994 | 11.935 | 0.52392 | 32.731 | 33.256 | 45.242 | 0.03705% | model 2.93 | 0.7484% | 0.7663% | 0.7663% | 0.8073% | 0 | 0 | met |
| Bank | 288† | 12 | 128 | 32 | 0.071054 | 12.366 | 0.53637 | 58.68 | 59.226 | 71.467 | 0.2748% | model 2.93 | 0.7484% | 0.805% | 0.805% | 0.8127% | 0 | 0 | met |

| n | Standard | Source n | Steps | Iterations/step | Solve | Lift | Total | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | Spectral Strang | 32 | 80 | direct | 17.866 | 0 | 17.866 | 0.8242% | — | 0.8242% | 0.8391% | 0 | 0 | met |
| 64† | Spectral Strang | 32 | 96 | direct | 21.11 | 0.58804 | 21.695 | 0.5711% | 0.8945% | 0.8945% | 0.9469% | 0 | 0 | met |
| 96† | Spectral Strang | 32 | 96 | direct | 21.103 | 2.1208 | 23.239 | 0.5711% | 0.8269% | 0.8269% | 0.8717% | 0 | 0 | met |
| 128† | Spectral Strang | 32 | 80 | direct | 17.817 | 7.0003 | 24.817 | 0.8242% | 0.9548% | 0.9548% | 0.9887% | 0 | 0 | met |
| 128† | Centered Strang | 128 | 48 | direct | 1718.1 | 0 | 1718.1 | 0.7458% | 0.7349% | 0.7458% | 0.7729% | 0 | 0 | met |
| 160† | Spectral Strang | 32 | 96 | direct | 20.991 | 13.983 | 34.974 | 0.5711% | 0.8681% | 0.8681% | 0.9174% | 0 | 0 | met |
| 160† | Centered Strang | 128 | 48 | direct | 1707.5 | 38.913 | 1746.3 | 0.7458% | 0.741% | 0.7458% | 0.7729% | 0 | 0 | met |
| 192† | Spectral Strang | 32 | 80 | direct | 17.762 | 11.681 | 29.43 | 0.8242% | 0.8902% | 0.8902% | 0.9151% | 0 | 0 | met |
| 192† | Centered Strang | 128 | 48 | direct | 1707.6 | 84.14 | 1791.7 | 0.7458% | 0.7324% | 0.7458% | 0.7729% | 0 | 0 | met |
| 224† | Spectral Strang | 32 | 80 | direct | 17.725 | 23.936 | 41.668 | 0.8242% | 0.9823% | 0.9823% | 1.02% | 1 | 0 | met |
| 224† | Centered Strang | 128 | 48 | direct | 1707.5 | 118.3 | 1825.5 | 0.7458% | 0.7362% | 0.7458% | 0.7729% | 0 | 0 | met |
| 256† | Spectral Strang | 32 | 96 | direct | 21.148 | 32.743 | 53.87 | 0.5711% | 0.854% | 0.854% | 0.9016% | 0 | 0 | met |
| 256† | Centered Strang | 128 | 48 | direct | 1707.4 | 156.57 | 1864 | 0.7458% | 0.7399% | 0.7458% | 0.7729% | 0 | 0 | met |
| 288† | Spectral Strang | 32 | 96 | direct | 21.078 | 58.596 | 79.724 | 0.5711% | 0.8861% | 0.8861% | 0.9374% | 0 | 0 | met |
| 288† | Centered Strang | 128 | 48 | direct | 1707.5 | 240.58 | 1948.1 | 0.7458% | 0.7431% | 0.7458% | 0.7729% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve · below 192 | 32, 64, 96, 128, 160 | 0.0014 | -0.0028 to 0.0035 |
| Bank solve · 192 and up | 192, 224, 256, 288 | 0.0206 | 0.0119 to 0.0385 |
| Bank decode · below 192 | 32, 64, 96, 128, 160 | 0.5157 | 0.5155 to 0.5166 |
| Bank decode · 192 and up | 192, 224, 256, 288 | 0.9340 | 0.9337 to 0.9346 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.1060 | 0.1054 to 0.1064 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.6420 | 0.6377 to 0.6462 |
| Spectral Strang total · below 192 | 32, 64, 96, 128, 160 | 0.0874 | 0.0871 to 0.0877 |
| Spectral Strang total · 192 and up | 192, 224, 256, 288 | 0.5981 | 0.5973 to 0.5993 |
| Centered Strang total · below 192 | — | — | too few sizes |
| Centered Strang total · 192 and up | 192, 224, 256, 288 | 0.0495 | 0.0494 to 0.0498 |

### Bank evaluated at every output point

| Output n | Bank n | Bank ms | Model median / worst* | Standard | Source n | Standard ms | Standard median / worst* | Ratio | Margin | Faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 32 | 12.604 | 0.7484% / 0.8073% | Spectral Strang | 32 | 17.866 | 0.8242% / 0.8391% | 1.4175× | +29.45% | model |
| 64† | 64 | 12.815 | 0.7484% / 0.8073% | Spectral Strang‡ | 32 | 21.695 | 0.8945% / 0.9469% | 1.693× | +40.93% | model |
| 96† | 96 | 14.583 | 0.8385% / 0.8986% | Spectral Strang‡ | 32 | 23.239 | 0.8269% / 0.8717% | 1.5936× | +37.25% | model |
| 128† | 128 | 18.557 | 0.7678% / 0.8239% | Spectral Strang | 32 | 24.817 | 0.9548% / 0.9887% | 1.3373× | +25.22% | model |
| 160† | 160 | 27.01 | 0.8487% / 0.9008% | Spectral Strang‡ | 32 | 34.974 | 0.8681% / 0.9174% | 1.2949× | +22.77% | model |
| 192† | 192 | 28.971 | 0.7547% / 0.8098% | Spectral Strang | 32 | 29.43 | 0.8902% / 0.9151% | 1.0159× | +1.561% | model |
| 224† | 224 | 42.761 | 0.798% / 0.8528% | Spectral Strang | 32 | 41.668 | 0.9823% / 1.02% | 0.97445× | -2.622% | standard |
| 256† | 256 | 68.498 | 0.8591% / 0.9107% | Spectral Strang‡ | 32 | 53.87 | 0.854% / 0.9016% | 0.78646× | -27.15% | standard |
| 288† | 288 | 94.56 | 0.8017% / 0.8565% | Spectral Strang‡ | 32 | 79.724 | 0.8861% / 0.9374% | 0.8431× | -18.61% | standard |

![Vlasov–Poisson 4D · two-stream · Bank · Bank evaluated at every output point](figures/stream-direct.png)

| Model | n | Width | Steps | Bank n | Encode | Solve | Source decode | Lift | Decode | Total | Gap | Iterations/step | Aligned* | Shifted* | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 12 | 128 | 32 | 0.06475 | 11.984 | 0.50785 | 0 | 0.51532 | 12.604 | 0.3118% | model 2.93 | 0.7484% | — | 0.7484% | 0.8073% | 0 | 0 | met |
| Bank | 64† | 12 | 128 | 64 | 0.066851 | 11.552 | 1.3315 | 0 | 1.3396 | 12.815 | 1.12% | model 2.93 | 0.7484% | 0.7481% | 0.7484% | 0.8073% | 0 | 0 | met |
| Bank | 96† | 12 | 128 | 96 | 0.065676 | 11.475 | 3.0355 | 0 | 3.0435 | 14.583 | 0.007776% | model 2.93 | 0.7484% | 0.8385% | 0.8385% | 0.8986% | 0 | 0 | met |
| Bank | 128† | 12 | 128 | 128 | 0.065756 | 11.632 | 6.926 | 0 | 6.9345 | 18.557 | 0.4056% | model 2.93 | 0.7484% | 0.7678% | 0.7678% | 0.8239% | 0 | 0 | met |
| Bank | 160† | 12 | 128 | 160 | 0.06741 | 11.524 | 15.427 | 0 | 15.435 | 27.01 | 0.0642% | model 2.93 | 0.7484% | 0.8487% | 0.8487% | 0.9008% | 0 | 0 | met |
| Bank | 192† | 12 | 128 | 192 | 0.064005 | 11.57 | 17.305 | 0 | 17.481 | 28.971 | 0.4959% | model 2.93 | 0.7484% | 0.7547% | 0.7547% | 0.8098% | 0 | 0 | met |
| Bank | 224† | 12 | 128 | 224 | 0.063748 | 11.418 | 31.246 | 0 | 31.412 | 42.761 | 0.3102% | model 2.93 | 0.7484% | 0.798% | 0.798% | 0.8528% | 0 | 0 | met |
| Bank | 256† | 12 | 128 | 256 | 0.067759 | 11.694 | 56.714 | 0 | 56.884 | 68.498 | 0.2153% | model 2.93 | 0.7484% | 0.8591% | 0.8591% | 0.9107% | 0 | 0 | met |
| Bank | 288† | 12 | 128 | 288 | 0.070656 | 11.574 | 82.863 | 0 | 83.017 | 94.56 | 0.1065% | model 2.93 | 0.7484% | 0.8017% | 0.8017% | 0.8565% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank solve · below 192 | 32, 64, 96, 128, 160 | -0.0054 | -0.0100 to -0.0019 |
| Bank solve · 192 and up | 192, 224, 256, 288 | 0.0045 | -0.0021 to 0.0095 |
| Bank decode · below 192 | 32, 64, 96, 128, 160 | 0.5152 | 0.5130 to 0.5158 |
| Bank decode · 192 and up | 192, 224, 256, 288 | 0.9770 | 0.9765 to 0.9779 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.1051 | 0.1038 to 0.1056 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.7433 | 0.7370 to 0.7489 |

## Original native and fixed-step evidence

These are the original single-lattice measurements. They retain each original reference, implementation and schedule. All errors remain provisional, including every native worst case. The median-only target can allow a worst case above target. The revised verdicts use the new paired jobs. The native and fixed-step plots show the historical standard curves separately. Projected memory is an estimated reservation. A cap reflects the allocated search or timing budget.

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

| Family | Cases | Rejected | Nonfinite | Error above unity | Solver failed | Audit failed | Methods affected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Navier–Stokes 2D · double shear | held-out | 2 | 2 | 0 | 0 | 0 | Spectral, Strip |
| Navier–Stokes 3D · family B | development | 45 | 21 | 24 | 0 | 0 | FD CG, FD MG-PCG, FD-FFT, Spectral |
| Navier–Stokes 3D · family B | held-out | 5 | 3 | 2 | 0 | 0 | FD MG-PCG, FD-FFT, Spectral |
| Vlasov–Poisson 4D · Landau | development | 12 | 0 | 12 | 0 | 0 | Centered Strang, Spectral Strang |
| Vlasov–Poisson 4D · two-stream | development | 12 | 0 | 12 | 0 | 0 | Centered Strang, Spectral Strang |
| Navier–Stokes 2D · double shear · tiled | held-out | 4 | 4 | 0 | 0 | 0 | FD-FFT, Spectral, Strip |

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
- **Native, coarse and continuity** mean solving directly on the output grid, solving on the coarsest qualifying development grid with interpolation charged, and using the earlier nominal step count. The fastest eligible solver is chosen among coarse paths meeting the held-out target.
- **Exponent $\alpha$ and case interval** describe a power fit against total grid count and the range of estimates when whole cases are resampled. These intervals cannot resolve hardware variation or represent the whole population.
- **Attempt, job, state, commit and GPU seconds** identify one isolated run, its scheduler ID, how it ended, the exact source revision and the time for which the graphics processor was allocated. GB uses decimal bytes. An estimated workspace includes temporary arrays. A projected stop is a planning limit.
- **Admitted, rejected, samples, maxima and minima** count validated cells, excluded cells and distinct archived returns used in verification. Maxima bound score or reconstruction differences. Minima measure the smallest score change after deliberately misassigning the case or output time. An affinity warning concerns CPU thread placement.
- **Transfer and direct** distinguish evaluating the bank on a smaller source with interpolation from evaluating it at the requested output size. Source decode is the time before the lift, or transfer to a new grid. Decode includes both. A tile or slab is a strip of the output array.
- **Own grid and charged input** mean the initial field is already on the solver's working grid or it has to be converted from the requested grid inside the clock. A persistence control returns the initial field at all times.
- **Aligned and shifted** refer to a regular subset of grid nodes and another subset displaced from the first. An anchor is the grid used to select settings. A source witness is a higher-resolution or longer-schedule development check. A bracket requires tested alternatives on both sides of the selected setting.
- **Fallback, ratio, margin and tie** mean switching to a replacement after an evaluation miss, standard time divided by model time, the percentage of standard time saved, and a difference inside the timing band. A negative margin means extra time spent. A case interval resamples the same evaluation cases across sizes.
- **Float64 and float32** denote double and single precision. Highest refers to the matrix multiplication setting. SHA256 is a file fingerprint. A cell ID locates the matching raw evidence within one job.
