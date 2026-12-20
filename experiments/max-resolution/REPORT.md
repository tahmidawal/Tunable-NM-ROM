# How far can the solvers go on one H200?

The largest validated outputs were $32768^2$ and $1024^3$ for Burgers, $32768^2$ and $512^3$ for Navier–Stokes, and $288^4$ for both Vlasov–Poisson families. These are full device outputs. Accuracy was checked on a smaller lattice, so the extra points do not establish additional resolved physics.

**The model was faster in 10 of 45 eligible primary comparisons** against the fastest qualifying coarse solver including interpolation. The standard solver was faster in 35. Each comparison covers a single family, model and output grid. Both held-out median errors had to be at most 1%. Their actual errors can differ.

**Decoding took longer than solving at the largest grid for 8 of 8 primary model series.** In the Burgers cube at $n=1024$ the solve took 27.18 ms. Evaluating the fields took 399.99 seconds of the 400.02 seconds per query. The fitted exponents against grid count were 0.0016 for the solve and 1.0030 for decoding. The cost of returning the full grid grew almost linearly with its point count.

12 jobs used 40,864 GPU seconds (11.3511 GPU-hours) of the 60 GPU-hour budget.

![Within-job comparison at each output resolution](figures/overview.png)

Starred errors are provisional because the reference and scoring lattice are finite. A dagger means the output side equals or exceeds the reference side. Empty lists use a dash. Last n is the largest measured, validated model output. Hardware limits may lie beyond it.

| Family and model | Last n | Total ms | Median* | Worst* | Decode first exceeds solve at n | Faster at n | Slower at n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D · Bank | 32768† | 68135 | 0.088% | 0.2885% | 1024 | — | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 |
| Burgers 3D · Bank | 1024† | 400,023 | 0.4042% | 0.6668% | 128 | — | — |
| Navier–Stokes 2D · vortex pair · Bank | 16384† | 252.61 | 0.09171% | 0.09583% | 256 | — | 256, 512, 1024, 2048, 4096, 8192, 16384 |
| Navier–Stokes 2D · double shear · Bank | 16384† | 58.497 | 0.1317% | 0.1378% | 8192 | 8192, 16384 | 512, 1024, 2048, 4096 |
| Navier–Stokes 3D · family B · Span | 512† | 128.15 | 0.7782% | 0.9407% | 128 | 128 | 256, 512 |
| Navier–Stokes 3D · family B · Head | 512† | 143 | 0.1812% | 0.447% | 128 | — | 128, 256, 512 |
| Vlasov–Poisson 4D · Landau · Bank | 288† | 102.8 | 0.5294% | 0.6668% | 224 | — | 32, 64, 96, 128, 160, 192, 224, 256, 288 |
| Vlasov–Poisson 4D · two-stream · Bank | 288† | 96.196 | 0.7744% | 0.81% | 160 | 32, 64, 96, 128, 160, 192, 224 | 256, 288 |
| Navier–Stokes 2D · vortex pair · tiled · Bank | 32768† | 188.04 | 0.09171% | 0.09583% | 8192 | — | 4096, 8192, 16384, 32768 |
| Navier–Stokes 2D · double shear · tiled · Bank | 32768† | 113.91 | 0.1317% | 0.1378% | 16384 | 8192, 16384, 32768 | 4096 |
| Burgers 3D · fresh cases · Bank | 1024† | 408,800 | 0.2683% | 0.5781% | 128 | — | 128, 256, 512, 1024 |

The primary count includes both family B models. It excludes the separate tiled extensions and the fresh-case replication. Each row stands alone. Tiled means that we returned the planar velocity fields in strips to reduce temporary memory. The crossover is the first measured side where decoding was slower than solving. If this occurs at the smallest size, the actual crossing may be earlier.

## Where each solver stopped

| Family | Last eligible native n by solver | First model stop n | Output alone GB | Reason |
| --- | --- | --- | --- | --- |
| Burgers 2D | CC 16384†, UB 16384† | 65536 | 206.16 | projected memory |
| Burgers 3D | CC 512†, UB 512† | — | — | end of ladder |
| Navier–Stokes 2D · vortex pair | Spectral 8192†, FD-FFT 8192†, FD MG-PCG 2048†, FD CG 1024† | 32768 | 103.08 | projected memory |
| Navier–Stokes 2D · double shear | Spectral 8192†, Strip 8192†, FD-FFT 8192†, FD MG-PCG 2048†, FD CG 1024 | 32768 | 103.08 | projected memory |
| Navier–Stokes 3D · family B | Spectral 256†, FD-FFT 512†, FD MG-PCG —, FD CG — | 1024 | 154.62 | projected memory |
| Vlasov–Poisson 4D · Landau | Spectral Strang 192†, Centered Strang 192† | 320 | 167.77 | projected memory |
| Vlasov–Poisson 4D · two-stream | Spectral Strang 192†, Centered Strang 192† | 320 | 167.77 | projected memory |
| Navier–Stokes 2D · vortex pair · tiled | Spectral 8192†, FD-FFT 16384†, FD MG-PCG —, FD CG — | 65536 | 412.32 | projected memory |
| Navier–Stokes 2D · double shear · tiled | Spectral 8192†, Strip 16384†, FD-FFT 16384†, FD MG-PCG —, FD CG — | 65536 | 412.32 | projected memory |

A dash in the native column means no tested setting passed all gates. The final columns show the first omitted model output and its exact array size rounded to GB. A projected stop includes workspace. The per-problem tables itemize those reservations and separate them from time and search limits.

## How to read the comparisons

The [registered design](DESIGN.md) and [menus](plan.json) fix 2 development cases per primary panel, 3 separate evaluation cases and 3 evaluation repetitions. We chose the cheapest qualifying model on the anchor grid and reused it at every size. For each standard solver we tried nominal step counts from fewest to most. The first passing choice has the largest tested step. The coarse path searched grids from smallest to largest first.

The **native** curves measure the cost of running directly on the requested grid. **Coarse plus interpolation** measures the cost of delivering those same output sizes from a smaller solve. **Earlier step count** reruns the previous standard settings. Only the middle comparison determines the winner. An above-target result remains visible. A failed validation removes the point from the plots and fits.

For each case take the largest sampled error over positive output times, $e=\max_j\|y_j-r_j\|_2/D_j$. Here $r$ is the regenerated reference. Use $D_j=\|r_0\|_2$ for fluids and $D_j=\|r_j-F\|_2$ for the kinetic perturbation about equilibrium $F$. Every score uses the actual returned fields. There is no carried error.

Times are medians within case and then across cases, after warm-up and a 0.2 s clock burn before each block. Synchronize each stage and separately synchronize a complete invocation at its end. Hide the stack if the discrepancy exceeds 20%. The coarse total includes a barrier after the solve and another after interpolation. Geometry, compilation, transfers to the host and scoring are outside all measurements.

Fit $\log t=a+\alpha\log N$ over at least three validated sizes. The intervals cover the central 95% of 2,000 paired case resamples. They are descriptive with so few cases. Stage fits also require the split check. Changing step counts, the switch to slabs and launch overhead can influence the fitted exponents.

The [point table](points.csv) gives the numbers behind every panel, including single-call development screening for standard methods. Errors in that file are fractions. The tables here give percentages. The [regeneration instructions](README.md) cover independent checks and the full archive.

## What was excluded or corrected

Job 8490465 (landau_1) is excluded in full. At $n=256$ the coarse Strang transfer logged repeated requests for 68.72 GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.

Job 8490466 (stream_1) is excluded in full. At $n=256$ the coarse Strang transfer logged repeated requests for 68.72 GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.

| Family | Cases | Rejected | Nonfinite | Error above unity | Solver failed | Audit failed | Methods affected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Navier–Stokes 2D · double shear | held-out | 2 | 2 | 0 | 0 | 0 | Spectral, Strip |
| Navier–Stokes 3D · family B | development | 45 | 21 | 24 | 0 | 0 | FD CG, FD MG-PCG, FD-FFT, Spectral |
| Navier–Stokes 3D · family B | held-out | 5 | 3 | 2 | 0 | 0 | FD MG-PCG, FD-FFT, Spectral |
| Vlasov–Poisson 4D · Landau | development | 12 | 0 | 12 | 0 | 0 | Centered Strang, Spectral Strang |
| Vlasov–Poisson 4D · two-stream | development | 12 | 0 | 12 | 0 | 0 | Centered Strang, Spectral Strang |
| Navier–Stokes 2D · double shear · tiled | held-out | 4 | 4 | 0 | 0 | 0 | FD-FFT, Spectral, Strip |

The table counts each invalid setting once, even when it serves more than one curve. A nonfinite field takes precedence over the other checks. A single case with peak relative error above unity also rejects the entire setting, even when the median looks good. Finite errors above the target can still be plotted when they pass these broader checks.

The previous total-time graphic used different accuracy levels and GPU types. It cannot support a common-target speed claim. Here every speed comparison stays within one allocation. Neither native times nor earlier configurations imply that both methods attained equal error.

## Execution and verification

The 10 retained jobs contributed 1,191 measured settings. We admitted 1,111 and rejected 80, including development screens. Across 2,686 saved returns the largest job replay discrepancy was 1.19e-14. The largest independent local score difference was 5.55e-17. The smallest score changes for the wrong case and wrong time were 0.0107 and 0.043. The largest gap between the stage sum and the separately timed total was 4.346%. The report contains 57 figures.

Every accepted run used an NVIDIA H200, `jax_backend=gpu`, float64 and highest matmul precision. Each attempt links to its commit manifest. The archived result JSON records the GPU identifier, parameters, grid, seed, model, iteration counts, all timing repetitions and scores. Samples and coefficients are stored locally in per-attempt evidence archives, with [SHA256 hashes](LARGE_FILES.sha256). The collector checked hashes before removing each remote directory. Repeated cases matched the original draw parameters and the SHA256 hashes of the saved reference arrays. The fresh cases had distinct reference hashes.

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

Each admitted cell reproduced its own saved scores and the model was independently decoded at the sample nodes. The jobs and separate NumPy check required discrepancies below 1e-08. Every swapped-case and cyclic positive-time control had to change at least one score by more than 1e-07 per case. The minima below cover admitted cells only. Counts include development. The logs retain any host thread placement warnings.

| Attempt | Admitted | Rejected | Samples | Job maximum | Local maximum | Swap minimum | Shift minimum | Affinity warnings |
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

## Burgers 2D

The decoder evaluates the coordinate network in tiles inside each query. Earlier timings cached the full basis and excluded its build. Their decoder costs have a different meaning.

**Bank** was slower at $n$ = 256, 512, 1024, 2048, 4096, 8192, 16384, 32768. At $n=32768$ the solve took 38.66 ms and decoding took 68087 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 44.581 | 0.08665% | CC | 64 | 24.355 | 0.2776% | slower |
| 512 | 55.061 | 0.08576% | CC | 64 | 24.202 | 0.2776% | slower |
| 1024 | 100.52 | 0.08651% | CC | 64 | 24.402 | 0.2776% | slower |
| 2048† | 289.8 | 0.08801% | CC | 64 | 24.718 | 0.2776% | slower |
| 4096† | 1096.7 | 0.088% | CC | 64 | 25.142 | 0.2776% | slower |
| 8192† | 4321.3 | 0.088% | CC | 64 | 27.343 | 0.2776% | slower |
| 16384† | 17083 | 0.088% | CC | 64 | 35.649 | 0.2776% | slower |
| 32768† | 68135 | 0.088% | CC | 64 | 70.768 | 0.2776% | slower |
| 65536† | — | — | — | — | — | — | model unavailable |

Starred errors are provisional. The CC reference uses side 2048 with 200 nominal steps. Score side 128 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219201 gives 5 positive outputs per case through $T=0.25$. The development anchor is $n=256$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 128 | fib4181 | 15 | 13.865 | 2.257% | 4.034% | above |  |
| Bank | 128 | fib4181 | 50 | 26.156 | 2.012% | 3.969% | above |  |
| Bank | 256 | gauss96 | 50 | 43.939 | 0.5759% | 1.135% | met | selected |

The coarsest qualifying development settings were CC at $n=64$ with 25 nominal steps, UB at $n=512$ with 100 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 65,536 | 0.16048 | 38.639 | 5.6082 | 44.581 | 0.3889% | model 1.08 | 0.08665% | 0.2882% | 0 | 1 | met |
| Bank | 512 | 262,144 | 0.15157 | 38.734 | 16.517 | 55.061 | 0.621% | model 1.08 | 0.08576% | 0.2884% | 0 | 1 | met |
| Bank | 1024 | 1,048,576 | 0.15547 | 38.715 | 61.672 | 100.52 | 0.02147% | model 1.08 | 0.08651% | 0.2885% | 0 | 1 | met |
| Bank | 2048† | 4,194,304 | 0.15169 | 38.682 | 250.52 | 289.8 | 0.1547% | model 1.08 | 0.08801% | 0.2885% | 0 | 1 | met |
| Bank | 4096† | 16,777,216 | 0.15259 | 38.871 | 1058.6 | 1096.7 | 0.08348% | model 1.08 | 0.088% | 0.2885% | 0 | 1 | met |
| Bank | 8192† | 67,108,864 | 0.16163 | 38.799 | 4281 | 4321.3 | 0.03135% | model 1.08 | 0.088% | 0.2885% | 0 | 1 | met |
| Bank | 16384† | 268,435,456 | 0.17914 | 38.071 | 17047 | 17083 | 0.01046% | model 1.08 | 0.088% | 0.2885% | 0 | 1 | met |
| Bank | 32768† | 1,073,741,824 | 0.32655 | 38.66 | 68087 | 68135 | 0.01344% | model 1.08 | 0.088% | 0.2885% | 0 | 1 | met |

### Native grid

![Burgers 2D stages and native grid timings](figures/b2-native.png)

![Burgers 2D error-labelled time snapshots for native grid](figures/b2-native-snapshots.png)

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

### Coarse grid plus interpolation

![Burgers 2D stages and coarse grid plus interpolation timings](figures/b2-coarse.png)

![Burgers 2D error-labelled time snapshots for coarse grid plus interpolation](figures/b2-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 65,536 | CC | 64 | 27 | newton 2, bicgstab 7.59 | 24.224 | 0.13033 | 24.355 | 0.2776% | 0.8517% | 0 | 1 | met |
| 512 | 262,144 | CC | 64 | 27 | newton 2, bicgstab 7.59 | 24.039 | 0.15977 | 24.202 | 0.2776% | 0.8517% | 0 | 1 | met |
| 512 | 262,144 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 110.18 | 0 | 110.18 | 0.5291% | 1.597% | 1 | 1 | met |
| 1024 | 1,048,576 | CC | 64 | 27 | newton 2, bicgstab 7.59 | 24.224 | 0.17764 | 24.402 | 0.2776% | 0.8517% | 0 | 1 | met |
| 1024 | 1,048,576 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 110.96 | 0.19101 | 111.15 | 0.5291% | 1.597% | 1 | 1 | met |
| 2048† | 4,194,304 | CC | 64 | 27 | newton 2, bicgstab 7.59 | 24.411 | 0.3069 | 24.718 | 0.2776% | 0.8517% | 0 | 1 | met |
| 2048† | 4,194,304 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 112.23 | 0.36659 | 112.6 | 0.5291% | 1.597% | 1 | 1 | met |
| 4096† | 16,777,216 | CC | 64 | 27 | newton 2, bicgstab 7.59 | 24.271 | 0.88134 | 25.142 | 0.2776% | 0.8517% | 0 | 1 | met |
| 4096† | 16,777,216 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 109.38 | 0.94294 | 110.31 | 0.5291% | 1.597% | 1 | 1 | met |
| 8192† | 67,108,864 | CC | 64 | 27 | newton 2, bicgstab 7.59 | 24.318 | 3.0221 | 27.343 | 0.2776% | 0.8517% | 0 | 1 | met |
| 8192† | 67,108,864 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 110.54 | 3.1427 | 113.69 | 0.5291% | 1.597% | 1 | 1 | met |
| 16384† | 268,435,456 | CC | 64 | 27 | newton 2, bicgstab 7.59 | 24.08 | 11.577 | 35.649 | 0.2776% | 0.8517% | 0 | 1 | met |
| 16384† | 268,435,456 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 110.06 | 11.808 | 121.85 | 0.5291% | 1.597% | 1 | 1 | met |
| 32768† | 1,073,741,824 | CC | 64 | 27 | newton 2, bicgstab 7.59 | 25.061 | 45.705 | 70.768 | 0.2776% | 0.8517% | 0 | 1 | met |
| 32768† | 1,073,741,824 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 112.15 | 46.183 | 158.3 | 0.5291% | 1.597% | 1 | 1 | met |

### Earlier step count

![Burgers 2D stages and earlier step count timings](figures/b2-continuity.png)

![Burgers 2D error-labelled time snapshots for earlier step count](figures/b2-continuity-snapshots.png)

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

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0006 | -0.0011 to -0.0006 |
| Model decode | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.9849 | 0.9848 to 0.9850 |
| Model total | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7954 | 0.7928 to 0.7965 |
| native CC | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8365 | 0.8341 to 0.8437 |
| native UB | 512, 1024, 2048, 4096, 8192, 16384 | 0.9389 | 0.9363 to 0.9465 |
| coarse CC | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0838 | 0.0670 to 0.0931 |
| coarse UB | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0330 | 0.0246 to 0.0354 |
| continuity CC | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8365 | 0.8341 to 0.8437 |
| continuity UB | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8419 | 0.8375 to 0.8724 |

### Missing and rejected configurations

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

0 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Burgers 3D

The decoder evaluates the coordinate network in tiles inside each query. Earlier timings cached the full basis and excluded its build. Their decoder costs have a different meaning.

**Bank** had no eligible comparison. No coarse solver passed on evaluation at $n$ = 128, 256, 512, 1024. The best sampled median there was 1.185%* for CC. At $n=1024$ the solve took 27.18 ms and decoding took 399,990 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 794.75 | 0.4042% | — | — | — | — | no qualifying comparator |
| 256† | 6386.4 | 0.4042% | — | — | — | — | no qualifying comparator |
| 512† | 50661 | 0.4042% | — | — | — | — | no qualifying comparator |
| 1024† | 400,023 | 0.4042% | — | — | — | — | no qualifying comparator |

Starred errors are provisional. The CC reference uses side 256 with 100 nominal steps. Score side 64 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219202 gives 5 positive outputs per case through $T=0.25$. The development anchor is $n=128$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | gl24 | 15 | 789.09 | 0.7202% | 0.8274% | met | selected |
| Bank | 256 | gl24 | 25 | 808.28 | 0.7069% | 0.8044% | met |  |
| Bank | 512 | lat32768 | 50 | 1033.4 | 0.1967% | 0.2466% | met |  |

The coarsest qualifying development settings were CC at $n=32$ with 15 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 128 | 2,097,152 | 0.31181 | 27.169 | 764.09 | 794.75 | 0.3996% | model 2.2 | 0.4042% | 0.6668% | 0 | 0 | met |
| Bank | 256† | 16,777,216 | 0.31161 | 26.882 | 6356.1 | 6386.4 | 0.04939% | model 2.2 | 0.4042% | 0.6668% | 0 | 0 | met |
| Bank | 512† | 134,217,728 | 0.41945 | 27.777 | 50618 | 50661 | 0.0293% | model 2.2 | 0.4042% | 0.6668% | 0 | 0 | met |
| Bank | 1024† | 1,073,741,824 | 0.37257 | 27.18 | 399,990 | 400,023 | 0.001429% | model 2.2 | 0.4042% | 0.6668% | 0 | 0 | met |

### Native grid

![Burgers 3D stages and native grid timings](figures/b3-native.png)

![Burgers 3D error-labelled time snapshots for native grid](figures/b3-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 128 | 17 | newton 2.29, bicgstab 7.59 | 105.1 | 0.9724% | 1.122% | 1 | 0 | met |
| 256† | 16,777,216 | CC | 256 | 17 | newton 2.29, bicgstab 7.59 | 733 | 0.9618% | 1.106% | 1 | 0 | met |
| 512† | 134,217,728 | CC | 512 | 17 | newton 2.29, bicgstab 7.59 | 5882 | 0.9592% | 1.102% | 1 | 0 | met |
| 512† | 134,217,728 | UB | 512 | 50 | newton 2, bicgstab 6.54 | 14821 | 0.9108% | 1.01% | 1 | 0 | met |

### Coarse grid plus interpolation

![Burgers 3D stages and coarse grid plus interpolation timings](figures/b3-coarse.png)

![Burgers 3D error-labelled time snapshots for coarse grid plus interpolation](figures/b3-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 32 | 17 | newton 2.18, bicgstab 7.35 | 19.453 | 0.36431 | 19.817 | 1.185% | 1.439% | 2 | 0 | above |
| 256† | 16,777,216 | CC | 32 | 17 | newton 2.18, bicgstab 7.35 | 19.584 | 1.2308 | 20.82 | 1.185% | 1.439% | 2 | 0 | above |
| 512† | 134,217,728 | CC | 32 | 17 | newton 2.18, bicgstab 7.35 | 19.348 | 7.4847 | 26.83 | 1.185% | 1.439% | 2 | 0 | above |
| 1024† | 1,073,741,824 | CC | 32 | 17 | newton 2.18, bicgstab 7.35 | 19.144 | 53.913 | 73.06 | 1.185% | 1.439% | 2 | 0 | above |

### Earlier step count

![Burgers 3D stages and earlier step count timings](figures/b3-continuity.png)

![Burgers 3D error-labelled time snapshots for earlier step count](figures/b3-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 128 | 27 | newton 2, bicgstab 6.63 | 144.69 | 0.3429% | 0.3912% | 0 | 0 | met |
| 128 | 2,097,152 | UB | 128 | 25 | newton 2.16, bicgstab 7.52 | 154.93 | 1.769% | 1.835% | 3 | 0 | above |
| 256† | 16,777,216 | CC | 256 | 27 | newton 2, bicgstab 6.63 | 1027.7 | 0.3319% | 0.3745% | 0 | 0 | met |
| 256† | 16,777,216 | UB | 256 | 25 | newton 2.16, bicgstab 7.6 | 1112 | 1.755% | 1.974% | 3 | 0 | above |
| 512† | 134,217,728 | CC | 512 | 27 | newton 2, bicgstab 6.63 | 8088.5 | 0.3291% | 0.3704% | 0 | 0 | met |
| 512† | 134,217,728 | UB | 512 | 25 | newton 2.16, bicgstab 7.6 | 8785.4 | 1.78% | 2.062% | 3 | 0 | above |

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 128, 256, 512, 1024 | 0.0016 | 0.0013 to 0.0021 |
| Model decode | 128, 256, 512, 1024 | 1.0030 | 1.0025 to 1.0030 |
| Model total | 128, 256, 512, 1024 | 0.9971 | 0.9963 to 0.9972 |
| native CC | 128, 256, 512 | 0.9678 | 0.9670 to 0.9700 |
| native UB | — | — | too few sizes |
| coarse CC | 128, 256, 512, 1024 | 0.2004 | 0.1760 to 0.2067 |
| coarse UB | — | — | too few sizes |
| continuity CC | 128, 256, 512 | 0.9675 | 0.9672 to 0.9696 |
| continuity UB | 128, 256, 512 | 0.9709 | 0.9682 to 0.9736 |

### Missing and rejected configurations

| Reason | Method | Output n |
| --- | --- | --- |
| no eligible coarse source | UB | — |
| no eligible native schedule | UB | 128, 256, 1024 |
| no eligible native schedule | CC | 1024 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1024 | CC, UB | projected memory | dense output 51.69 + initial field 8.615 + solver workspace estimate 172.3 | 232.61 |

0 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Navier–Stokes 2D · vortex pair

The bank follows the vortex centers. The returned arrays contain both velocity components.

**Bank** was slower at $n$ = 256, 512, 1024, 2048, 4096, 8192, 16384. At $n=16384$ the solve took 6.4128 ms and decoding took 225.19 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 59.03 | 0.09171% | FD-FFT | 64 | 1.8524 | 0.5585% | slower |
| 512† | 59.598 | 0.09171% | Spectral | 16 | 1.574 | 0.8984% | slower |
| 1024† | 59.722 | 0.09171% | Spectral | 16 | 1.8745 | 0.8984% | slower |
| 2048† | 59.499 | 0.09171% | Spectral | 16 | 2.1573 | 0.8984% | slower |
| 4096† | 61.345 | 0.09171% | Spectral | 16 | 3.4829 | 0.8984% | slower |
| 8192† | 92.458 | 0.09171% | Spectral | 16 | 10.298 | 0.8984% | slower |
| 16384† | 252.61 | 0.09171% | Spectral | 16 | 35.966 | 0.8984% | slower |
| 32768† | — | — | Spectral | 16 | 139.8 | 0.8984% | model unavailable |
| 65536† | — | — | — | — | — | — | model unavailable |

Starred errors are provisional. The spectral CN/AB2 reference uses side 128 with 1600 nominal steps. Score side 128 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219203 gives 5 positive outputs per case through $T=0.2$. The development anchor is $n=256$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 96 | 10 | 58.813 | 0.07948% | 0.08217% | met | selected |
| Bank | 32 | 96 | 20 | 63.516 | 0.05341% | 0.05351% | met |  |
| Bank | 64 | 96 | 40 | 89.026 | 0.007807% | 0.008573% | met |  |

The coarsest qualifying development settings were Spectral at $n=16$ with 10 nominal steps, FD-FFT at $n=64$ with 10 nominal steps, FD MG-PCG at $n=64$ with 10 nominal steps, FD CG at $n=64$ with 10 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256† | 65,536 | 1.0448 | 6.1899 | 51.752 | 59.03 | 0.07217% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 512† | 262,144 | 1.0442 | 6.3549 | 52.154 | 59.598 | 0.07567% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 1024† | 1,048,576 | 1.2243 | 6.3764 | 52.151 | 59.722 | 0.04893% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 2048† | 4,194,304 | 1.085 | 6.3004 | 52.233 | 59.499 | 0.1996% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 4096† | 16,777,216 | 1.2305 | 6.4981 | 53.202 | 61.345 | 0.675% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 8192† | 67,108,864 | 4.8614 | 6.1002 | 81.778 | 92.458 | 0.304% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 16384† | 268,435,456 | 21.293 | 6.4128 | 225.19 | 252.61 | 0.1119% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |

### Native grid

![Navier–Stokes 2D · vortex pair stages and native grid timings](figures/easy-native.png)

![Navier–Stokes 2D · vortex pair error-labelled time snapshots for native grid](figures/easy-native-snapshots.png)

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

### Coarse grid plus interpolation

![Navier–Stokes 2D · vortex pair stages and coarse grid plus interpolation timings](figures/easy-coarse.png)

![Navier–Stokes 2D · vortex pair error-labelled time snapshots for coarse grid plus interpolation](figures/easy-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 65,536 | Spectral | 16 | 10 | direct | 1.7409 | 0.20925 | 1.9501 | 0.8984% | 1.085% | 1 | 0 | met |
| 256† | 65,536 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.635 | 0.22262 | 1.8524 | 0.5585% | 0.5989% | 0 | 0 | met |
| 256† | 65,536 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.2134 | 0.21948 | 8.4329 | 0.5585% | 0.5989% | 0 | 0 | met |
| 256† | 65,536 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.384 | 0.22085 | 16.619 | 0.5585% | 0.5989% | 0 | 0 | met |
| 512† | 262,144 | Spectral | 16 | 10 | direct | 1.3639 | 0.20933 | 1.574 | 0.8984% | 1.085% | 1 | 0 | met |
| 512† | 262,144 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.8541 | 0.24729 | 2.1054 | 0.5585% | 0.5989% | 0 | 0 | met |
| 512† | 262,144 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.3849 | 0.25382 | 8.6332 | 0.5585% | 0.5989% | 0 | 0 | met |
| 512† | 262,144 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.733 | 0.25631 | 17.001 | 0.5585% | 0.5989% | 0 | 0 | met |
| 1024† | 1,048,576 | Spectral | 16 | 10 | direct | 1.5776 | 0.29688 | 1.8745 | 0.8984% | 1.085% | 1 | 0 | met |
| 1024† | 1,048,576 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.8276 | 0.33575 | 2.1731 | 0.5585% | 0.5989% | 0 | 0 | met |
| 1024† | 1,048,576 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.3923 | 0.33965 | 8.7347 | 0.5585% | 0.5989% | 0 | 0 | met |
| 1024† | 1,048,576 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.34 | 0.33297 | 16.67 | 0.5585% | 0.5989% | 0 | 0 | met |
| 2048† | 4,194,304 | Spectral | 16 | 10 | direct | 1.5481 | 0.62913 | 2.1573 | 0.8984% | 1.085% | 1 | 0 | met |
| 2048† | 4,194,304 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.7815 | 0.75553 | 2.5335 | 0.5585% | 0.5989% | 0 | 0 | met |
| 2048† | 4,194,304 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.286 | 0.75322 | 9.0404 | 0.5585% | 0.5989% | 0 | 0 | met |
| 2048† | 4,194,304 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.468 | 0.75714 | 17.228 | 0.5585% | 0.5989% | 0 | 0 | met |
| 4096† | 16,777,216 | Spectral | 16 | 10 | direct | 1.5398 | 1.9509 | 3.4829 | 0.8984% | 1.085% | 1 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.4403 | 2.2485 | 3.6855 | 0.5585% | 0.5989% | 0 | 0 | met |
| 4096† | 16,777,216 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.1772 | 2.2568 | 10.43 | 0.5585% | 0.5989% | 0 | 0 | met |
| 4096† | 16,777,216 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.305 | 2.2545 | 18.555 | 0.5585% | 0.5989% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 16 | 10 | direct | 1.5206 | 8.7737 | 10.298 | 0.8984% | 1.085% | 1 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.4923 | 9.8226 | 11.315 | 0.5585% | 0.5989% | 0 | 0 | met |
| 8192† | 67,108,864 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.1502 | 9.8283 | 17.978 | 0.5585% | 0.5989% | 0 | 0 | met |
| 8192† | 67,108,864 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.298 | 9.825 | 26.123 | 0.5585% | 0.5989% | 0 | 0 | met |
| 16384† | 268,435,456 | Spectral | 16 | 10 | direct | 1.6872 | 34.282 | 35.966 | 0.8984% | 1.085% | 1 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.6682 | 38.914 | 40.591 | 0.5585% | 0.5989% | 0 | 0 | met |
| 16384† | 268,435,456 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.1761 | 38.903 | 47.094 | 0.5585% | 0.5989% | 0 | 0 | met |
| 16384† | 268,435,456 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.29 | 38.896 | 55.227 | 0.5585% | 0.5989% | 0 | 0 | met |
| 32768† | 1,073,741,824 | Spectral | 16 | 10 | direct | 2.0087 | 137.79 | 139.8 | 0.8984% | 1.085% | 1 | 0 | met |
| 32768† | 1,073,741,824 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.8073 | 161.85 | 163.67 | 0.5585% | 0.5989% | 0 | 0 | met |
| 32768† | 1,073,741,824 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.6019 | 161.85 | 170.48 | 0.5585% | 0.5989% | 0 | 0 | met |
| 32768† | 1,073,741,824 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.76 | 161.88 | 178.65 | 0.5585% | 0.5989% | 0 | 0 | met |

### Earlier step count

![Navier–Stokes 2D · vortex pair stages and earlier step count timings](figures/easy-continuity.png)

![Navier–Stokes 2D · vortex pair error-labelled time snapshots for earlier step count](figures/easy-continuity-snapshots.png)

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

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.0011 | -0.0003 to 0.0011 |
| Model decode | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.1373 | 0.1373 to 0.1374 |
| Model total | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.1357 | 0.1335 to 0.1360 |
| native CNAB2 | 256, 512, 1024, 2048, 4096, 8192 | 0.7336 | 0.7329 to 0.7336 |
| native FD-FFT | 256, 512, 1024, 2048, 4096, 8192 | 0.7129 | 0.7088 to 0.7194 |
| native MGPCG | 256, 512, 1024, 2048 | 0.4846 | 0.4699 to 0.4875 |
| native CG | 256, 512, 1024 | 0.7170 | 0.7164 to 0.7268 |
| coarse CNAB2 | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4392 | 0.4370 to 0.4406 |
| coarse FD-FFT | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4422 | 0.4405 to 0.4438 |
| coarse MGPCG | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.2734 | 0.2704 to 0.2738 |
| coarse CG | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.2056 | 0.2040 to 0.2068 |
| continuity CNAB2 | 256, 512, 1024, 2048, 4096, 8192 | 0.8890 | 0.8882 to 0.8890 |
| continuity FD-FFT | 256, 512, 1024, 2048, 4096, 8192 | 0.8480 | 0.8479 to 0.8488 |
| continuity MGPCG | 256, 512, 1024, 2048 | 0.5067 | 0.5043 to 0.5108 |
| continuity CG | 256, 512, 1024 | 0.7053 | 0.7048 to 0.7055 |

### Missing and rejected configurations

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

0 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Navier–Stokes 2D · double shear

This secondary panel keeps the learned bank. On the smaller grids the Fourier decoder removes unresolved frequencies. The input projection can alias frequencies there. Treat those results as diagnostics.

**Bank** was faster at $n$ = 8192, 16384 and was slower at $n$ = 512, 1024, 2048, 4096. The model missed the target at $n$ = 256. At $n=16384$ the solve took 8.9402 ms and decoding took 48.105 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 15.584 | 6.285% | — | — | — | — | model missed target |
| 512 | 9.2287 | 0.1172% | Strip | 512 | 1.936 | 0.7784% | slower |
| 1024 | 8.924 | 0.1317% | Strip | 512 | 2.114 | 0.7784% | slower |
| 2048† | 9.5588 | 0.1317% | Strip | 512 | 3.2194 | 0.7784% | slower |
| 4096† | 11.863 | 0.1317% | Strip | 512 | 7.1827 | 0.7784% | slower |
| 8192† | 20.536 | 0.1317% | Strip | 512 | 23.188 | 0.7784% | faster |
| 16384† | 58.497 | 0.1317% | Strip | 512 | 85.708 | 0.7784% | faster |
| 32768† | — | — | Strip | 512 | 344.65 | 0.7784% | model unavailable |
| 65536† | — | — | — | — | — | — | model unavailable |

Starred errors are provisional. The spectral strip reference uses side 2048 with 1600 nominal steps. Score side 256 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219204 gives 5 positive outputs per case through $T=0.04$. The development anchor is $n=1024$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 1024 | 20 | 8.4563 | 0.1224% | 0.1246% | met | selected |
| Bank | 32 | 1024 | 40 | 15.807 | 0.1211% | 0.1222% | met |  |
| Bank | 64 | 1024 | 80 | 33.791 | 0.1534% | 0.1637% | met |  |

The coarsest qualifying development settings were Spectral at $n=512$ with 10 nominal steps, Strip at $n=512$ with 10 nominal steps, FD-FFT at $n=1024$ with 10 nominal steps, FD MG-PCG at $n=1024$ with 10 nominal steps, FD CG at $n=1024$ with 10 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | 65,536 | 0.15576 | 15.083 | 0.27813 | 15.584 | 0.4284% | model 4.3 | 6.285% | 8.07% | 3 | 0 | above |
| Bank | 512 | 262,144 | 0.17821 | 9.1106 | 0.29065 | 9.2287 | 3.801% | model 2.05 | 0.1172% | 0.1278% | 0 | 0 | met |
| Bank | 1024 | 1,048,576 | 0.13974 | 8.4497 | 0.39667 | 8.924 | 0.6959% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |
| Bank | 2048† | 4,194,304 | 0.13499 | 8.5658 | 0.88276 | 9.5588 | 0.2582% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |
| Bank | 4096† | 16,777,216 | 0.24364 | 8.7479 | 2.9538 | 11.863 | 0.6957% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |
| Bank | 8192† | 67,108,864 | 0.69872 | 8.7468 | 11.487 | 20.536 | 1.931% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |
| Bank | 16384† | 268,435,456 | 2.8426 | 8.9402 | 48.105 | 58.497 | 2.379% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |

### Native grid

![Navier–Stokes 2D · double shear stages and native grid timings](figures/shear-native.png)

![Navier–Stokes 2D · double shear error-labelled time snapshots for native grid](figures/shear-native-snapshots.png)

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

### Coarse grid plus interpolation

![Navier–Stokes 2D · double shear stages and coarse grid plus interpolation timings](figures/shear-coarse.png)

![Navier–Stokes 2D · double shear error-labelled time snapshots for coarse grid plus interpolation](figures/shear-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 262,144 | Spectral | 512 | 10 | direct | 2.6692 | 0 | 2.6692 | 0.7784% | 0.9889% | 0 | 0 | met |
| 512 | 262,144 | Strip | 512 | 10 | direct | 1.936 | 0 | 1.936 | 0.7784% | 0.9889% | 0 | 0 | met |
| 1024 | 1,048,576 | Spectral | 512 | 10 | direct | 2.2906 | 0.66603 | 2.9622 | 0.7784% | 0.9889% | 0 | 0 | met |
| 1024 | 1,048,576 | Strip | 512 | 10 | direct | 1.4513 | 0.66648 | 2.114 | 0.7784% | 0.9889% | 0 | 0 | met |
| 1024 | 1,048,576 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.3133 | 0 | 5.3133 | 0.993% | 1.139% | 1 | 0 | met |
| 1024 | 1,048,576 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.189 | 0 | 28.189 | 0.993% | 1.139% | 1 | 0 | met |
| 1024 | 1,048,576 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 217.09 | 0 | 217.09 | 0.993% | 1.139% | 1 | 0 | met |
| 2048† | 4,194,304 | Spectral | 512 | 10 | direct | 2.2002 | 1.6798 | 3.883 | 0.7784% | 0.9889% | 0 | 0 | met |
| 2048† | 4,194,304 | Strip | 512 | 10 | direct | 1.5375 | 1.6826 | 3.2194 | 0.7784% | 0.9889% | 0 | 0 | met |
| 2048† | 4,194,304 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.1121 | 3.2042 | 8.3214 | 0.993% | 1.139% | 1 | 0 | met |
| 2048† | 4,194,304 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.132 | 3.2208 | 31.349 | 0.993% | 1.139% | 1 | 0 | met |
| 2048† | 4,194,304 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 217.37 | 3.2396 | 220.62 | 0.993% | 1.139% | 1 | 0 | met |
| 4096† | 16,777,216 | Spectral | 512 | 10 | direct | 2.3074 | 5.4914 | 7.8161 | 0.7784% | 0.9889% | 0 | 0 | met |
| 4096† | 16,777,216 | Strip | 512 | 10 | direct | 1.6847 | 5.4841 | 7.1827 | 0.7784% | 0.9889% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.2783 | 10.044 | 15.324 | 0.993% | 1.139% | 1 | 0 | met |
| 4096† | 16,777,216 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.272 | 10.041 | 38.315 | 0.993% | 1.139% | 1 | 0 | met |
| 4096† | 16,777,216 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 219.49 | 10.057 | 229.54 | 0.993% | 1.139% | 1 | 0 | met |
| 8192† | 67,108,864 | Spectral | 512 | 10 | direct | 2.2549 | 21.573 | 23.836 | 0.7784% | 0.9889% | 0 | 0 | met |
| 8192† | 67,108,864 | Strip | 512 | 10 | direct | 1.6047 | 21.59 | 23.188 | 0.7784% | 0.9889% | 0 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.454 | 36.933 | 42.407 | 0.993% | 1.139% | 1 | 0 | met |
| 8192† | 67,108,864 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.331 | 36.926 | 65.24 | 0.993% | 1.139% | 1 | 0 | met |
| 8192† | 67,108,864 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 219.82 | 36.888 | 256.8 | 0.993% | 1.139% | 1 | 0 | met |
| 16384† | 268,435,456 | Spectral | 512 | 10 | direct | 2.3087 | 83.666 | 86.133 | 0.7784% | 0.9889% | 0 | 0 | met |
| 16384† | 268,435,456 | Strip | 512 | 10 | direct | 1.6523 | 83.647 | 85.708 | 0.7784% | 0.9889% | 0 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.4217 | 143.92 | 149.49 | 0.993% | 1.139% | 1 | 0 | met |
| 16384† | 268,435,456 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.641 | 144.58 | 173.22 | 0.993% | 1.139% | 1 | 0 | met |
| 16384† | 268,435,456 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 222.74 | 144.2 | 366.47 | 0.993% | 1.139% | 1 | 0 | met |
| 32768† | 1,073,741,824 | Spectral | 512 | 10 | direct | 2.4386 | 343.66 | 346.12 | 0.7784% | 0.9889% | 0 | 0 | met |
| 32768† | 1,073,741,824 | Strip | 512 | 10 | direct | 1.8561 | 342.6 | 344.65 | 0.7784% | 0.9889% | 0 | 0 | met |
| 32768† | 1,073,741,824 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.514 | 577.4 | 582.9 | 0.993% | 1.139% | 1 | 0 | met |
| 32768† | 1,073,741,824 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.346 | 578.11 | 606.55 | 0.993% | 1.139% | 1 | 0 | met |
| 32768† | 1,073,741,824 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 223.53 | 577.59 | 801.88 | 0.993% | 1.139% | 1 | 0 | met |

### Earlier step count

![Navier–Stokes 2D · double shear stages and earlier step count timings](figures/shear-continuity.png)

![Navier–Stokes 2D · double shear error-labelled time snapshots for earlier step count](figures/shear-continuity-snapshots.png)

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

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 256, 512, 1024, 2048, 4096, 8192, 16384 | -0.0416 | -0.0440 to -0.0390 |
| Model decode | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.6394 | 0.6373 to 0.6395 |
| Model total | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.1508 | 0.1465 to 0.1513 |
| native CNAB2 | 512, 1024, 2048, 4096, 8192 | 0.8360 | 0.8323 to 0.8460 |
| native Strip | 512, 1024, 2048, 4096, 8192 | 0.5198 | 0.5140 to 0.5542 |
| native FD-FFT | 1024, 2048, 4096, 8192 | 0.9408 | 0.9378 to 0.9418 |
| native MGPCG | — | — | too few sizes |
| native CG | — | — | too few sizes |
| coarse CNAB2 | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5964 | 0.5957 to 0.6017 |
| coarse Strip | 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6421 | 0.6388 to 0.6580 |
| coarse FD-FFT | 1024, 2048, 4096, 8192, 16384, 32768 | 0.6837 | 0.6825 to 0.6848 |
| coarse MGPCG | 1024, 2048, 4096, 8192, 16384, 32768 | 0.4329 | 0.4327 to 0.4496 |
| coarse CG | 1024, 2048, 4096, 8192, 16384, 32768 | 0.1683 | 0.1680 to 0.1695 |
| continuity CNAB2 | 256, 512, 1024, 2048, 4096 | 0.8402 | 0.8394 to 0.8402 |
| continuity Strip | 256, 512, 1024, 2048, 4096 | 0.4982 | 0.4978 to 0.4982 |
| continuity FD-FFT | 256, 512, 1024, 2048, 4096, 8192 | 0.8489 | 0.8489 to 0.8490 |
| continuity MGPCG | 256, 512, 1024, 2048 | 0.4445 | 0.4444 to 0.4799 |
| continuity CG | 256, 512, 1024 | 0.5991 | 0.5940 to 0.6026 |

### Missing and rejected configurations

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

2 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Navier–Stokes 3D · family B

The bank-only span uses bank side 64 and 154,116 tests compressed to 437 rows. The energy criterion was relative to the available test space. The least-covered column retained 69.35% of its full energy. The head uses the larger frozen grid and a learned coefficient map. This comparison changes both initialization and bank discretization.

**Span** was faster at $n$ = 128 and was slower at $n$ = 256, 512. At $n=512$ the solve took 4.1387 ms and decoding took 110.62 ms.

| Output n | Span ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 8.2206 | 0.7782% | Spectral | 64 | 11.618 | 0.6869% | faster |
| 256† | 20.766 | 0.7782% | Spectral | 64 | 14.621 | 0.6869% | slower |
| 512† | 128.15 | 0.7782% | Spectral | 64 | 43.011 | 0.6869% | slower |
| 1024† | — | — | — | — | — | — | model unavailable |

**Head** was slower at $n$ = 128, 256, 512. At $n=512$ the solve took 7.9666 ms and decoding took 119.51 ms.

| Output n | Head ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 20.522 | 0.1812% | Spectral | 64 | 11.618 | 0.6869% | slower |
| 256† | 36.616 | 0.1812% | Spectral | 64 | 14.621 | 0.6869% | slower |
| 512† | 143 | 0.1812% | Spectral | 64 | 43.011 | 0.6869% | slower |
| 1024† | — | — | — | — | — | — | model unavailable |

Starred errors are provisional. The spectral CN/AB2 reference uses side 256 with 800 nominal steps. Score side 32 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219205 gives 5 positive outputs per case through $T=0.2$. The development anchor is $n=128$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Head | 96 | 584 | 20 | 19.968 | 0.1603% | 0.1669% | met | selected |
| Span | 96 | 0.98 | 10 | 7.5893 | 0.732% | 0.7391% | met | selected |
| Span | 96 | 0.98 | 20 | 11.406 | 0.3589% | 0.3628% | met |  |
| Span | 96 | 0.98 | 40 | 17.88 | 0.3894% | 0.3919% | met |  |

The coarsest qualifying development settings were Spectral at $n=64$ with 40 nominal steps, FD-FFT at $n=256$ with 80 nominal steps, FD MG-PCG at $n=256$ with 80 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Span | 128 | 2,097,152 | 1.2969 | 3.5623 | 3.7187 | 8.2206 | 4.346% | model 3 | 0.7782% | 0.9407% | 0 | 0 | met |
| Span | 256† | 16,777,216 | 2.1688 | 3.571 | 15.448 | 20.766 | 2.03% | model 3 | 0.7782% | 0.9407% | 0 | 0 | met |
| Span | 512† | 134,217,728 | 14.661 | 4.1387 | 110.62 | 128.15 | 0.9977% | model 3 | 0.7782% | 0.9407% | 0 | 0 | met |
| Head | 128 | 2,097,152 | 3.5171 | 7.2296 | 10.216 | 20.522 | 2.146% | model 3 | 0.1812% | 0.447% | 0 | 0 | met |
| Head | 256† | 16,777,216 | 4.5566 | 7.2043 | 25.284 | 36.616 | 1.171% | model 3 | 0.1812% | 0.447% | 0 | 0 | met |
| Head | 512† | 134,217,728 | 17.033 | 7.9666 | 119.51 | 143 | 1.055% | model 3 | 0.1812% | 0.447% | 0 | 0 | met |

### Native grid

![Navier–Stokes 3D · family B stages and native grid timings](figures/hard-native.png)

![Navier–Stokes 3D · family B error-labelled time snapshots for native grid](figures/hard-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | Spectral | 128 | 80 | direct | 131.34 | 0.1262% | 3.783% | 1 | 1 | met |
| 256† | 16,777,216 | Spectral | 256 | 160 | direct | 1931.1 | 0.03023% | 0.03951% | 0 | 0 | met |
| 256† | 16,777,216 | FD-FFT | 256 | 80 | pressure 0, viscous 0 | 664.7 | nonfinite | nonfinite | — | — | nonfinite |
| 256† | 16,777,216 | FD MG-PCG | 256 | 80 | pressure 8.03, viscous 3.83 | 2864.7 | 0.289% | 2.131e+142% | 1 | 1 | error above unity |
| 512† | 134,217,728 | FD-FFT | 512 | 160 | pressure 0, viscous 0 | 10909 | 0.07186% | 0.07205% | 0 | 0 | met |

### Coarse grid plus interpolation

![Navier–Stokes 3D · family B stages and coarse grid plus interpolation timings](figures/hard-coarse.png)

![Navier–Stokes 3D · family B error-labelled time snapshots for coarse grid plus interpolation](figures/hard-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | Spectral | 64 | 40 | direct | 10.742 | 0.8691 | 11.618 | 0.6869% | 2.145% | 1 | 1 | met |
| 256† | 16,777,216 | Spectral | 64 | 40 | direct | 10.691 | 3.9371 | 14.621 | 0.6869% | 2.145% | 1 | 1 | met |
| 256† | 16,777,216 | FD-FFT | 256 | 80 | pressure 0, viscous 0 | 664.7 | 0 | 664.7 | nonfinite | nonfinite | — | — | nonfinite |
| 256† | 16,777,216 | FD MG-PCG | 256 | 80 | pressure 8.03, viscous 3.83 | 2864.7 | 0 | 2864.7 | 0.289% | 2.131e+142% | 1 | 1 | error above unity |
| 512† | 134,217,728 | Spectral | 64 | 40 | direct | 10.838 | 32.171 | 43.011 | 0.6869% | 2.145% | 1 | 1 | met |
| 512† | 134,217,728 | FD-FFT | 256 | 80 | pressure 0, viscous 0 | 664.81 | 63.463 | 728.27 | nonfinite | nonfinite | — | — | nonfinite |
| 512† | 134,217,728 | FD MG-PCG | 256 | 80 | pressure 8.03, viscous 3.83 | 2865.1 | 63.372 | 2928.5 | 0.289% | 2.131e+142% | 1 | 1 | error above unity |

### Earlier step count

![Navier–Stokes 3D · family B stages and earlier step count timings](figures/hard-continuity.png)

![Navier–Stokes 3D · family B error-labelled time snapshots for earlier step count](figures/hard-continuity-snapshots.png)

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

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span solve | 128, 256, 512 | 0.0361 | 0.0349 to 0.0392 |
| Span decode | 128, 256, 512 | 0.8158 | 0.8149 to 0.8161 |
| Span total | 128, 256, 512 | 0.6604 | 0.6597 to 0.6622 |
| Head solve | 128, 256, 512 | 0.0233 | 0.0224 to 0.0237 |
| Head decode | 128, 256, 512 | 0.5914 | 0.5911 to 0.5916 |
| Head total | 128, 256, 512 | 0.4668 | 0.4667 to 0.4669 |
| native CNAB2 | — | — | too few sizes |
| native FD-FFT | — | — | too few sizes |
| native MGPCG | — | — | too few sizes |
| native CG | — | — | too few sizes |
| coarse CNAB2 | 128, 256, 512 | 0.3147 | 0.3082 to 0.3175 |
| coarse FD-FFT | — | — | too few sizes |
| coarse MGPCG | — | — | too few sizes |
| coarse CG | — | — | too few sizes |
| continuity CNAB2 | — | — | too few sizes |
| continuity FD-FFT | 128, 256, 512 | 0.9774 | 0.9774 to 0.9774 |
| continuity MGPCG | — | — | too few sizes |
| continuity CG | — | — | too few sizes |

### Missing and rejected configurations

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

5 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Vlasov–Poisson 4D · Landau

Error is relative to the perturbation from equilibrium. The comparison covers only the returned output times. All model and interpolated fields remain on the device, including those returned as slabs.

**Bank** was slower at $n$ = 32, 64, 96, 128, 160, 192, 224, 256, 288. At $n=288$ the solve took 19.765 ms and decoding took 82.865 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 19.861 | 0.5294% | Spectral Strang | 32 | 14.498 | 0.555% | slower |
| 64† | 20.963 | 0.5294% | Spectral Strang | 32 | 14.919 | 0.555% | slower |
| 96† | 22.542 | 0.5294% | Spectral Strang | 32 | 15.886 | 0.555% | slower |
| 128† | 26.865 | 0.5294% | Spectral Strang | 32 | 20.998 | 0.555% | slower |
| 160† | 35.002 | 0.5294% | Spectral Strang | 32 | 27.468 | 0.555% | slower |
| 192† | 36.835 | 0.5294% | Spectral Strang | 32 | 25.359 | 0.555% | slower |
| 224† | 50.961 | 0.5294% | Spectral Strang | 32 | 37.806 | 0.555% | slower |
| 256† | 76.148 | 0.5294% | Spectral Strang | 32 | 47.006 | 0.555% | slower |
| 288† | 102.8 | 0.5294% | Spectral Strang | 32 | 73.36 | 0.555% | slower |
| 320† | — | — | — | — | — | — | model unavailable |

Starred errors are provisional. The spectral Strang reference uses side 64 with 1024 nominal steps. Score side 32 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219206 gives 2 positive outputs per case through $T=16$. The development anchor is $n=64$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 16 | 96 | 128 | 12.682 | 1.478% | 1.516% | above |  |
| Bank | 16 | 96 | 256 | 20.13 | 0.4399% | 0.4635% | met | selected |
| Bank | 40 | 96 | 256 | 22.759 | 0.4617% | 0.4728% | met |  |
| Bank | 40 | 96 | 512 | 38.855 | 0.2643% | 0.2684% | met |  |

The coarsest qualifying development settings were Spectral Strang at $n=32$ with 64 nominal steps, Centered Strang at $n=96$ with 64 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 1,048,576 | 0.062858 | 19.341 | 0.5166 | 19.861 | 0.2997% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 64† | 16,777,216 | 0.071159 | 19.567 | 1.3229 | 20.963 | 0.00871% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 96† | 84,934,656 | 0.066187 | 19.577 | 2.983 | 22.542 | 0.3764% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 128† | 268,435,456 | 0.069066 | 19.967 | 6.9447 | 26.865 | 0.4304% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 160† | 655,360,000 | 0.065683 | 19.655 | 15.144 | 35.002 | 0.3944% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 192† | 1,358,954,496 | 0.064694 | 19.623 | 17.334 | 36.835 | 0.5043% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 224† | 2,517,630,976 | 0.073018 | 19.794 | 31.259 | 50.961 | 0.3238% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 256† | 4,294,967,296 | 0.072263 | 19.66 | 56.538 | 76.148 | 0.1605% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |
| Bank | 288† | 6,879,707,136 | 0.074779 | 19.765 | 82.865 | 102.8 | 0.09328% | model 2 | 0.5294% | 0.6668% | 0 | 0 | met |

### Native grid

![Vlasov–Poisson 4D · Landau stages and native grid timings](figures/landau-native.png)

![Vlasov–Poisson 4D · Landau error-labelled time snapshots for native grid](figures/landau-native-snapshots.png)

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

### Coarse grid plus interpolation

![Vlasov–Poisson 4D · Landau stages and coarse grid plus interpolation timings](figures/landau-coarse.png)

![Vlasov–Poisson 4D · Landau error-labelled time snapshots for coarse grid plus interpolation](figures/landau-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 64 | direct | 14.498 | 0 | 14.498 | 0.555% | 0.5875% | 0 | 0 | met |
| 64† | 16,777,216 | Spectral Strang | 32 | 64 | direct | 14.35 | 0.57201 | 14.919 | 0.555% | 0.5875% | 0 | 0 | met |
| 96† | 84,934,656 | Spectral Strang | 32 | 64 | direct | 13.791 | 2.0964 | 15.886 | 0.555% | 0.5875% | 0 | 0 | met |
| 96† | 84,934,656 | Centered Strang | 96 | 64 | direct | 783.07 | 0 | 783.07 | 0.8373% | 0.845% | 0 | 0 | met |
| 128† | 268,435,456 | Spectral Strang | 32 | 64 | direct | 14.084 | 6.9167 | 20.998 | 0.555% | 0.5875% | 0 | 0 | met |
| 128† | 268,435,456 | Centered Strang | 96 | 64 | direct | 783.03 | 12.346 | 795.38 | 0.8373% | 0.845% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 32 | 64 | direct | 13.68 | 13.791 | 27.468 | 0.555% | 0.5875% | 0 | 0 | met |
| 160† | 655,360,000 | Centered Strang | 96 | 64 | direct | 783.18 | 25.683 | 808.87 | 0.8373% | 0.845% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 32 | 64 | direct | 13.653 | 11.71 | 25.359 | 0.555% | 0.5875% | 0 | 0 | met |
| 192† | 1,358,954,496 | Centered Strang | 96 | 64 | direct | 783.25 | 48.175 | 831.44 | 0.8373% | 0.845% | 0 | 0 | met |
| 224† | 2,517,630,976 | Spectral Strang | 32 | 64 | direct | 13.868 | 23.987 | 37.806 | 0.555% | 0.5875% | 0 | 0 | met |
| 224† | 2,517,630,976 | Centered Strang | 96 | 64 | direct | 783.18 | 72.155 | 855.43 | 0.8373% | 0.845% | 0 | 0 | met |
| 256† | 4,294,967,296 | Spectral Strang | 32 | 64 | direct | 14.366 | 32.657 | 47.006 | 0.555% | 0.5875% | 0 | 0 | met |
| 256† | 4,294,967,296 | Centered Strang | 96 | 64 | direct | 783.79 | 99.253 | 883.1 | 0.8373% | 0.845% | 0 | 0 | met |
| 288† | 6,879,707,136 | Spectral Strang | 32 | 64 | direct | 14.412 | 58.945 | 73.36 | 0.555% | 0.5875% | 0 | 0 | met |
| 288† | 6,879,707,136 | Centered Strang | 96 | 64 | direct | 783.53 | 177.63 | 961.39 | 0.8373% | 0.845% | 0 | 0 | met |

### Earlier step count

![Vlasov–Poisson 4D · Landau stages and earlier step count timings](figures/landau-continuity.png)

![Vlasov–Poisson 4D · Landau error-labelled time snapshots for earlier step count](figures/landau-continuity-snapshots.png)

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

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 32, 64, 96, 128, 160, 192, 224, 256, 288 | 0.0021 | 0.0021 to 0.0028 |
| Model decode | 32, 64, 96, 128, 160, 192, 224, 256, 288 | 0.5889 | 0.5887 to 0.5895 |
| Model total | 32, 64, 96, 128, 160, 192, 224, 256, 288 | 0.1747 | 0.1746 to 0.1755 |
| native Strang | 32, 64, 96, 128, 160, 192 | 0.9320 | 0.9319 to 0.9324 |
| native Centered | 96, 128, 160, 192 | 0.9618 | 0.9617 to 0.9618 |
| coarse Strang | 32, 64, 96, 128, 160, 192, 224, 256, 288 | 0.1687 | 0.1686 to 0.1707 |
| coarse Centered | 96, 128, 160, 192, 224, 256, 288 | 0.0411 | 0.0410 to 0.0411 |
| continuity Strang | 32, 64, 96, 128, 160, 192 | 0.9320 | 0.9319 to 0.9324 |
| continuity Centered | 32, 64, 96, 128, 160, 192 | 0.9309 | 0.9305 to 0.9321 |

### Missing and rejected configurations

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

0 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Vlasov–Poisson 4D · two-stream

Error is relative to the perturbation from equilibrium. The comparison covers only the returned output times. All model and interpolated fields remain on the device, including those returned as slabs.

**Bank** was faster at $n$ = 32, 64, 96, 128, 160, 192, 224 and was slower at $n$ = 256, 288. At $n=288$ the solve took 13.462 ms and decoding took 82.91 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 13.727 | 0.7744% | Spectral Strang | 32 | 20.938 | 0.5711% | faster |
| 64† | 14.51 | 0.7744% | Spectral Strang | 32 | 21.28 | 0.5711% | faster |
| 96† | 15.643 | 0.7744% | Spectral Strang | 32 | 22.673 | 0.5711% | faster |
| 128† | 20.161 | 0.7744% | Spectral Strang | 32 | 28.145 | 0.5711% | faster |
| 160† | 28.682 | 0.7744% | Spectral Strang | 32 | 34.998 | 0.5711% | faster |
| 192† | 30.568 | 0.7744% | Spectral Strang | 32 | 32.807 | 0.5711% | faster |
| 224† | 44.368 | 0.7744% | Spectral Strang | 32 | 45.097 | 0.5711% | faster |
| 256† | 69.829 | 0.7744% | Spectral Strang | 32 | 53.484 | 0.5711% | slower |
| 288† | 96.196 | 0.7744% | Spectral Strang | 32 | 79.891 | 0.5711% | slower |
| 320† | — | — | — | — | — | — | model unavailable |

Starred errors are provisional. The spectral Strang reference uses side 64 with 1024 nominal steps. Score side 32 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219207 gives 2 positive outputs per case through $T=16$. The development anchor is $n=64$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 16 | 96 | 128 | 13.579 | 0.7036% | 0.8038% | met | selected |
| Bank | 16 | 96 | 256 | 23.19 | 0.1906% | 0.2313% | met |  |
| Bank | 40 | 96 | 256 | 23.998 | 0.242% | 0.2493% | met |  |
| Bank | 40 | 96 | 512 | 41.607 | 0.1562% | 0.1589% | met |  |

The coarsest qualifying development settings were Spectral Strang at $n=32$ with 96 nominal steps, Centered Strang at $n=128$ with 48 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 1,048,576 | 0.07382 | 13.239 | 0.52266 | 13.727 | 0.7899% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |
| Bank | 64† | 16,777,216 | 0.073114 | 13.188 | 1.2997 | 14.51 | 0.3503% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |
| Bank | 96† | 84,934,656 | 0.064542 | 12.605 | 2.9834 | 15.643 | 0.0617% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |
| Bank | 128† | 268,435,456 | 0.064175 | 13.082 | 6.9111 | 20.161 | 0.5145% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |
| Bank | 160† | 655,360,000 | 0.062594 | 13.318 | 15.371 | 28.682 | 0.2439% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |
| Bank | 192† | 1,358,954,496 | 0.063986 | 13.166 | 17.337 | 30.568 | 0.00143% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |
| Bank | 224† | 2,517,630,976 | 0.062303 | 13.109 | 31.23 | 44.368 | 0.07391% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |
| Bank | 256† | 4,294,967,296 | 0.074973 | 13.442 | 56.516 | 69.829 | 0.2922% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |
| Bank | 288† | 6,879,707,136 | 0.076985 | 13.462 | 82.91 | 96.196 | 0.2628% | model 3.02 | 0.7744% | 0.81% | 0 | 0 | met |

### Native grid

![Vlasov–Poisson 4D · two-stream stages and native grid timings](figures/stream-native.png)

![Vlasov–Poisson 4D · two-stream error-labelled time snapshots for native grid](figures/stream-native-snapshots.png)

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

### Coarse grid plus interpolation

![Vlasov–Poisson 4D · two-stream stages and coarse grid plus interpolation timings](figures/stream-coarse.png)

![Vlasov–Poisson 4D · two-stream error-labelled time snapshots for coarse grid plus interpolation](figures/stream-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 96 | direct | 20.938 | 0 | 20.938 | 0.5711% | 0.5816% | 0 | 0 | met |
| 64† | 16,777,216 | Spectral Strang | 32 | 96 | direct | 20.704 | 0.58792 | 21.28 | 0.5711% | 0.5816% | 0 | 0 | met |
| 96† | 84,934,656 | Spectral Strang | 32 | 96 | direct | 20.558 | 2.1156 | 22.673 | 0.5711% | 0.5816% | 0 | 0 | met |
| 128† | 268,435,456 | Spectral Strang | 32 | 96 | direct | 21.147 | 7.0087 | 28.145 | 0.5711% | 0.5816% | 0 | 0 | met |
| 128† | 268,435,456 | Centered Strang | 128 | 48 | direct | 1706.9 | 0 | 1706.9 | 0.7458% | 0.7729% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 32 | 96 | direct | 21.008 | 13.975 | 34.998 | 0.5711% | 0.5816% | 0 | 0 | met |
| 160† | 655,360,000 | Centered Strang | 128 | 48 | direct | 1706.8 | 39.423 | 1746.3 | 0.7458% | 0.7729% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 32 | 96 | direct | 21.117 | 11.732 | 32.807 | 0.5711% | 0.5816% | 0 | 0 | met |
| 192† | 1,358,954,496 | Centered Strang | 128 | 48 | direct | 1706.8 | 84.653 | 1791.4 | 0.7458% | 0.7729% | 0 | 0 | met |
| 224† | 2,517,630,976 | Spectral Strang | 32 | 96 | direct | 21.184 | 23.921 | 45.097 | 0.5711% | 0.5816% | 0 | 0 | met |
| 224† | 2,517,630,976 | Centered Strang | 128 | 48 | direct | 1706.9 | 118.82 | 1825.7 | 0.7458% | 0.7729% | 0 | 0 | met |
| 256† | 4,294,967,296 | Spectral Strang | 32 | 96 | direct | 20.725 | 32.739 | 53.484 | 0.5711% | 0.5816% | 0 | 0 | met |
| 256† | 4,294,967,296 | Centered Strang | 128 | 48 | direct | 1706.9 | 156.73 | 1863.6 | 0.7458% | 0.7729% | 0 | 0 | met |
| 288† | 6,879,707,136 | Spectral Strang | 32 | 96 | direct | 21.243 | 58.658 | 79.891 | 0.5711% | 0.5816% | 0 | 0 | met |
| 288† | 6,879,707,136 | Centered Strang | 128 | 48 | direct | 1706.7 | 236.54 | 1943.4 | 0.7458% | 0.7729% | 0 | 0 | met |

### Earlier step count

![Vlasov–Poisson 4D · two-stream stages and earlier step count timings](figures/stream-continuity.png)

![Vlasov–Poisson 4D · two-stream error-labelled time snapshots for earlier step count](figures/stream-continuity-snapshots.png)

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

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 32, 64, 96, 128, 160, 192, 224, 256, 288 | 0.0022 | -0.0020 to 0.0032 |
| Model decode | 32, 64, 96, 128, 160, 192, 224, 256, 288 | 0.5888 | 0.5883 to 0.5888 |
| Model total | 32, 64, 96, 128, 160, 192, 224, 256, 288 | 0.2131 | 0.2123 to 0.2165 |
| native Strang | 32, 64, 96, 128, 160, 192 | 0.9370 | 0.9360 to 0.9398 |
| native Centered | 128, 160, 192 | 1.1779 | 1.1778 to 1.1779 |
| coarse Strang | 32, 64, 96, 128, 160, 192, 224, 256, 288 | 0.1371 | 0.1367 to 0.1391 |
| coarse Centered | 128, 160, 192, 224, 256, 288 | 0.0376 | 0.0375 to 0.0377 |
| continuity Strang | 32, 64, 96, 128, 160, 192 | 0.9331 | 0.9331 to 0.9333 |
| continuity Centered | 32, 64, 96, 128, 160, 192 | 0.9328 | 0.9328 to 0.9332 |

### Missing and rejected configurations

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

0 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Navier–Stokes 2D · vortex pair · tiled

Post-data A2 extension. This separate job rebuilds the same bank output in strips. Its times and fits stand alone. The overlapping sides are repeated measurements, excluded from the primary win count.

**Bank** was slower at $n$ = 4096, 8192, 16384, 32768. At $n=32768$ the solve took 6.3946 ms and decoding took 96.158 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 11.359 | 0.09171% | Spectral | 16 | 3.1697 | 0.8984% | slower |
| 8192† | 19.267 | 0.09171% | Spectral | 16 | 10.134 | 0.8984% | slower |
| 16384† | 53.93 | 0.09171% | Spectral | 16 | 35.614 | 0.8984% | slower |
| 32768† | 188.04 | 0.09171% | Spectral | 16 | 139.31 | 0.8984% | slower |
| 65536† | — | — | — | — | — | — | model unavailable |

Starred errors are provisional. The spectral CN/AB2 reference uses side 128 with 1600 nominal steps. Score side 128 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219203 gives 5 positive outputs per case through $T=0.2$. The development anchor is $n=256$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 96 | 10 | 10.953 | 0.07948% | 0.08217% | met | selected |
| Bank | 32 | 96 | 20 | 15.041 | 0.05341% | 0.05351% | met |  |
| Bank | 64 | 96 | 40 | 40.61 | 0.007807% | 0.008573% | met |  |

The coarsest qualifying development settings were Spectral at $n=16$ with 10 nominal steps, FD-FFT at $n=64$ with 10 nominal steps, FD MG-PCG at $n=64$ with 10 nominal steps, FD CG at $n=64$ with 10 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 4096† | 16,777,216 | 1.2433 | 6.4918 | 3.9139 | 11.359 | 2.555% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 8192† | 67,108,864 | 4.8807 | 6.3393 | 8.3723 | 19.267 | 1.689% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 16384† | 268,435,456 | 21.262 | 6.2586 | 26.544 | 53.93 | 0.2491% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |
| Bank | 32768† | 1,073,741,824 | 85.864 | 6.3946 | 96.158 | 188.04 | 0.2% | model 3.2 | 0.09171% | 0.09583% | 0 | 0 | met |

### Native grid

![Navier–Stokes 2D · vortex pair · tiled stages and native grid timings](figures/easyx-native.png)

![Navier–Stokes 2D · vortex pair · tiled error-labelled time snapshots for native grid](figures/easyx-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.341 | 0.5915% | 2.269% | 1 | 1 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.214 | 0.5914% | 2.268% | 1 | 1 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.89 | 0.5915% | 2.269% | 1 | 1 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.31 | 0.5915% | 2.269% | 1 | 1 | met |
| 16384† | 268,435,456 | FD-FFT | 16384 | 10 | pressure 0, viscous 0 | 1122.2 | 0.5915% | 2.269% | 1 | 1 | met |

### Coarse grid plus interpolation

![Navier–Stokes 2D · vortex pair · tiled stages and coarse grid plus interpolation timings](figures/easyx-coarse.png)

![Navier–Stokes 2D · vortex pair · tiled error-labelled time snapshots for coarse grid plus interpolation](figures/easyx-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 16 | 10 | direct | 1.2011 | 1.9511 | 3.1697 | 0.8984% | 1.085% | 1 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.6541 | 2.2482 | 3.9048 | 0.5585% | 0.5989% | 0 | 0 | met |
| 4096† | 16,777,216 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.2409 | 2.2539 | 10.493 | 0.5585% | 0.5989% | 0 | 0 | met |
| 4096† | 16,777,216 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.204 | 2.2458 | 18.453 | 0.5585% | 0.5989% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 16 | 10 | direct | 1.3609 | 8.7768 | 10.134 | 0.8984% | 1.085% | 1 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.8151 | 9.8244 | 11.648 | 0.5585% | 0.5989% | 0 | 0 | met |
| 8192† | 67,108,864 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.3417 | 9.8304 | 18.164 | 0.5585% | 0.5989% | 0 | 0 | met |
| 8192† | 67,108,864 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.303 | 9.8212 | 26.124 | 0.5585% | 0.5989% | 0 | 0 | met |
| 16384† | 268,435,456 | Spectral | 16 | 10 | direct | 1.3214 | 34.278 | 35.614 | 0.8984% | 1.085% | 1 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.7433 | 38.904 | 40.636 | 0.5585% | 0.5989% | 0 | 0 | met |
| 16384† | 268,435,456 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.3273 | 38.909 | 47.223 | 0.5585% | 0.5989% | 0 | 0 | met |
| 16384† | 268,435,456 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.403 | 38.905 | 55.31 | 0.5585% | 0.5989% | 0 | 0 | met |
| 32768† | 1,073,741,824 | Spectral | 16 | 10 | direct | 1.5339 | 137.78 | 139.31 | 0.8984% | 1.085% | 1 | 0 | met |
| 32768† | 1,073,741,824 | FD-FFT | 64 | 10 | pressure 0, viscous 0 | 1.6162 | 161.84 | 163.47 | 0.5585% | 0.5989% | 0 | 0 | met |
| 32768† | 1,073,741,824 | FD MG-PCG | 64 | 10 | pressure 6.3, viscous 4 | 8.4668 | 161.83 | 170.34 | 0.5585% | 0.5989% | 0 | 0 | met |
| 32768† | 1,073,741,824 | FD CG | 64 | 10 | pressure 60.8, viscous 6.6 | 16.525 | 161.86 | 178.39 | 0.5585% | 0.5989% | 0 | 0 | met |

### Earlier step count

![Navier–Stokes 2D · vortex pair · tiled stages and earlier step count timings](figures/easyx-continuity.png)

![Navier–Stokes 2D · vortex pair · tiled error-labelled time snapshots for earlier step count](figures/easyx-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 640 | direct | 2807.6 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 640 | pressure 0, viscous 0 | 3709.3 | 9.038e-05% | 0.0001093% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 640 | direct | 11920 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 640 | pressure 0, viscous 0 | 15817 | 6.527e-05% | 9.299e-05% | 0 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 16384 | 640 | pressure 0, viscous 0 | 67342 | 6.959e-05% | 9.635e-05% | 0 | 0 | met |

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 4096, 8192, 16384, 32768 | -0.0042 | -0.0042 to -0.0014 |
| Model decode | 4096, 8192, 16384, 32768 | 0.7760 | 0.7729 to 0.7768 |
| Model total | 4096, 8192, 16384, 32768 | 0.6816 | 0.6634 to 0.6845 |
| native CNAB2 | — | — | too few sizes |
| native FD-FFT | 4096, 8192, 16384 | 1.0375 | 1.0371 to 1.0381 |
| native MGPCG | — | — | too few sizes |
| native CG | — | — | too few sizes |
| coarse CNAB2 | 4096, 8192, 16384, 32768 | 0.9093 | 0.9061 to 0.9129 |
| coarse FD-FFT | 4096, 8192, 16384, 32768 | 0.8983 | 0.8931 to 0.9080 |
| coarse MGPCG | 4096, 8192, 16384, 32768 | 0.6720 | 0.6672 to 0.6734 |
| coarse CG | 4096, 8192, 16384, 32768 | 0.5451 | 0.5382 to 0.5478 |
| continuity CNAB2 | — | — | too few sizes |
| continuity FD-FFT | 4096, 8192, 16384 | 1.0456 | 1.0456 to 1.0456 |
| continuity MGPCG | — | — | too few sizes |
| continuity CG | — | — | too few sizes |

### Missing and rejected configurations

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

0 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Navier–Stokes 2D · double shear · tiled

Post-data A2 extension. This separate job rebuilds the same bank output in strips. Its times and fits stand alone. The overlapping sides are repeated measurements, excluded from the primary win count.

**Bank** was faster at $n$ = 8192, 16384, 32768 and was slower at $n$ = 4096. At $n=32768$ the solve took 8.7264 ms and decoding took 94.976 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 13.666 | 0.1317% | Strip | 512 | 7.2624 | 0.7784% | slower |
| 8192† | 17.294 | 0.1317% | Strip | 512 | 23.29 | 0.7784% | faster |
| 16384† | 36.505 | 0.1317% | Strip | 512 | 86.093 | 0.7784% | faster |
| 32768† | 113.91 | 0.1317% | Strip | 512 | 343.7 | 0.7784% | faster |
| 65536† | — | — | — | — | — | — | model unavailable |

Starred errors are provisional. The spectral strip reference uses side 2048 with 1600 nominal steps. Score side 256 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219204 gives 5 positive outputs per case through $T=0.04$. The development anchor is $n=1024$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 32 | 1024 | 20 | 11.535 | 0.1224% | 0.1246% | met | selected |
| Bank | 32 | 1024 | 40 | 18.583 | 0.1211% | 0.1222% | met |  |
| Bank | 64 | 1024 | 80 | 37.673 | 0.1534% | 0.1637% | met |  |

The coarsest qualifying development settings were Spectral at $n=512$ with 10 nominal steps, Strip at $n=512$ with 10 nominal steps, FD-FFT at $n=1024$ with 10 nominal steps, FD MG-PCG at $n=1024$ with 10 nominal steps, FD CG at $n=1024$ with 10 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 4096† | 16,777,216 | 0.24475 | 8.8609 | 4.7805 | 13.666 | 1.614% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |
| Bank | 8192† | 67,108,864 | 0.69803 | 8.944 | 8.2058 | 17.294 | 3.203% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |
| Bank | 16384† | 268,435,456 | 2.8339 | 8.7691 | 26.113 | 36.505 | 3.317% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |
| Bank | 32768† | 1,073,741,824 | 11.431 | 8.7264 | 94.976 | 113.91 | 1.074% | model 2 | 0.1317% | 0.1378% | 0 | 0 | met |

### Native grid

![Navier–Stokes 2D · double shear · tiled stages and native grid timings](figures/shearx-native.png)

![Navier–Stokes 2D · double shear · tiled error-labelled time snapshots for native grid](figures/shearx-native-snapshots.png)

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

### Coarse grid plus interpolation

![Navier–Stokes 2D · double shear · tiled stages and coarse grid plus interpolation timings](figures/shearx-coarse.png)

![Navier–Stokes 2D · double shear · tiled error-labelled time snapshots for coarse grid plus interpolation](figures/shearx-coarse-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 512 | 10 | direct | 2.1764 | 5.5074 | 7.6931 | 0.7784% | 0.9889% | 0 | 0 | met |
| 4096† | 16,777,216 | Strip | 512 | 10 | direct | 1.7405 | 5.5067 | 7.2624 | 0.7784% | 0.9889% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.3013 | 10.022 | 15.317 | 0.993% | 1.139% | 1 | 0 | met |
| 4096† | 16,777,216 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.314 | 10.039 | 38.35 | 0.993% | 1.139% | 1 | 0 | met |
| 4096† | 16,777,216 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 216.68 | 10.083 | 226.75 | 0.993% | 1.139% | 1 | 0 | met |
| 8192† | 67,108,864 | Spectral | 512 | 10 | direct | 2.0287 | 21.573 | 23.607 | 0.7784% | 0.9889% | 0 | 0 | met |
| 8192† | 67,108,864 | Strip | 512 | 10 | direct | 1.7014 | 21.584 | 23.29 | 0.7784% | 0.9889% | 0 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.2218 | 36.907 | 42.13 | 0.993% | 1.139% | 1 | 0 | met |
| 8192† | 67,108,864 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.321 | 36.935 | 65.251 | 0.993% | 1.139% | 1 | 0 | met |
| 8192† | 67,108,864 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 219.54 | 36.884 | 256.39 | 0.993% | 1.139% | 1 | 0 | met |
| 16384† | 268,435,456 | Spectral | 512 | 10 | direct | 2.2524 | 84.612 | 86.864 | 0.7784% | 0.9889% | 0 | 0 | met |
| 16384† | 268,435,456 | Strip | 512 | 10 | direct | 1.4677 | 84.499 | 86.093 | 0.7784% | 0.9889% | 0 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.2031 | 145.26 | 150.4 | 0.993% | 1.139% | 1 | 0 | met |
| 16384† | 268,435,456 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.132 | 145.43 | 173.4 | 0.993% | 1.139% | 1 | 0 | met |
| 16384† | 268,435,456 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 222.18 | 144.19 | 367.16 | 0.993% | 1.139% | 1 | 0 | met |
| 32768† | 1,073,741,824 | Spectral | 512 | 10 | direct | 2.2144 | 344.11 | 346.32 | 0.7784% | 0.9889% | 0 | 0 | met |
| 32768† | 1,073,741,824 | Strip | 512 | 10 | direct | 1.4865 | 342.32 | 343.7 | 0.7784% | 0.9889% | 0 | 0 | met |
| 32768† | 1,073,741,824 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.1959 | 578.52 | 583.71 | 0.993% | 1.139% | 1 | 0 | met |
| 32768† | 1,073,741,824 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.175 | 578.69 | 604.65 | 0.993% | 1.139% | 1 | 0 | met |
| 32768† | 1,073,741,824 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 222.89 | 578.48 | 799.92 | 0.993% | 1.139% | 1 | 0 | met |

### Earlier step count

![Navier–Stokes 2D · double shear · tiled stages and earlier step count timings](figures/shearx-continuity.png)

![Navier–Stokes 2D · double shear · tiled error-labelled time snapshots for earlier step count](figures/shearx-continuity-snapshots.png)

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

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 4096, 8192, 16384, 32768 | -0.0047 | -0.0072 to 0.0063 |
| Model decode | 4096, 8192, 16384, 32768 | 0.7304 | 0.7283 to 0.7347 |
| Model total | 4096, 8192, 16384, 32768 | 0.5128 | 0.5077 to 0.5180 |
| native CNAB2 | — | — | too few sizes |
| native Strip | 4096, 8192, 16384 | 1.0015 | 1.0003 to 1.0019 |
| native FD-FFT | 4096, 8192, 16384 | 1.0364 | 1.0361 to 1.0367 |
| native MGPCG | — | — | too few sizes |
| native CG | — | — | too few sizes |
| coarse CNAB2 | 4096, 8192, 16384, 32768 | 0.9178 | 0.9172 to 0.9192 |
| coarse Strip | 4096, 8192, 16384, 32768 | 0.9290 | 0.9261 to 0.9300 |
| coarse FD-FFT | 4096, 8192, 16384, 32768 | 0.8796 | 0.8791 to 0.8832 |
| coarse MGPCG | 4096, 8192, 16384, 32768 | 0.6673 | 0.6656 to 0.6862 |
| coarse CG | 4096, 8192, 16384, 32768 | 0.2987 | 0.2979 to 0.3016 |
| continuity CNAB2 | — | — | too few sizes |
| continuity Strip | — | — | too few sizes |
| continuity FD-FFT | — | — | too few sizes |
| continuity MGPCG | — | — | too few sizes |
| continuity CG | — | — | too few sizes |

### Missing and rejected configurations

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

4 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Burgers 3D · fresh cases

Post-data A3 replication. The original 5 cases were used for selection and the next 3 for independent evaluation. This tests the coarse comparison separately after the primary choice missed on evaluation.

**Bank** was slower at $n$ = 128, 256, 512, 1024. At $n=1024$ the solve took 26.934 ms and decoding took 408,834 ms.

| Output n | Bank ms | Error* | Fastest eligible | Source n | With transfer ms | Error* | Model outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 799.95 | 0.2683% | CC | 32 | 25.752 | 0.4589% | slower |
| 256† | 6472.3 | 0.2683% | CC | 32 | 26.537 | 0.4589% | slower |
| 512† | 51244 | 0.2683% | CC | 32 | 32.454 | 0.4589% | slower |
| 1024† | 408,800 | 0.2683% | CC | 32 | 78.806 | 0.4589% | slower |

Starred errors are provisional. The CC reference uses side 256 with 100 nominal steps. Score side 64 uses nested samples. The dagger marks an output with no finer reference. Seed 20261219202 gives 5 positive outputs per case through $T=0.25$. The development anchor is $n=128$.

### Development choice

| Model | Width | Rule | Steps | Total ms | Median* | Worst* | Gate | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 256 | gl24 | 15 | 813.23 | 0.6131% | 0.8274% | met | selected |
| Bank | 256 | gl24 | 25 | 822.77 | 0.6044% | 0.8044% | met |  |
| Bank | 512 | lat32768 | 50 | 1060.3 | 0.1467% | 0.2466% | met |  |

The coarsest qualifying development settings were CC at $n=32$ with 25 nominal steps, UB at $n=128$ with 100 nominal steps.

### Model stages

| Model | Output n | Points | Encode ms | Solve ms | Decode ms | Total ms | Gap | Iterations/step | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bank | 128 | 2,097,152 | 0.31025 | 26.382 | 772.74 | 799.95 | 0.06501% | model 2.13 | 0.2683% | 0.5781% | 0 | 0 | met |
| Bank | 256† | 16,777,216 | 0.31135 | 26.457 | 6446.2 | 6472.3 | 0.009909% | model 2.13 | 0.2683% | 0.5781% | 0 | 0 | met |
| Bank | 512† | 134,217,728 | 0.3866 | 26.837 | 51189 | 51244 | 0.0531% | model 2.13 | 0.2683% | 0.5781% | 0 | 0 | met |
| Bank | 1024† | 1,073,741,824 | 0.37793 | 26.934 | 408,834 | 408,800 | 0.0151% | model 2.13 | 0.2683% | 0.5781% | 0 | 0 | met |

### Coarse grid plus interpolation

![Burgers 3D · fresh cases stages and coarse grid plus interpolation timings](figures/b3x-coarse.png)

![Burgers 3D · fresh cases error-labelled time snapshots for coarse grid plus interpolation](figures/b3x-coarse-snapshots.png)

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

### Growth with output size

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Model solve | 128, 256, 512, 1024 | 0.0037 | 0.0026 to 0.0042 |
| Model decode | 128, 256, 512, 1024 | 1.0044 | 1.0042 to 1.0050 |
| Model total | 128, 256, 512, 1024 | 0.9992 | 0.9990 to 0.9998 |
| coarse CC | 128, 256, 512, 1024 | 0.1710 | 0.1703 to 0.1712 |
| coarse UB | 128, 256, 512, 1024 | 0.0234 | 0.0233 to 0.0234 |

### Missing and rejected configurations

No omissions.

0 held-out cells failed validation. Rejected times are diagnostics only. The [point table](points.csv) includes every development screen and measured held-out configuration.

## Glossary

- **Family, case and seed** describe a problem distribution, one initial condition and the number used to reproduce the draw. Development cases select settings. Held-out cases measure the frozen choices.
- **Side $n$, source, output and points** give the count per axis, the solver grid, the requested return grid and $N=n^d$ for dimension $d$. Burgers counts intervals and returns both walls. Components and times do not multiply the plotted count. A dagger means the reference is no finer.
- **Bank, width and span** mean the frozen list of learned fields, its retained length $R$ and all their linear combinations. A head is a learned map from a smaller vector into coefficients. Encoding finds initial coefficients. Solving advances them. Decoding turns them into full fields.
- **Rule, quadrature and tests** specify how the equations are integrated and compared against smooth functions. $m$ counts integration sites and $M$ counts tests. Fibonacci, Gauss and lattice specify point placements. A coverage rule retains enough tests to see a prescribed share of each field. Compression removes redundant test directions.
- **Weak solve and LSPG** mean fitting the equations after integrating against tests. Least-squares Petrov–Galerkin minimizes the resulting residual. A residual measures the mismatch in the equations. Fixed sweeps are prescribed updates without a convergence certificate.
- **CC and UB** are centered differences with Crank–Nicolson time stepping and upwind differences with backward Euler. CC replaces its opening pair of steps with four half steps. Newton updates a nonlinear equation. BiCGStab iteratively solves the linear system in each update.
- **NS, spectral, strip and CN/AB2** refer to Navier–Stokes, solving in Fourier waves, using only the repeated part of the shear flow, and Crank–Nicolson diffusion with Adams–Bashforth transport. Fourier modes are periodic waves. Aliasing means a fine wave looks like a different wave on a coarse grid.
- **FD-FFT, FD CG and FD MG-PCG** use finite differences and respectively a fast Fourier transform, conjugate gradients or conjugate gradients aided by a hierarchy of grids. Pressure and viscous counts are mean iterations per step, then median over cases. Direct indicates no iterative linear solve.
- **VP, Strang and centered Strang** mean Vlasov–Poisson, an alternating transport and electric field update, and that split with a centered finite-difference transport symbol. Equilibrium is the unperturbed particle distribution. The ripple is the deviation from it.
- **Steps, iterations, source solve and interpolation** count actual time advances, solver updates per advance, time on the source grid and time to evaluate the answer on the requested grid. The nominal count precedes any startup subdivision. An identity transfer costs zero. Median stage times need not sum to the median total.
- **ms, total and gap** are milliseconds, independently measured complete latency and relative difference between the stage sum and that total. A missing stack indicates a failed timing check. The log axis places equal factors equally far apart. Read boundaries, since segment heights on this axis are not time shares.
- **Median, worst, over, outliers and gate** give the middle peak error, largest peak error, count over target, count above three times the median and whether the cell passed validation and accuracy. Starred errors are sampled against a finite reference. A dash means unavailable. Nonfinite means a value was undefined or infinite.
- **Native, coarse and continuity** mean solving directly on the output grid, solving on the coarsest qualifying development grid with interpolation charged, and using the earlier nominal step count. The fastest eligible solver is chosen among coarse paths meeting the held-out target.
- **Exponent $\alpha$ and case interval** describe a power fit against total grid count and the range of estimates when whole cases are resampled. These intervals cannot resolve hardware variation or represent the whole population.
- **Attempt, job, state, commit and GPU seconds** identify one isolated run, its scheduler ID, how it ended, the exact source revision and the time for which the graphics processor was allocated. GB uses decimal bytes. An estimated workspace includes temporary arrays. A projected stop is a planning limit.
- **Admitted, rejected, samples, maxima and minima** count validated cells, excluded cells and distinct archived returns used in verification. Maxima bound score or reconstruction differences. Minima measure the smallest score change after deliberately misassigning the case or output time. An affinity warning concerns CPU thread placement.
