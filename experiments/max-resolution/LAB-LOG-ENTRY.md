## 2026-12-20

### Symmetric maximum resolution · exp/2026-12-19-max-resolution

Of 50 eligible comparisons, the model was faster in **31** and the standard solver in **18**. **1** fell within the timing tie band. 2 of the 52 requested comparisons lacked a qualifying pair.

The revision used 10 H200 jobs and 9.8028 GPU-hours. Including the first study and all excluded attempts, 22 jobs used 21.1539 of 60 GPU-hours. There are 69 figures.

The primary experiment gives both methods a sampled initial field on their own working grid. Both can generate a coarse trajectory and pay to interpolate it to the requested size. Vlasov–Poisson solvers both start from parameters. Each comparison uses one H200 allocation. Each grid size contributes one comparison per model, including the two models for the same three-dimensional flow.

**Provisional sampled errors.** The 1% target applies to the median only. Tables show median / worst. A star denotes finite-reference error. A dagger means the output has no finer reference. The 3 evaluation cases were already used in the first study. In 26 eligible comparisons a selected method used a replacement (‡). Fallback choices use evaluation outcomes, so these are optimistic comparisons.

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

| Family | Model | n | Own-grid inputs | Charged conversion |
| --- | --- | --- | --- | --- |
| Burgers 3D | Bank | 1024 | model | tie |
| Navier–Stokes 2D · double shear | Bank | 512, 1024 | standard | standard miss |

The original 10 of 45 count is retired. It charged the model for evaluating every point, gave the comparator a coarse output option and treated small differences as wins. The revised comparison also changes working inputs, grids, schedules and sampled nodes. Its change in win count cannot be assigned to a single modification.

Burgers in three dimensions was a **loss for full bank evaluation**. Originally CC on side 32 scored 1.185%* on evaluation, so the no-fallback rule left the comparison unclassified. Native CC beat the direct model wherever both qualified. On fresh cases at $n$ = 128, 256, 512, 1024 the direct model took 31.06× to 5,187.43× as long as coarse CC. With coarse output on both sides at $n=1024$, the bank margin is +1.173% (ratio 1.0119×). Charging both sides for input conversion changes that margin to +0.4768% (ratio 1.0048×). The narrow advantage depends on input staging.

In a paired check on job 8491904, the tiled vortex decoder was 8.366× to 13.709× faster on the largest three common sizes. At $n=4096$ decode fell from 54.311 to 3.9616 ms. The old implementation scattered modes into a full complex grid for a two-dimensional inverse transform. The replacement uses a one-dimensional inverse transform and evaluates the other coordinate by matrix multiplication. Large fields are returned in strips. The change also reduces workspace. The old flat vortex decode fit is withdrawn.

In the main development searches the chosen settings for the bank and the fastest qualifying standard solver have tested alternatives on both sides of the source grid and step count. Each adjustable bank width is also interior. For the model these checks concern the menu of width and schedule combinations. The learned head has a fixed width. The slower upwind method in the Burgers cube reaches the source cap. Plain conjugate gradients in the flow cube had no qualifying development setting. Some evaluation replacements use the highest bank grid tested. They are upper witnesses, with no search of every intermediate grid after an evaluation miss.

| Family | Model | Upper bank n | Output n using this replacement |
| --- | --- | --- | --- |
| Navier–Stokes 3D · family B | Span | 128 | 128, 256, 512 |
| Vlasov–Poisson 4D · Landau | Bank | 64 | 64, 96, 128, 160, 192, 224, 256, 288 |

| Family | Case seed | Training seeds checked | Rows per seed | Smallest parameter distance |
| --- | --- | --- | --- | --- |
| Burgers 2D | 20261219201 | 0, 1000 | 576, 4032 | 0.02956 |
| Burgers 3D | 20261219202 | 923701 | 1536 | 0.2308 |
| Navier–Stokes 2D · vortex pair | 20261219203 | 2026121801 | 512 | 0.01206 |
| Navier–Stokes 2D · double shear | 20261219204 | 2026121901 | 512 | 0.01019 |
| Navier–Stokes 3D · family B | 20261219205 | 2026111111, 2026111131, 2026111141 | 1024, 1024, 1024 | 0.05792 |
| Vlasov–Poisson 4D · Landau | 20261219206 | 2026121801 | 10 | 0.0009299 |
| Vlasov–Poisson 4D · two-stream | 20261219207 | 2026121811 | 10 | 0.0001419 |

Independent smallest-output checks

**Vlasov–Poisson 4D · Landau, $n=32$.** The bank took 20.455 ms at 0.5294% / 0.6668%*. Spectral Strang took 13.045 ms at 0.7278% / 0.7706%*. The standard solver was faster with a ratio of 0.63774× and a model margin of -56.8%. **Navier–Stokes 2D · double shear, $n=256$.** The bank took 3.8856 ms at 0.8405% / 1.23%*. No standard solver qualified. The lowest development median was 1.857%*.

Across the new jobs, 1,750 cells passed the numerical checks and 283 failed, counting development screens. For 3,940 saved returns the largest double-precision reconstruction discrepancy was 5.06e-12. The largest float32 discrepancy was 1.28e-06. The largest independent score difference was 3.33e-16. Swapping the case or shifting the time changed scores by at least 0.000448 and 6.68e-06, respectively. The largest stage-sum gap in the comparison was 23.12%.

Stage sums must be within 20% of the independent total. When this fails, only the total counts. The component bars and the corresponding stage fit observations are omitted. Excluded splits include Navier–Stokes 2D · double shear · Bank · Charged input conversion · $n=256$ (23.12%).

| Family | Cases | Rejected | Nonfinite | Error above unity | Solver failed | Audit failed | Methods affected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Navier–Stokes 2D · vortex pair | development | 1 | 0 | 0 | 0 | 1 | No advance |
| Navier–Stokes 2D · double shear | development | 1 | 0 | 0 | 0 | 1 | No advance |
| Navier–Stokes 3D · family B | development | 82 | 14 | 68 | 0 | 0 | FD CG, FD MG-PCG, FD-FFT, Spectral |
| Vlasov–Poisson 4D · Landau | development | 84 | 0 | 84 | 0 | 0 | Bank, Centered Strang, Spectral Strang |
| Vlasov–Poisson 4D · two-stream | development | 56 | 0 | 56 | 0 | 0 | Bank, Centered Strang, Spectral Strang |
| Vlasov–Poisson 4D · Landau · endpoint | development | 58 | 0 | 58 | 0 | 0 | Bank, Centered Strang, Spectral Strang |
| Navier–Stokes 2D · double shear · endpoint | development | 1 | 0 | 0 | 0 | 1 | No advance |

Job 8490465 (landau_1) is excluded in full. At $n=256$ the coarse Strang transfer logged repeated requests for 68.72 GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.

Job 8490466 (stream_1) is excluded in full. At $n=256$ the coarse Strang transfer logged repeated requests for 68.72 GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.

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

Results are under `experiments/max-resolution/`. The Tufts namespace is `max-resolution`. Remaining limits include the small case count, evaluation fallback, finite menu and absence of fine-grid truth. Only consistency with the reference can be claimed beyond its original side.
