## 2026-12-20

### Maximum resolution on H200 · exp/2026-12-19-max-resolution

The largest validated outputs were $32768^2$ and $1024^3$ for Burgers, $32768^2$ and $512^3$ for Navier–Stokes, and $288^4$ for both Vlasov–Poisson families. These are full device outputs. Accuracy was checked on a smaller lattice, so the extra points do not establish additional resolved physics.

**The model was faster in 10 of 45 eligible primary comparisons** against the fastest qualifying coarse solver including interpolation. The standard solver was faster in 35. Each comparison covers a single family, model and output grid. Both held-out median errors had to be at most 1%. Their actual errors can differ.

**Decoding took longer than solving at the largest grid for 8 of 8 primary model series.** In the Burgers cube at $n=1024$ the solve took 27.18 ms. Evaluating the fields took 399.99 seconds of the 400.02 seconds per query. The fitted exponents against grid count were 0.0016 for the solve and 1.0030 for decoding. The cost of returning the full grid grew almost linearly with its point count.

12 jobs used 40,864 GPU seconds (11.3511 GPU-hours) of the 60 GPU-hour budget.

The lane is `experiments/max-resolution/`. The Tufts namespace was `max-resolution`. Every accepted run used an NVIDIA H200, `jax_backend=gpu`, float64 and highest matmul precision. Each attempt links to its commit manifest. The archived result JSON records the GPU identifier, parameters, grid, seed, model, iteration counts, all timing repetitions and scores. Samples and coefficients are stored locally in per-attempt evidence archives, with [SHA256 hashes](LARGE_FILES.sha256). The collector checked hashes before removing each remote directory. Repeated cases matched the original draw parameters and the SHA256 hashes of the saved reference arrays. The fresh cases had distinct reference hashes.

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

The 10 retained jobs contributed 1,191 measured settings. We admitted 1,111 and rejected 80, including development screens. Across 2,686 saved returns the largest job replay discrepancy was 1.19e-14. The largest independent local score difference was 5.55e-17. The smallest score changes for the wrong case and wrong time were 0.0107 and 0.043. The largest gap between the stage sum and the separately timed total was 4.346%. The report contains 57 figures.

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

The primary count includes both family B models and excludes the post-data extensions. The primary Burgers cube comparator missed on held-out cases. The fresh-case replication is a separate sensitivity check. The earlier mixed-accuracy total plot cannot substantiate a common-target speedup. The new Burgers decoder pays for on-demand feature evaluation. Open questions include denser scoring, larger held-out cohorts, and extending the native methods past their time and memory reservations. See [the generated report](REPORT.md) and [design](DESIGN.md) for every measured point and omission.
