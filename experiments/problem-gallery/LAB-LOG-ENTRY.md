## 2026-12-19

### Problem gallery · regenerated fields and score checks

Branch `exp/2026-12-19-problem-gallery`, `experiments/problem-gallery/REPORT.md`, registered in `DESIGN.md`. Tufts `problem-gallery`, successful source `7116436276277e71d563e8f193dd891cffe7afd7`. 13 jobs used 1228 GPU-seconds (0.3411 GPU-hours). The first 5 jobs (8490418, 8490415, 8490417, 8490414, 8490416) failed on duplicate output keys. Retried unchanged science after A1. Checksummed, collected and removed every job directory. No training or new timings.

38 case trajectories, 24 illustrated, 77 PNGs. Provisional errors against finite references at the selected cost-split meshes, plus the nonlinear study’s dense score.

- Burgers 2D · 0.43562% median, 2.7488% worst, 1 outlier. Job 8490438.
- Burgers 3D · 0.366562% median, 1.9337% worst, 1 outlier. Job 8490435.
- Vortex pair · 0.0116719% median, 0.016597% worst, 0 outliers. Job 8490437.
- Double shear · 0.17654% median, 0.21662% worst, 0 outliers. Job 8490436.
- Navier–Stokes 3D · B · 0.181218% median, 0.24835% worst, 0 outliers. Job 8490433.
- Landau · 4.89207% median, 5.4715% worst, 0 outliers. Job 8490439.
- Two-stream · 3.32775% median, 3.5935% worst, 0 outliers. Job 8490440.
- Cold beams · 0.221034% median, 0.23245% worst, 0 outliers. Job 8490434.

Largest historical score gap 7.45e-16 and replay discrepancy 6.27e-14. Correct the one-percent interpretation of the old timing figure. At fixed cases, weights, tolerance and scoring nodes, increasing steps from 64 to 2048 reduced Landau to 0.193025% and two-stream to 0.145794%. On the original accuracy protocol the replays gave 0.235458% and 0.148777%. Including the initial fit raises square Burgers to 1.8337%. The family B timing uses the head, whereas the manuscript now emphasizes a denser span.

**Post-verification correction A2.** The earlier blanket control pass is withdrawn. Requiring both wrong peaks to reach 2× the true peak flags 2 of 122 comparisons. **The case swap fails to discriminate for two-stream case 4 at 64 steps.** On the full grid the swapped peak is 4.526% against 4.492% for the correct case, only 1.01×. The sampled ratio is 1.48×. This case is outside the original timing cohort. With 2,048 steps and the same tolerance, the full-grid swap ratio rises to 32.09×.

At the timed step count, the full six-case scores were 5.75% and 4.78%. Full 4D references were streamed. Jobs 8490439 and 8490440 supply block sums. Independent re-scoring against upstream `r2l` and `r2t` checks the sampled fields. The checkpoints agree to numerical precision, so loading them again only tests consistency. The corrections used archived data and no new jobs.

Open work includes cost at matched accuracy, timing the current paper model and longer nonlinear validation. The growth-rate fit is a short transient. No speed claim or numerical score was withdrawn in this replay. The coordinator can append this entry to the canonical log.
