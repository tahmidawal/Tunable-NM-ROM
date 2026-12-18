**V2 is complete, committed and synced.** The paper-scale model reached **0.010404% median error**, comfortably below the 0.1% target. However, the accuracy-matched spectral solver was **8.0–25.2× faster** across the four widths.

### Results

| Question | Result |
|---|---|
| Q1 | Spectral error fell from 8.62e-3 to 1.18e-12. CN/AB time order was 2.005 [2.002, 2.008]. FD space and time orders were 1.993 and 2.001. |
| Q2 | All eight output-mesh fits passed the flatness criterion. |
| Q3 | All 64 halving pairs qualified. At width 64, tight orders were 2.000 [2.000, 2.001] for Galerkin and 1.899 [1.779, 1.997] for LSPG. |
| Q4 | Converged width slopes were −1.499 [−2.312, −0.613] for Galerkin and −1.539 [−2.419, −0.574] for LSPG. Errors flatten beyond width 96. |
| Q5 | Throughput-qualified exponents were 0.979 [0.976, 0.980] spectral, 0.823 [0.794, 0.828] model and 0.909 [0.895, 0.915] decode. |
| Q6 | Descriptive quadrature slopes ranged from −8.763 to −9.580. |

The scaling ladder reached \(4096^2\) on an H200. The qualifying ranges were 512–4096 per side for spectral, 2048–4096 for the complete model and 1024–4096 for decoding.

### Accuracy-matched comparison

Dense-time results on \(128^2\), with speedup defined as classical time divided by model time.

| Width | LSPG floor | Median-matched speedup | Worst-matched speedup |
|---:|---:|---:|---:|
| 32 | 0.0827% | 0.1248× | 0.1248× |
| 64 | 0.01308% | 0.08524× | 0.07284× |
| 96 | 0.01046% | 0.06053× | 0.04838× |
| 128 | 0.0104% | 0.03973× | 0.03176× |

The report includes bootstrap intervals and joint matches for every width. No tested FD configuration met both thresholds.

### Execution and verification

- **13 Tufts jobs, 0.9181 GPU-hours**, including four rejected attempts. Nine jobs passed acceptance.
- Trained on 512 trajectories with 21 frames each.
- Independently reproduced 180,804 frame errors, with maximum discrepancy \(7.35\times10^{-16}\). Both negative controls failed as required.
- Verified checksums, byte-identical report regeneration and cluster cleanup.

The original 320-step floor failed the convergence criterion. A documented post-data extension to 1,280 steps passed. One LSPG audit trajectory and five coarse-quadrature trajectories failed solver validity and were excluded. The first extension batch failed a checkpoint-path check and was rerun.

Training-seed sensitivity, longer horizons and accuracy-matched performance on larger output meshes remain open.

### Deliverables

- [DESIGN-v2.md](experiments/conv-ns2d/DESIGN-v2.md)
- [REPORT.md](experiments/conv-ns2d/REPORT.md)
- [LAB-LOG-ENTRY.md](experiments/conv-ns2d/LAB-LOG-ENTRY.md)
- [Archived pilot report](experiments/conv-ns2d/REPORT-v1.md)
- [Reproduction instructions](experiments/conv-ns2d/v2/README.md)

Final commit `0a75c3f49b`, GitHub mirror `ec9a25a1f`. The worktree is clean.