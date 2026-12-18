**V3 is complete. The classical spectral solver remains faster at matched accuracy across all four widths**, even on the harder flow. The gap is substantially smaller than in v2.

The registered double-shear-layer problem first reached 0.1% median spectral error at **768²**. The verified 2048² reference passed both spatial and temporal refinement checks.

### Accuracy-matched results

Dense-time comparison on 12 held-out cases, including interpolation, decoding and host transfers. Ratios below one favor the classical solver.

| Width | Model median error | Model time | Classical time | Classical/model ratio [95% CI] |
|---:|---:|---:|---:|---:|
| 32 | 0.1349% | 129.90 ms | 100.47 ms | 0.7734 [0.7717, 0.7751] |
| 64 | 0.1727% | 138.46 ms | 100.47 ms | 0.7256 [0.724, 0.7274] |
| 96 | 0.2223% | 156.46 ms | 100.47 ms | 0.6421 [0.6395, 0.6439] |
| 128 | 0.2742% | 172.63 ms | 100.47 ms | 0.5820 [0.5773, 0.5849] |

The joint winner was the symmetry-aware 768-side spectral solver with 80 steps. Full-square spectral comparisons also favored classical solving. The report includes separate median, worst-case and joint comparisons for both scoring windows.

### Q1–Q6

- **Q1:** Spectral decay, CN/AB time order 1.998. FD spatial and temporal orders 1.425 and 1.997.
- **Q2:** All eight fits met the registered practical-flatness criterion.
- **Q3:** All 80 halving pairs qualified. At width 64, GAL order was 1.996 and LSPG order was 0.959.
- **Q4:** Error increased with width. The finer-step LSPG check confirmed a slope of +0.545 [0.493, 0.615]. Best aligned projection error plateaued near 0.1274%.
- **Q5:** Saturated grid-point exponents were 1.0283 for spectral, 0.764 for the complete model and 0.939 for decoding. Evolution stayed between 42.94 and 43.27 ms.
- **Q6:** Descriptive quadrature slopes ranged from −6.167 to −5.408.

### Execution and verification

Nine Tufts GPU jobs consumed **1.6639 GPU-hours**, including the original matching timeout. The registered S1 implementation completed the identical menu using verified equivalent Fourier copies. Both attempts and the corrected pilot control are documented.

Independent reconstruction reproduced 121,038 frame scores within 1.78e-15. All negative controls failed as intended. All 24 matching comparisons were independently reproduced. V1, v2 and v3 reports passed byte-identical regeneration.

All cluster job directories were cleaned up. The worktree is clean, committed at `efe8200cee`, and synced to mirror `8d990700f`.

**Open questions** include the increasing rollout error with width, symmetry-breaking flows, longer horizons and retraining variability.

- [DESIGN-v3.md](experiments/conv-ns2d/DESIGN-v3.md)
- [REPORT.md](experiments/conv-ns2d/REPORT.md)
- [LAB-LOG-ENTRY.md](experiments/conv-ns2d/LAB-LOG-ENTRY.md)
- [Convergence and cost figure](experiments/conv-ns2d/v3/checks/study.png)