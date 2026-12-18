**Completed Q1–Q6 for the original NS3D family.** Three production jobs passed acceptance. All four attempts, including one failed run, consumed **0.7464 GPU-hours** of the 40-hour budget.

| Question | Result |
|---|---|
| Q1 — Full-order convergence | Spectral error fell from \(3.51\times10^{-3}\) to \(5.55\times10^{-14}\). CN/AB time order was 2.8730 registered, 2.0095 [2.0047, 2.0117] on the finer-step sensitivity fit. |
| Q2 — Output mesh | Slope 0.1256 [0.0002, 0.4228]. **Flatness was not established** across 32³–256³. Median error was 0.0909% on all three meshes from 64³ upward. |
| Q3 — Model time order | 1.7655, 1.8775, 1.9208 at widths 48, 56, 64. All halving pairs qualified. |
| Q4 — Width floor | Rate −1.2780 [−1.9072, −0.8995]. Median floors were 0.150%, 0.112%, 0.104%. |
| Q5 — Cost | Exponents in grid-point count were 0.0009 for evolution, 0.8917 for decode, 0.5766 for complete model queries. The finer-reference confirmation gave 0.8261 for CN/AB. |
| Q6 — Quadrature | Distance-to-finest slope −7.9960 [−8.2551, −7.2855] over the tested range. |

**Verification.** Jobs `8409752`, `8408756`, and `8410670` passed. Independent reconstruction of 1,440 saved trajectories reproduced model scores within \(2.018\times10^{-15}\). Both negative controls failed as intended. Both fine-grid spectral tails passed. Checksums, remote cleanup, and byte-identical regeneration were verified.

Failed job `8408757` and rejected classical comparisons remain documented. The paper's stored tensor was reproduced through shifted off-mesh quadrature. The harder family remains untested.

**Deliverables**

- [DESIGN.md](experiments/conv-ns3d/DESIGN.md)
- [REPORT.md](experiments/conv-ns3d/REPORT.md)
- [Convergence plots](experiments/conv-ns3d/curves.svg)
- [LAB-LOG-ENTRY.md](experiments/conv-ns3d/LAB-LOG-ENTRY.md)

Committed at `4fd369650e`. GitHub code-only mirror `bffacbcdc` verified. The worktree is clean, and `main` remains untouched.