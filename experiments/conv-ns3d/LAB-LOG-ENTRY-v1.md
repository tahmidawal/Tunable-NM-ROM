## 2026-12-17

### Original-family Navier–Stokes convergence and cost

Lane `exp/2026-12-17-conv-ns3d` under `experiments/conv-ns3d/`. Accepted Tufts `conv-ns3d` jobs were core2 (8409752, NVIDIA H100 PCIe), mesh1 (8408756, NVIDIA H200), mesh2 (8410670, NVIDIA H200). The lane used 2687 allocated GPU-seconds (0.7464 GPU-hours) including failed attempts.

- **Full order.** The registered CN/AB time order was 2.8730 [2.0470, 3.7928]. The three finest qualified steps gave 2.0095 [2.0047, 2.0117] (post-data sensitivity). The equal-step spectral errors at the two ends of the mode ladder were 3.51e-03 and 5.55e-14.
- **Output mesh.** The error slope in $h$ was 0.1256 [0.0002, 0.4228] (flatness not established). The median errors were 0.122%, 0.0909%, 0.0909%, 0.0909% in increasing mesh order.
- **Model time order.** For widths 48, 56, 64, the tight-solve orders were 1.7655 [1.6802, 1.9029] / 1.8775 [1.7931, 1.9231] / 1.9208 [1.8083, 1.9543].
- **Width.** The all-width rate was -1.2780 [-1.9072, -0.8995] (time and solver checks passed). The median errors at the finest step were 0.15%, 0.112%, 0.104%.
- **Query cost.** The fitted exponents in $n$ were 0.8206 [0.8196, 0.8229] (descriptive) for CN/AB, 0.0009 [0.0001, 0.0024] for reduced evolution, 0.8917 [0.8865, 0.8945] for decode and transfer, and 0.5766 [0.5618, 0.5832] for the complete model query. The post-data CN/AB repeat gave 0.8261 [0.8241, 0.8276] in $n$ and 0.5166 [0.5029, 0.5528] in step count.
- **Quadrature.** Distance to the finest shifted rule had finite-range slope -7.9960 [-8.2551, -7.2855] in $m$.

Job 8408757 (core1, 123 GPU-seconds) stopped when two norm calculations differed by 3.0518e-05 on an unidentified classical candidate. Its measurements are excluded. Amendment A1 retained the same rejection threshold and allowed the retry to finish other candidates. The retry excluded 18 comparator observations for score disagreement, 13 for nonfinite values and 68 for reference uncertainty.

Independent reconstruction covered 1440 saved model trajectories. The largest model score discrepancy was 2.018e-15. Including classical comparisons that passed the arithmetic check, the maximum was 4.657e-10. The smallest discrepancies after swapping cases and shifting output times were 1.41e+00 and 6.26e-01. The largest absolute change from the archived matching development scores was 1.94e-16. Across 3 accepted jobs, 0 saved model rollouts missed stationarity, 0 model scores missed the reference check and 0 paired solves missed the tolerance check. 2 primary timing fits and 0 repeat fits are descriptive under the drift and accuracy rules.

The 800-step reference missed the accuracy check for the full-order timing ladder. The post-data repeat used 1600 reference steps checked against 3200. Its largest reference change was 6.34e-07. Primary and repeat times were fitted separately.

The paper used a stored advection tensor. This study assembled it by shifted quadrature and checked its resolved limit. No paper measurement was retracted. Only development cases were used. Output sampling holds the projected bank fixed. The shifted quadrature is assembled offline. Transfer to new families, rebuilding the bank per mesh and the cost of direct online point evaluation remain open. The harder family was outside this registration.

The archives, generated `REPORT.md` and `checks/fits.json` are in the lane. The remote job directories were checksum-verified and removed.
