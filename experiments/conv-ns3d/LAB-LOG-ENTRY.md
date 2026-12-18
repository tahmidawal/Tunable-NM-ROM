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

## 2026-12-18

### Harder-family Navier–Stokes convergence and matched cost

Lane `experiments/conv-ns3d/` on Tufts `conv-ns3d`. 7 H200 jobs, 48,805 GPU-seconds (13.5569 GPU-hours). Jobs 8424523, 8432768, 8432769, 8432770, 8432778, 8436002, 8436009. All outputs and logs were verified and remote directories removed.

All 96 archived seed-zero matches reproduced, with maximum ratio difference 0. The replay of 6,144 trajectories differed in error by at most 2.99e-15. For the printed settings at the output times, median-matched speedups were 2.256–8.840× in published E1 and 2.224–6.643× in our native-grid repeat. Worst-case-matched speedups were 3.452–12.313× in E1 and 3.049–9.692× in the repeat.

On 16 new cases at five evolved output times, the model was faster in every comparison. The median-matched range was **1.492–4.741×** and the worst-matched range was **2.567–10.701×** across all settings. At every 0.01 on $128^3$, **the classical solver was faster for every median match** (0.376–0.593×). Worst matching on that grid gave 0.866–1.172×. The original spectral-tail check leaves these ratios provisional. The separate post-data check against a finer reference passed for every matched output mesh. The estimates use the frozen primary scores and include decoding and spectral mesh transfers.

For the accurate width-128 head on $128^3$ at spacing 0.04, speedups were 2.411 [1.154, 3.871]× at the median and 4.697 [4.247, 6.443]× at the worst case. At spacing 0.01, the same model took 60.84 ms. The median match took 28.47 ms, giving 0.468 [0.292, 0.584]×. The worst match took 52.72 ms, giving 0.866 [0.866, 1.198]×. The worst-match interval includes parity.

All 7 v2 jobs ran on node `pax010`, each with its own H200 during its allocation. The three held-out timing jobs overlapped one another and, at different times, `dev_1`, `fine_1`, and `verify_1`. Each speedup compares timings from the same job. In each held-out panel, drift checks compared timings during and after the first group with its warm baseline. The ratios spanned 0.942–1.003, with at most 2 slow calls per panel. We cannot rule out co-tenancy on the node as a source of timing noise.

- CN/AB2 time order was 2.053 [2.046, 4.132] with an unstable coarse step. The post-data stable-range estimate was 2.012 [2.011, 2.027]. FD-CG gave spatial order 1.992 [1.721, 2.050] and time order 2.263 [2.209, 3.003].
- Output error was flat by the registered band. The slope against $1/N$ was -0.0472 [-0.0485, -0.0400] (provisional under the primary tail test) and -0.0472 [-0.0485, -0.0400] with the finer A2 reference. The A2 median was 0.00646 on the finest grid.
- The original tight solves left no complete time ladders. A2 production estimates span 1.885–2.005. At width 128 the A2 production order was 1.885 [1.815, 1.886].
- The original width fit was unavailable. The A2 tight width slope was -0.632 [-0.709, -0.609] on 6 complete cases. Median error fell from 0.0088 to 0.00434.
- Against grid points the model exponent was 0.542 [0.536, 0.545], with evolution -0.00041 [-0.00083, -0.00025] and decode 0.855 [0.852, 0.862]. The stable-case A3 CN/AB2 exponent was 0.834 [0.821, 0.838]. Against steps, evolution gave 0.981 [0.978, 0.983] and A3 CN/AB2 gave 0.646 [0.601, 0.684].
- The finite-range quadrature slope was -2.487 [-3.351, -2.166] on 3 complete cases. The A2 estimate was -2.736 [-3.089, -2.251] on 8 cases.

The jobs reloaded 8,392 saved coefficient trajectories, rebuilt translations and fields independently in Fourier space, and reproduced the scores and fields within 2.98e-14. All 244 pairs of real negative controls failed the agreement test as required. Minimum discrepancies were 1.24 for case swaps and 0.729 for shifted times.

The older identifier check treated RK4 as a head because both names began with the same letter. The replay passed the stricter check. We corrected validation and selection before opening fresh cases. The separate iterative FD-CG comparator was missing from the initial inventory. A1 registered it before production. No primary number was replaced, no configuration was retuned, and no v1 finding was retracted.

Open issues include the sparse sample for worst-case matching, dense-output slowdowns, LM stagnation and instability of the coarse full-order steps. The fresh finest projection missed the primary threshold outside the matched grid sizes. See `DESIGN-v2.md`, `REPORT.md`, `v2/CONTROL.md` and `v2/MATCHES.md`.
