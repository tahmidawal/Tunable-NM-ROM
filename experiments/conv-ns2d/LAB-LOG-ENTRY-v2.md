### NS2D paper-scale follow-up on Tufts

Worktree branch exp/2026-12-17-conv-ns2d, lane experiments/conv-ns2d, namespace /cluster/tufts/paralab/tawal01/conv-ns2d. The earlier report and log entry are archived as the pilot. The v2 fits supersede its small bank and latency-range estimates.

classical 8411703 (NVIDIA A100-PCIE-40GB), flora 8412023 (NVIDIA H100 PCIe), florb 8412024 (NVIDIA H100 PCIe), florc 8412025 (NVIDIA H100 PCIe), flord 8412026 (NVIDIA H100 PCIe), match 8411785 (NVIDIA H100 PCIe), scale 8411779 (NVIDIA H200), span 8411772 (NVIDIA H100 PCIe), train 8411728 (NVIDIA H100 PCIe).

In the post-data floor check at widths 32, 64, 96, 128, GAL medians are 0.07804%, 0.01472%, 0.01051%, 0.01055%. The converged width slope is -1.499 [-2.312, -0.613]. LSPG medians are 0.0827%, 0.01308%, 0.01046%, 0.0104%. The converged width slope is -1.539 [-2.419, -0.574].

At width 64, dense-time speedups are 0.08524× [0.07267, 0.09265] for median matching, 0.07284× [0.06978, 0.07586] for worst-case matching and 0.08524× [0.07267, 0.09265] for both. A ratio below unity means the classical query is cheaper.

Spectral spatial error decays from 8.62e-03 to 1.18e-12. Time orders by self-convergence are 2.005 [2.002, 2.008] for CN/AB and 2.001 [2.000, 2.001] for FD. The FD space order is 1.993 [1.987, 2.001].

8 of 8 output-mesh fits are flat. 64 of 64 tested halving pairs qualify. At width 64, tight orders are 2.000 [2.000, 2.001] for GAL and 1.899 [1.779, 1.997] for LSPG.

The throughput-qualified exponents against grid points are 0.979 [0.976, 0.980] for the spectral solver, 0.823 [0.794, 0.828] for the full model and 0.909 [0.895, 0.915] for decoding.

Descriptive slopes against quadrature point count in width order are -8.763 [-8.918, -8.557], -9.168 [-9.349, -9.024], -9.503 [-9.636, -9.317], -9.580 [-9.780, -9.274].

Independent scoring reproduced 180,804 frame errors. The largest absolute difference was 7.35e-16. The smallest breaks under case swaps and time shifts were 1.03e+00 and 1.59e-02. Of 11,534 records, 6 failed validity. The v2 allocations consumed 0.9181 GPU-hours.

At side 128, spectral queries win the dense joint match at all widths. Speedups in width order are 0.1248× [0.1196, 0.1312], 0.08524× [0.07267, 0.09265], 0.06053× [0.04807, 0.08973], 0.03973× [0.03098, 0.05999]. No tested FD candidate met both criteria. The extension retained 15 LSPG and 16 GAL cases after a missed audit tolerance. The errors flatten at the two highest widths.

The first floor jobs 8411980, 8411981, 8411982, 8411983 failed the independent checkpoint lookup. They were excluded and rerun after a path fix. The registered width rates are descriptive because time refinement failed. The extended fits use the same threshold. The coarsest quadrature rule generated 5 solver failures.

Checksums, controls and raw repetitions are recorded in the lane. The accepted job directories were removed after transfer. The cost exponents cover the measured throughput range only. Open questions include sensitivity to retraining and longer horizons. See DESIGN-v2.md, REPORT.md and v2/checks/fits.json for the methods, intervals and comparison limits.
