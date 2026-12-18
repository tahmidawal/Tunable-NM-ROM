### NS2D v3 — thin double shear layers on Tufts

Lane experiments/conv-ns2d on exp/2026-12-17-conv-ns2d, cluster namespace /cluster/tufts/paralab/tawal01/conv-ns2d. The earlier smooth flows remain archived. The harder family and complete menu were frozen before opening the held-out cases.

classical 8424601 (NVIDIA A100-PCIE-40GB), floor 8424830 (NVIDIA A100 80GB PCIe), match2 8424829 (NVIDIA A100 80GB PCIe), pilot 8421301 (NVIDIA A100-PCIE-40GB), pilot2 8421623 (NVIDIA A100-PCIE-40GB), scale 8424662 (NVIDIA A100-PCIE-40GB), span 8424638 (NVIDIA H100 PCIe), train 8424516 (NVIDIA H100 PCIe).

The classical pilot first met 0.1% median error at sampled side 768. Below side 512, the missing Fourier modes force at least 0.2898% median error against that reference.

LSPG was faster at 0 of 4 matched widths when requiring both dense-time error thresholds. The widths are 32, 64, 96, 128. Values below unity favor the classical solver.

Over 20 evolved times, the cheapest joint match was strip/768/80 at 100.47 ms. Model times in width order were 129.90, 138.46, 156.46, 172.63 ms. The ratios of classical to model time were 0.7734× [0.7717, 0.7751], 0.7256× [0.724, 0.7274], 0.6421× [0.6395, 0.6439], 0.582× [0.5773, 0.5849].

Over 5 evolved times, the cheapest joint matches were strip/768/80 at 100.47 ms, strip/512/80 at 100.01 ms. The ratios of classical to model time were 0.7734× [0.7717, 0.7751], 0.7256× [0.724, 0.7274], 0.6421× [0.6395, 0.6439], 0.5793× [0.5764, 0.5842].

Q1 spectral error falls from 6.24e-02 to 5.48e-05. CN/AB time order is 1.998 [1.997, 1.998]. FD orders are 1.425 [1.392, 1.436] in space and 1.997 [1.996, 1.998] in time.

Q2 gives 8 flat fits out of 8. Q3 admits 80 of 80 halving pairs. At width 64 the tight orders are 1.996 [1.996, 1.998] for GAL and 0.959 [0.901, 1.014] for LSPG.

Q4 errors increased with width. GAL medians are 0.135%, 0.1775%, 0.2399%, 0.2867%. The converged width slope is 0.547 [0.495, 0.617]. LSPG medians are 0.135%, 0.1767%, 0.2374%, 0.2848%. The descriptive width slope is 0.541 [0.486, 0.611].

Post-data S1 used 2560 steps. LSPG medians are 0.135%, 0.1773%, 0.2392%, 0.2862%. The converged width slope is 0.545 [0.493, 0.615]. Independent projections of each held-out frame had median maximum errors of 0.12814%, 0.12741%, 0.1274%, 0.1274%.

Q5 grid-point exponents are 1.0283 [1.0277, 1.0284] for full-square spectral, 0.764 [0.760, 0.768] for the complete model and 0.939 [0.936, 0.940] for decoding.

Q6 descriptive slopes against quadrature count are -6.167 [-6.336, -6.091], -5.553 [-5.711, -5.444], -5.408 [-5.594, -5.256], -5.457 [-5.574, -5.297].

Original matching job 8424661 on NVIDIA A100-PCIE-40GB timed out after 3307 GPU seconds with 31 of 72 configurations logged as complete. It produced no accepted comparison. Its [log and accounting](v3/runs/wmatch) remain in the archive. S1 job 8424829 repeated the full menu with contiguous restriction and zero padding. The [copy checks](v3/checks/copy.log) gave identical coefficients for the tested square and strip shapes. Both attempts used the same bank, inputs, step counts, timing boundaries and selection rule.

The 9 v3 jobs used 1.6639 GPU-hours including incomplete work. Independent checks reproduced 121,038 frame scores with maximum discrepancy 1.78e-15. Every swapped-case and shifted-time control failed as intended. The smallest discrepancies were 2.72e-02 and 8.06e-04, both above 1.00e-06. The largest checked difference between coefficient and Fourier self-distances was 1.88e-17.

The original strip control compared different inputs and failed at 6.58e-05. P1 used identical projected inputs and passed at 4.63e-16. Invalid reduced study trajectories numbered 0. The report keeps both pilot versions.

Open questions include symmetry-breaking perturbations, longer integrations, retraining and other output sizes. See DESIGN-v3.md, REPORT.md and v3/checks/fits.json.
