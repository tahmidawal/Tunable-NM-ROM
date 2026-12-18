## 2026-12-18

### Cost split at fixed reduced resolution

8 Tufts simulation jobs used 2.4261 allocated GPU-hours in `cost-split`. Failed attempts total 0. Excluded method and mesh combinations total 2.

| Attempt | Job | State | GPU | Seconds | Commit |
|---|---|---|---|---|---|
| b2_1 | 8471517 | COMPLETED | NVIDIA A100 80GB PCIe | 488 | db156e2f0e34 |
| b3_1 | 8471514 | COMPLETED | NVIDIA H200 | 742 | db156e2f0e34 |
| easy_1 | 8471515 | COMPLETED | NVIDIA A100-PCIE-40GB | 2759 | db156e2f0e34 |
| fine_1 | 8471683 | COMPLETED | NVIDIA H200 | 771 | e9cfd8e48875 |
| hard_1 | 8471513 | COMPLETED | NVIDIA H200 | 673 | db156e2f0e34 |
| landau_1 | 8471518 | COMPLETED | NVIDIA A100 80GB PCIe | 703 | db156e2f0e34 |
| shear_1 | 8471516 | COMPLETED | NVIDIA A100 80GB PCIe | 1912 | db156e2f0e34 |
| stream_1 | 8471519 | COMPLETED | NVIDIA A100 80GB PCIe | 686 | db156e2f0e34 |

**Same mesh, different accuracy.** At the largest side the classical method has lower median error in 6 of 7 families. ROM error is 1.361× to 1619× the classical error there. In three-dimensional NS the ROM has lower error (0.7091× the FD-FFT error). Several classical solutions are over-resolved for the ROM's accuracy. **The timings establish no accuracy-matched speedup.** Panels ran on different GPUs. Compare time constants only within the same allocation.

**The march is empirically flat in every family. The full ROM query grows with mesh size.** Total-time exponents range from 0.033 to 0.416. The registered test supports a flat march in 5 of 7 primary panels. The vortex-pair window is too short and the original three-dimensional NS spectral curve is incomplete. Those two estimates are descriptive. The flatness threshold applies to the march alone.

The classical method is the fastest one at the last mesh among those accepted on every size in that job. All error columns are provisional medians on the scoring lattice against finite references. An error ratio above unity favors the classical method. The ratio uses unrounded errors.

| Family | Max $L$ | March $\alpha$ [CI] | Total $\alpha$ [CI] | ROM iterations/step | Classical method | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| Burgers 2D | 5120 | 0.003 [0.001, 0.004] | 0.136 [0.134, 0.136] | 1.02 | CC | 0.4274% | 0.312% | 1.37× |
| Burgers 3D | 384 | 0.001 [-0.00021, 0.001] | 0.150 [0.144, 0.151] | 2.06 | CC | 0.3666% | 0.2694% | 1.361× |
| NS 2D · vortex pair | 5120 | 0.001 [-0.003, 0.028] descriptive | 0.301 [0.296, 0.344] descriptive | 4.238 | Spectral | 0.01167% | 7.234e-05% | 161.3× |
| NS 2D · double shear | 5120 | 0.001 [0.001, 0.002] | 0.033 [0.032, 0.033] | 2–3.006 | Spectral strip | 0.1765% | 0.000109% | 1619× |
| NS 3D · family B | 320 | 0.001 [-0.001, 0.018] descriptive | 0.416 [0.415, 0.416] descriptive | 3 fixed | FD-FFT | 0.1812% | 0.2556% | 0.7091× |
| Vlasov–Poisson · Landau | 144 | 0.006 [0.002, 0.011] | 0.188 [0.184, 0.190] | 3 | Centered Strang | 4.892% | 0.5401% | 9.058× |
| Vlasov–Poisson · two-stream | 144 | 0.006 [0.001, 0.009] | 0.176 [0.173, 0.181] | 3.297 | Spectral Strang | 3.328% | 1.345% | 2.474× |

**Post-data sensitivity** (excluded from the primary totals)

| Family | Max $L$ | March $\alpha$ [CI] | Total $\alpha$ [CI] | ROM iterations/step | Classical method | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| NS 3D · family B (post-data sensitivity) | 320 | -0.001 [-0.001, -0.00025] post-data | 0.175 [0.175, 0.176] post-data | 3 fixed | FD-FFT | 0.1812% | 0.2556% | 0.7091× |

**Descriptive, post-data.** Among accepted methods and sizes in each original job, select the lowest median time whose median sampled error is at or below the ROM median error at its largest grid. The same cases set the target and select the winner. **Every selected classical output is on a coarser grid. Upsampling was not timed.** The time multiple divides the selected classical time by the largest-grid ROM total, including encoding and decoding. A value below unity means the coarser query finished sooner. This search cannot establish a registered matched-accuracy comparison.

| Family | ROM $L$ | ROM median error | ROM total ms | Selected classical method | Coarser $L$ | Classical median error | Classical ms | Time multiple, coarse classical over ROM |
|---|---|---|---|---|---|---|---|---|
| Burgers 2D | 5120 | 0.4274% | 50.65 | CC | 256 | 0.3167% | 41.72 | 0.8236× |
| Burgers 3D | 384 | 0.3666% | 71.53 | CC | 64 | 0.3122% | 52.28 | 0.7309× |
| NS 2D · vortex pair | 5120 | 0.01167% | 113.3 | Spectral | 256 | 7.234e-05% | 50.09 | 0.442× |
| NS 2D · double shear | 5120 | 0.1765% | 53.97 | Spectral strip | 1024 | 0.005396% | 83.6 | 1.549× |
| NS 3D · family B | 320 | 0.1812% | 53.01 | Spectral | 128 | 0.05797% | 256.7 | 4.842× |
| Vlasov–Poisson · Landau | 144 | 4.892% | 25.74 | Spectral Strang | 32 | 0.6416% | 23.21 | 0.9016× |
| Vlasov–Poisson · two-stream | 144 | 3.328% | 25.26 | Spectral Strang | 32 | 1.346% | 22.91 | 0.9069× |

Decoding dominates encoding at every largest mesh. It also exceeds the march in NS 3D · family B, Vlasov–Poisson · Landau, Vlasov–Poisson · two-stream. The march remains the largest stage in the other families. Only NS uses an encoder that scans a grid growing with mesh size. The vortex pair and the cube read the full field, while double shear reads one periodic strip. Burgers samples the input at fixed resolution. Vlasov encodes two scalar parameters. The hypothesis that a full-field encoder scales like a classical solve is untested in Burgers and Vlasov.

The 1.02 Burgers 2D iterations per step reflect the 1e-03 stationarity tolerance. NS 3D uses 3 fixed sweeps per step by design.

For vortex-pair pressure solves from $L=256$ to $L=1024$, median CG iterations per step rise from 210.1 to 856.3. Multigrid-preconditioned CG uses 5.005 to 5.855 cycles over the same endpoints. The reduced model uses 4.238 nonlinear iterations per step. These counts describe different units of work. Timings measure their costs.

Multigrid demonstrates preconditioning and iteration counts. FD-FFT was faster at all 12 shared NS sizes across the panels. The iterative methods covered shorter ladders and served as diagnostics. The main classical comparisons use the direct solvers.

Classical step counts stay fixed as $n$ increases. For an advective CFL limit $\Delta t\propto L^{-1}$, holding the final time fixed would multiply the step count by a factor proportional to $n^{1/d}$. With linear cost per step, the resulting classical exponent would be $1+1/d>1$. This is a scaling argument, not a measured fit.

The cached basis has $(L-1)^d$ interior rows and $R$ columns. It occupies $8(L-1)^d R$ bytes in double precision. The $n\times R$ estimate includes the boundary rows that the implementation supplies by zero padding. The table gives actual array storage in decimal GB. Weights and temporary buffers require additional memory. The model reuses this table across queries at a given mesh and width. **All online times exclude its construction.**

Post-data setup benchmark, job 8475142 on NVIDIA H200, commit `d0e02e584d9b`. After one warm build, each size has 3 timed builds with a fresh GPU burn before each. Times include coordinate generation, transfers, feature evaluation, rotation, assembly and synchronization. They exclude model loading, fixed-operator setup, compilation and validation. Every build passed the host basis check, coefficient replay and both negative controls. Worst discrepancy 2.538e-14. These measurements come from a separate allocation and cannot be added to the online timings.

| Family | $L$ | Interior rows | $R$ | GB | Median build ms | Min ms | Max ms |
|---|---|---|---|---|---|---|---|
| Burgers 2D | 256 | 65025 | 128 | 0.066586 | 7.164 | 6.973 | 7.458 |
| Burgers 2D | 512 | 261121 | 128 | 0.26739 | 22.73 | 22.66 | 22.74 |
| Burgers 2D | 1024 | 1046529 | 128 | 1.0716 | 85.97 | 85.91 | 87.1 |
| Burgers 2D | 2048 | 4190209 | 128 | 4.2908 | 354.7 | 354.3 | 355.2 |
| Burgers 2D | 3072 | 9431041 | 128 | 9.6574 | 807.1 | 805.8 | 808.3 |
| Burgers 2D | 4096 | 16769025 | 128 | 17.171 | 1480 | 1479 | 1484 |
| Burgers 2D | 5120 | 26204161 | 128 | 26.833 | 2335 | 2335 | 2340 |
| Burgers 3D | 64 | 250047 | 256 | 0.5121 | 106.6 | 106.1 | 106.9 |
| Burgers 3D | 128 | 2048383 | 256 | 4.1951 | 917.2 | 905.4 | 919.1 |
| Burgers 3D | 192 | 6967871 | 256 | 14.27 | 3192 | 3192 | 3201 |
| Burgers 3D | 256 | 16581375 | 256 | 33.959 | 7610 | 7601 | 7611 |
| Burgers 3D | 320 | 32461759 | 256 | 66.482 | 1.494e+04 | 1.492e+04 | 1.495e+04 |
| Burgers 3D | 384 | 56181887 | 256 | 115.06 | 2.59e+04 | 2.586e+04 | 2.59e+04 |

Excluded from cost claims — NS 3D · family B Spectral at $L=256$ (nonfinite cases 0, 1), NS 3D · family B Spectral at $L=320$ (nonfinite cases 0, 1). Amendment A2 tests 640 spectral steps after the 160-step failures. The new spectral curve passes at 7 of 7 sizes. The original exclusions stand. No prior result was retracted.

**Post-data double-shear sensitivity A5.** Keeping only sizes in the original fit that resolve every bank frequency ($L=1024, 1536, 2048, 3072, 4096, 5120$), the march slope is 0.001 [0.001, 0.002], the I/O slope is 0.900 [0.898, 0.903] and the spectral strip slope is 0.971 [0.971, 0.972]. The absolute I/O slope gap is 0.07143, within the 0.15 limit. The model iteration range is 2–2 per step. The registered fit remains unchanged.

Across 204 accepted cells, the largest replay discrepancy is 1.102e-14. The smallest changes from swapping cases and shifting times are 0.01819 and 0.07352. A second check on the pulled samples and references reproduced scores within 2.645e-14 and repeated both controls. The largest accepted stage-sum discrepancy is 3.768%.

All accepted timing calls passed the independent score check. Wrong-case and shifted-time controls failed as required. Excluded cells and failed attempts are listed in the report. No historical result is superseded by an equal-accuracy claim. The fixed head count and finite reference grids limit interpretation. Accuracy matching and asymptotic guarantees remain open.

Branch `exp/2026-12-18-cost-split`, directory `experiments/cost-split/`. See `DESIGN.md`, `REPORT.md` and `checks/summary.json`.
