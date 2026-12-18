# What changes when the output grid grows?

This study separates input projection, latent evolution and full-field reconstruction on a GPU. Query timings are final for accepted cells, with a post-data accuracy comparison and setup benchmark.

**Same mesh, different accuracy.** At the largest side the classical method has lower median error in 6 of 7 families. ROM error is 1.361× to 1619× the classical error there. In three-dimensional NS the ROM has lower error (0.7091× the FD-FFT error). Several classical solutions are over-resolved for the ROM's accuracy. **The timings establish no accuracy-matched speedup.** Panels ran on different GPUs. Compare time constants only within the same allocation.

## Cost versus mesh size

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

Decoding dominates encoding at every largest mesh. It also exceeds the march in NS 3D · family B, Vlasov–Poisson · Landau, Vlasov–Poisson · two-stream. The march remains the largest stage in the other families. Only NS uses an encoder that scans a grid growing with mesh size. The vortex pair and the cube read the full field, while double shear reads one periodic strip. Burgers samples the input at fixed resolution. Vlasov encodes two scalar parameters. The hypothesis that a full-field encoder scales like a classical solve is untested in Burgers and Vlasov.

The 1.02 Burgers 2D iterations per step reflect the 1e-03 stationarity tolerance. NS 3D uses 3 fixed sweeps per step by design.

## Cheapest classical run on the existing ladder meeting the ROM median error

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

**Separate post-data time-step sensitivity**

| Family | ROM $L$ | ROM median error | ROM total ms | Selected classical method | Coarser $L$ | Classical median error | Classical ms | Time multiple, coarse classical over ROM |
|---|---|---|---|---|---|---|---|---|
| NS 3D · family B (post-data sensitivity) | 320 | 0.1812% | 52.9 | Spectral | 128 | 0.03586% | 1012 | 19.13× |

## Encoding and decoding at the largest grid

Combined encoding and decoding satisfy both the slope and endpoint criteria in 2 primary panels. In planar Burgers and both phase-space families, I/O grows more slowly than the similarity criterion allows. The error ratio again divides the ROM median by the same-grid classical median.

| Family | $n$ | Classical method | Classical $\alpha$ [CI] | I/O $\alpha$ [CI] | Similar and cheaper? | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| Burgers 2D | 26214400 | CC | 1.075 [1.071, 1.078] | 0.896 [0.888, 0.903] | no | 0.4274% | 0.312% | 1.37× |
| Burgers 3D | 56623104 | CC | 1.042 [1.041, 1.049] | 0.925 [0.924, 0.925] | yes | 0.3666% | 0.2694% | 1.361× |
| NS 2D · vortex pair | 26214400 | Spectral | 1.045 [1.032, 1.047] descriptive | 0.740 [0.737, 0.743] descriptive | unresolved | 0.01167% | 7.234e-05% | 161.3× |
| NS 2D · double shear | 26214400 | Spectral strip | 0.793 [0.793, 0.794] | 0.744 [0.740, 0.747] | yes | 0.1765% | 0.000109% | 1619× |
| NS 3D · family B | 32768000 | FD-FFT | 1.018 [1.018, 1.019] descriptive | 0.509 [0.509, 0.510] descriptive | unresolved | 0.1812% | 0.2556% | 0.7091× |
| Vlasov–Poisson · Landau | 429981696 | Centered Strang | 0.980 [0.980, 0.981] | 0.750 [0.747, 0.752] | no | 4.892% | 0.5401% | 9.058× |
| Vlasov–Poisson · two-stream | 429981696 | Spectral Strang | 0.979 [0.979, 0.979] | 0.729 [0.724, 0.735] | no | 3.328% | 1.345% | 2.474× |
| NS 3D · family B (post-data sensitivity) | 32768000 | FD-FFT | 0.915 [0.915, 0.916] post-data | 0.226 [0.224, 0.227] post-data | no | 0.1812% | 0.2556% | 0.7091× |

## Offline cost of the Burgers decoder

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

## Iterations and solver choice

For vortex-pair pressure solves from $L=256$ to $L=1024$, median CG iterations per step rise from 210.1 to 856.3. Multigrid-preconditioned CG uses 5.005 to 5.855 cycles over the same endpoints. The reduced model uses 4.238 nonlinear iterations per step. These counts describe different units of work. Timings measure their costs.

Multigrid demonstrates preconditioning and iteration counts. FD-FFT was faster at all 12 shared NS sizes across the panels. The iterative methods covered shorter ladders and served as diagnostics. The main classical comparisons use the direct solvers.

Classical step counts stay fixed as $n$ increases. For an advective CFL limit $\Delta t\propto L^{-1}$, holding the final time fixed would multiply the step count by a factor proportional to $n^{1/d}$. With linear cost per step, the resulting classical exponent would be $1+1/d>1$. This is a scaling argument, not a measured fit.

Excluded from cost claims — NS 3D · family B Spectral at $L=256$ (nonfinite cases 0, 1), NS 3D · family B Spectral at $L=320$ (nonfinite cases 0, 1). Amendment A2 tests 640 spectral steps after the 160-step failures. The new spectral curve passes at 7 of 7 sizes. The original exclusions stand. No prior result was retracted.

Across 204 accepted cells, the largest replay discrepancy is 1.102e-14. The smallest changes from swapping cases and shifting times are 0.01819 and 0.07352. A second check on the pulled samples and references reproduced scores within 2.645e-14 and repeated both controls. The largest accepted stage-sum discrepancy is 3.768%.

## Measurement and interpretation

Each panel has 4 paired cases with 3 timed repetitions, one job and one GPU. Compile and warm each function, burn the GPU for at least 0.2 seconds before measurement and synchronize after each stage. Time a separate chained call with a single final barrier for total latency. Start with device-resident inputs. Charge the reduced residual and Jacobian to the march. Exclude offline table construction, compilation, host transfer and error checks.

Fit $t=Cn^\alpha$ on the medians of case-specific repetition medians. The horizontal coordinate is $n=L^d$. Use the longest suffix where the direct comparator processes at least 70% of peak grid points per second. Use CC for Burgers, spectral CN/AB2 for NS and spectral Strang for Vlasov. A failed proxy cell or fewer than three qualifying sizes triggers a descriptive fit on the last three accepted sizes of that curve. Paired 95% percentile intervals use 2000 whole-case draws at seed 20261211. They condition on the chosen window and measured times. They do not estimate training or machine variability.

Flat requires the entire march interval within $\pm 0.1$. Similar requires an absolute I/O slope difference of at most 0.15. Cheaper requires lower combined I/O cost at the last grid. The stage-sum tolerance is 20%. The shading on the time and iteration plots marks the march fit window. Separate labels identify registered, descriptive and post-data fits. Shorter comparator windows are listed in each fit table. The $n^1$ and $n^0$ guides show linear and constant cost with arbitrary vertical offsets. Direct solutions have no iteration series.

## Validation before timing

Burgers 2D agreement with the existing implementation was CC 5.509e-17, UB 6.74e-17 in relative norm.

Burgers 3D agreement with the existing implementation was CC 4.685e-17, UB 5.276e-17 in relative norm.

Vlasov–Poisson · Landau agreement with the existing implementation was march 0 in relative norm.

Vlasov–Poisson · two-stream agreement with the existing implementation was march 0 in relative norm.

| Family | System | Test side | Geometric factor | Factors by cycle | Largest solution gap | Largest trajectory gap |
|---|---|---|---|---|---|---|
| NS 2D · vortex pair | pressure | 32 | 0.1186 | 0.02615, 0.1549, 0.174, 0.1805, 0.1847 | 2.918e-08 | 7.482e-09 |
| NS 2D · vortex pair | viscous | 32 | 0.09852 | 0.0253, 0.1245, 0.1398, 0.144, 0.1464 | 2.732e-08 | 7.482e-09 |
| NS 2D · double shear | pressure | 32 | 0.1186 | 0.02615, 0.1549, 0.174, 0.1805, 0.1847 | 2.918e-08 | 7.482e-09 |
| NS 2D · double shear | viscous | 32 | 0.09852 | 0.0253, 0.1245, 0.1398, 0.144, 0.1464 | 2.732e-08 | 7.482e-09 |
| NS 3D · family B | pressure | 32 | 0.1765 | 0.03542, 0.1971, 0.269, 0.295, 0.309 | 5.957e-08 | 1.888e-08 |
| NS 3D · family B | viscous | 32 | 0.152 | 0.03414, 0.1678, 0.2245, 0.2455, 0.2567 | 4.42e-08 | 1.888e-08 |
| NS 3D · family B (post-data sensitivity) | pressure | 32 | 0.1765 | 0.03542, 0.1971, 0.269, 0.295, 0.309 | 5.957e-08 | 1.888e-08 |
| NS 3D · family B (post-data sensitivity) | viscous | 32 | 0.152 | 0.03414, 0.1678, 0.2245, 0.2455, 0.2567 | 4.42e-08 | 1.888e-08 |

The V-cycle uses symmetric weighted Jacobi smoothing, full weighting, multilinear prolongation and an exact coarse FFT. The centered pressure stencil couples sites two steps apart. Each parity subgrid has its own constant null mode. Pressure and diffusion counts for MG-PCG equal V-cycles applied per time step. The initial projection is charged to time and recorded separately.

Save each timed field on common score nodes. Reconstruct model fields independently on the host from saved coefficients and re-score classical fields from disk. Require normalized field and score gaps below 1e-08. Swapping cases and shifting the positive output times must change scores by more than 1e-07.

## Burgers 2D

![Time and iterations against mesh size](figures/burgers2d.png)

[Figure data](figures/burgers2d.json)

### Burgers 2D

Seed 20260927, width 128, rule `fib4181`. March 50 steps to $T=0.25$ with 5 positive output times. Reference side 2048 with 200 steps. Score side 128.

**Largest grid, $L=5120$.** Provisional median errors are 0.4274% for the ROM and 0.312% for CC. ROM error divided by classical error is **1.37×**. The time curves compare output grids at different accuracy levels.

The weak residual uses 512 tests and 4181 off-grid samples. The nonlinear full-order systems use Newton with DST-preconditioned BiCGStab.

The median of 1.02 LM iterations per step reflects the production stationarity tolerance of 1e-03. Changing the stopping rule could change that count.

Median iteration count stays within 10% across the accepted ladder — yes. The largest split discrepancy is 1.347%. 0 of 7 sizes exceed 20%.

At $L=5120$, CC takes 4560 ms. Encoding and decoding together take 19.46 ms. March flat — yes. I/O slope similar with smaller endpoint cost — no.

The absolute I/O slope gap is 0.1791 compared with the limit 0.15.

Times and provisional median errors use the largest side common to that curve and the ROM. All stages share the error of the returned ROM field.

| Curve | Fit sides | $\alpha$ [CI] | Common $L$ | Common $n$ | Curve ms | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| CC | 1024, 2048, 3072, 4096, 5120 | 1.075 [1.071, 1.078] | 5120 | 26214400 | 4560 | 0.4274% | 0.312% | 1.37× |
| UB | 1024, 2048, 3072, 4096, 5120 | 1.075 [1.066, 1.079] | 5120 | 26214400 | 5336 | 0.4274% | 1.786% | 0.2394× |
| Encode | 1024, 2048, 3072, 4096, 5120 | -0.006 [-0.020, 0.015] | 5120 | 26214400 | 0.1636 | 0.4274% | — | — |
| March | 1024, 2048, 3072, 4096, 5120 | 0.003 [0.001, 0.004] | 5120 | 26214400 | 31.35 | 0.4274% | — | — |
| Decode | 1024, 2048, 3072, 4096, 5120 | 0.940 [0.937, 0.947] | 5120 | 26214400 | 19.29 | 0.4274% | — | — |
| Encode + decode | 1024, 2048, 3072, 4096, 5120 | 0.896 [0.888, 0.903] | 5120 | 26214400 | 19.46 | 0.4274% | — | — |
| ROM total | 1024, 2048, 3072, 4096, 5120 | 0.136 [0.134, 0.136] | 5120 | 26214400 | 50.65 | 0.4274% | — | — |

Of 21 cells, 21 pass. The largest accepted replay discrepancy is 3.782e-15. The smallest wrong-case and shifted-time score changes are 0.8166 and 0.3809.

**Reduced stages** in milliseconds per query, with the march also divided by its step count.

| $L$ | Encode | March | Decode | I/O | Total | March/step | Split gap |
|---|---|---|---|---|---|---|---|
| 256 | 0.1684 | 30.56 | 0.2285 | 0.4054 | 31.04 | 0.6112 | 0.3423% |
| 512 | 0.1674 | 31.36 | 0.367 | 0.5326 | 31.49 | 0.6271 | 1.347% |
| 1024 | 0.1668 | 31.06 | 0.9404 | 1.093 | 32.1 | 0.6212 | 0.1499% |
| 2048 | 0.165 | 30.82 | 3.171 | 3.341 | 34.05 | 0.6165 | 0.392% |
| 3072 | 0.1632 | 31.06 | 6.95 | 7.112 | 38.06 | 0.6212 | 0.3171% |
| 4096 | 0.1648 | 31.08 | 12.46 | 12.62 | 43.7 | 0.6217 | 0.003382% |
| 5120 | 0.1636 | 31.35 | 19.29 | 19.46 | 50.65 | 0.6271 | 0.2754% |

<details>
<summary>All costs, counts and sampled errors by configuration</summary>

Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.

| $L$ | Method | Steps | ms/run | ms/step | Iterations per step | Median error | Worst error | Outliers |
|---|---|---|---|---|---|---|---|---|
| 256 | CC | 27 | 41.72 | 1.545 | newton 2.037, bicgstab 7.852 | 0.3167% | 0.4618% | 0 |
| 256 | ROM | 50 | 31.04 | 0.6209 | model 1.02 | 0.4356% | 2.749% | 1 |
| 256 | UB | 25 | 46.68 | 1.867 | newton 2.12, bicgstab 9.76 | 2.083% | 2.561% | 0 |
| 512 | CC | 27 | 61.69 | 2.285 | newton 2.037, bicgstab 7.815 | 0.3132% | 0.443% | 0 |
| 512 | ROM | 50 | 31.49 | 0.6299 | model 1.02 | 0.4295% | 2.751% | 1 |
| 512 | UB | 25 | 71.19 | 2.848 | newton 2.12, bicgstab 9.88 | 1.927% | 2.31% | 0 |
| 1024 | CC | 27 | 145 | 5.371 | newton 2.037, bicgstab 7.815 | 0.3123% | 0.4383% | 0 |
| 1024 | ROM | 50 | 32.1 | 0.6421 | model 1.02 | 0.4285% | 2.751% | 1 |
| 1024 | UB | 25 | 170.1 | 6.802 | newton 2.12, bicgstab 9.88 | 1.862% | 2.231% | 0 |
| 2048 | CC | 27 | 624.3 | 23.12 | newton 2.037, bicgstab 7.815 | 0.3121% | 0.4372% | 0 |
| 2048 | ROM | 50 | 34.05 | 0.681 | model 1.02 | 0.4274% | 2.752% | 1 |
| 2048 | UB | 25 | 728 | 29.12 | newton 2.12, bicgstab 9.92 | 1.814% | 2.245% | 0 |
| 3072 | CC | 27 | 1649 | 61.06 | newton 2.037, bicgstab 7.815 | 0.312% | 0.437% | 0 |
| 3072 | ROM | 50 | 38.06 | 0.7612 | model 1.02 | 0.4274% | 2.752% | 1 |
| 3072 | UB | 25 | 1924 | 76.95 | newton 2.12, bicgstab 9.9 | 1.798% | 2.254% | 0 |
| 4096 | CC | 27 | 2795 | 103.5 | newton 2.037, bicgstab 7.796 | 0.312% | 0.4369% | 0 |
| 4096 | ROM | 50 | 43.7 | 0.874 | model 1.02 | 0.4274% | 2.752% | 1 |
| 4096 | UB | 25 | 3267 | 130.7 | newton 2.12, bicgstab 9.92 | 1.79% | 2.258% | 0 |
| 5120 | CC | 27 | 4560 | 168.9 | newton 2.037, bicgstab 7.796 | 0.312% | 0.4368% | 0 |
| 5120 | ROM | 50 | 50.65 | 1.013 | model 1.02 | 0.4274% | 2.752% | 1 |
| 5120 | UB | 25 | 5336 | 213.4 | newton 2.12, bicgstab 9.92 | 1.786% | 2.261% | 0 |

</details>

## Burgers 3D

![Time and iterations against mesh size](figures/burgers3d.png)

[Figure data](figures/burgers3d.json)

### Burgers 3D

Seed 923801, width 256, rule `gl24`. March 25 steps to $T=0.25$ with 5 positive output times. Reference side 256 with 100 steps. Score side 32.

**Largest grid, $L=384$.** Provisional median errors are 0.3666% for the ROM and 0.2694% for CC. ROM error divided by classical error is **1.361×**. The time curves compare output grids at different accuracy levels.

The weak residual uses 1027 tests and 13824 off-grid samples. The nonlinear full-order systems use Newton with DST-preconditioned BiCGStab.

Median iteration count stays within 10% across the accepted ladder — yes. The largest split discrepancy is 0.7479%. 0 of 6 sizes exceed 20%.

At $L=384$, CC takes 7327 ms. Encoding and decoding together take 30.4 ms. March flat — yes. I/O slope similar with smaller endpoint cost — yes.

The absolute I/O slope gap is 0.1175 compared with the limit 0.15.

Times and provisional median errors use the largest side common to that curve and the ROM. All stages share the error of the returned ROM field.

| Curve | Fit sides | $\alpha$ [CI] | Common $L$ | Common $n$ | Curve ms | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| CC | 128, 192, 256, 320, 384 | 1.042 [1.041, 1.049] | 384 | 56623104 | 7327 | 0.3666% | 0.2694% | 1.361× |
| UB | 128, 192, 256, 320, 384 | 1.057 [1.053, 1.134] | 384 | 56623104 | 8742 | 0.3666% | 2.09% | 0.1754× |
| Encode | 128, 192, 256, 320, 384 | 0.00014 [-0.003, 0.002] | 384 | 56623104 | 0.2801 | 0.3666% | — | — |
| March | 128, 192, 256, 320, 384 | 0.001 [-0.00021, 0.001] | 384 | 56623104 | 41.35 | 0.3666% | — | — |
| Decode | 128, 192, 256, 320, 384 | 0.987 [0.986, 0.987] | 384 | 56623104 | 30.12 | 0.3666% | — | — |
| Encode + decode | 128, 192, 256, 320, 384 | 0.925 [0.924, 0.925] | 384 | 56623104 | 30.4 | 0.3666% | — | — |
| ROM total | 128, 192, 256, 320, 384 | 0.150 [0.144, 0.151] | 384 | 56623104 | 71.53 | 0.3666% | — | — |

Of 18 cells, 18 pass. The largest accepted replay discrepancy is 1.504e-15. The smallest wrong-case and shifted-time score changes are 0.6263 and 0.356.

**Reduced stages** in milliseconds per query, with the march also divided by its step count.

| $L$ | Encode | March | Decode | I/O | Total | March/step | Split gap |
|---|---|---|---|---|---|---|---|
| 64 | 0.2765 | 40.76 | 0.213 | 0.4903 | 40.95 | 1.63 | 0.7479% |
| 128 | 0.2812 | 41.29 | 1.151 | 1.432 | 42.49 | 1.651 | 0.5304% |
| 192 | 0.2795 | 41.25 | 3.701 | 3.979 | 45.03 | 1.65 | 0.441% |
| 256 | 0.2806 | 41.21 | 8.594 | 8.874 | 49.89 | 1.648 | 0.3704% |
| 320 | 0.2822 | 41.36 | 16.74 | 17.02 | 58.09 | 1.655 | 0.5001% |
| 384 | 0.2801 | 41.35 | 30.12 | 30.4 | 71.53 | 1.654 | 0.3196% |

<details>
<summary>All costs, counts and sampled errors by configuration</summary>

Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.

| $L$ | Method | Steps | ms/run | ms/step | Iterations per step | Median error | Worst error | Outliers |
|---|---|---|---|---|---|---|---|---|
| 64 | CC | 27 | 52.28 | 1.936 | newton 2.056, bicgstab 9.944 | 0.3122% | 0.442% | 0 |
| 64 | ROM | 25 | 40.95 | 1.638 | model 2.06 | 0.3666% | 1.934% | 1 |
| 64 | UB | 25 | 56.77 | 2.271 | newton 2.06, bicgstab 11.8 | 4.792% | 8.058% | 0 |
| 128 | CC | 27 | 221.9 | 8.219 | newton 2.074, bicgstab 10.19 | 0.2715% | 0.392% | 0 |
| 128 | ROM | 25 | 42.49 | 1.7 | model 2.06 | 0.3666% | 1.934% | 1 |
| 128 | UB | 25 | 251.5 | 10.06 | newton 2.16, bicgstab 12.42 | 3.016% | 5.125% | 0 |
| 192 | CC | 27 | 898 | 33.26 | newton 2.074, bicgstab 10.22 | 0.27% | 0.3832% | 0 |
| 192 | ROM | 25 | 45.03 | 1.801 | model 2.06 | 0.3666% | 1.934% | 1 |
| 192 | UB | 25 | 1046 | 41.85 | newton 2.18, bicgstab 12.74 | 2.438% | 4.048% | 0 |
| 256 | CC | 27 | 1571 | 58.19 | newton 2.074, bicgstab 10.24 | 0.2696% | 0.3802% | 0 |
| 256 | ROM | 25 | 49.89 | 1.996 | model 2.06 | 0.3666% | 1.934% | 1 |
| 256 | UB | 25 | 1844 | 73.75 | newton 2.18, bicgstab 12.9 | 2.229% | 3.494% | 0 |
| 320 | CC | 27 | 4072 | 150.8 | newton 2.074, bicgstab 10.24 | 0.2695% | 0.3788% | 0 |
| 320 | ROM | 25 | 58.09 | 2.324 | model 2.06 | 0.3666% | 1.934% | 1 |
| 320 | UB | 25 | 4827 | 193.1 | newton 2.18, bicgstab 13 | 2.144% | 3.159% | 0 |
| 384 | CC | 27 | 7327 | 271.4 | newton 2.074, bicgstab 10.24 | 0.2694% | 0.3781% | 0 |
| 384 | ROM | 25 | 71.53 | 2.861 | model 2.06 | 0.3666% | 1.934% | 1 |
| 384 | UB | 25 | 8742 | 349.7 | newton 2.18, bicgstab 13.1 | 2.09% | 2.936% | 0 |

</details>

## NS 2D · vortex pair / NS 2D · double shear

![Time and iterations against mesh size](figures/ns2d.png)

[Figure data](figures/ns2d.json)

### NS 2D · vortex pair

Seed 2026121803, width 64, rule `96`. March 40 steps to $T=0.2$ with 5 positive output times. Reference side 128 with 1600 steps. Score side 128.

**Largest grid, $L=5120$.** Provisional median errors are 0.01167% for the ROM and 7.234e-05% for Spectral. ROM error divided by classical error is **161.3×**. The time curves compare output grids at different accuracy levels.

Median iteration count stays within 10% across the accepted ladder — yes. The largest split discrepancy is 0.5594%. 0 of 8 sizes exceed 20%.

At $L=5120$, Spectral takes 1.828e+04 ms. Encoding and decoding together take 57.97 ms. March flat — unresolved. I/O slope similar with smaller endpoint cost — unresolved.

The Spectral throughput window is incomplete or too short. The descriptive slope cannot settle the flatness test.

Times and provisional median errors use the largest side common to that curve and the ROM. All stages share the error of the returned ROM field.

| Curve | Fit sides | $\alpha$ [CI] | Common $L$ | Common $n$ | Curve ms | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| Spectral | 3072, 4096, 5120 | 1.045 [1.032, 1.047] descriptive | 5120 | 26214400 | 1.828e+04 | 0.01167% | 7.234e-05% | 161.3× |
| FD-FFT | 3072, 4096, 5120 | 0.992 [0.983, 1.000] descriptive | 5120 | 26214400 | 2.609e+04 | 0.01167% | 6.678e-05% | 174.8× |
| Encode | 3072, 4096, 5120 | 0.924 [0.915, 0.935] descriptive | 5120 | 26214400 | 5.767 | 0.01167% | — | — |
| March | 3072, 4096, 5120 | 0.001 [-0.003, 0.028] descriptive | 5120 | 26214400 | 55.83 | 0.01167% | — | — |
| Decode | 3072, 4096, 5120 | 0.722 [0.718, 0.725] descriptive | 5120 | 26214400 | 52.21 | 0.01167% | — | — |
| Encode + decode | 3072, 4096, 5120 | 0.740 [0.737, 0.743] descriptive | 5120 | 26214400 | 57.97 | 0.01167% | — | — |
| ROM total | 3072, 4096, 5120 | 0.301 [0.296, 0.344] descriptive | 5120 | 26214400 | 113.3 | 0.01167% | — | — |
| FD MG-PCG | 512, 1024, 2048 | 0.816 [0.808, 0.857] | 2048 | 4194304 | 1.072e+04 | 0.01167% | 0.0003366% | 34.67× |
| FD CG | 256, 512, 1024 | 0.874 [0.873, 0.875] descriptive | 1024 | 1048576 | 6.072e+04 | 0.01167% | 0.0014% | 8.336× |

Of 31 cells, 31 pass. The largest accepted replay discrepancy is 4.751e-16. The smallest wrong-case and shifted-time score changes are 1.3 and 0.2061.

**Reduced stages** in milliseconds per query, with the march also divided by its step count.

| $L$ | Encode | March | Decode | I/O | Total | March/step | Split gap |
|---|---|---|---|---|---|---|---|
| 256 | 0.3791 | 53.4 | 10.83 | 11.34 | 64.76 | 1.335 | 0.0174% |
| 512 | 0.7933 | 53.28 | 11.17 | 12.01 | 65.15 | 1.332 | 0.2828% |
| 1024 | 0.9172 | 57.31 | 12.08 | 12.96 | 70.21 | 1.433 | 0.226% |
| 1536 | 1.023 | 56.23 | 14.23 | 15.28 | 71.49 | 1.406 | 0.4623% |
| 2048 | 0.9471 | 57.12 | 15.86 | 16.79 | 73.97 | 1.428 | 0.1175% |
| 3072 | 2.228 | 55.55 | 24.83 | 27.06 | 82.84 | 1.389 | 0.3532% |
| 4096 | 3.515 | 53.45 | 35.2 | 38.73 | 91.72 | 1.336 | 0.5594% |
| 5120 | 5.767 | 55.83 | 52.21 | 57.97 | 113.3 | 1.396 | 0.4075% |

<details>
<summary>All costs, counts and sampled errors by configuration</summary>

Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.

| $L$ | Method | Steps | ms/run | ms/step | Iterations per step | Median error | Worst error | Outliers |
|---|---|---|---|---|---|---|---|---|
| 256 | FD CG | 640 | 5382 | 8.41 | pressure 210.1, viscous 2 | 0.02272% | 0.03116% | 0 |
| 256 | Spectral | 640 | 50.09 | 0.07827 | direct | 7.234e-05% | 0.0001111% | 0 |
| 256 | FD-FFT | 640 | 87.74 | 0.1371 | direct | 0.02272% | 0.03116% | 0 |
| 256 | FD MG-PCG | 640 | 770.4 | 1.204 | pressure 5.005, viscous 2 | 0.02272% | 0.03116% | 0 |
| 256 | ROM | 40 | 64.76 | 1.619 | model 4.238 | 0.01167% | 0.0166% | 0 |
| 512 | FD CG | 640 | 1.308e+04 | 20.44 | pressure 423.7, viscous 2.897 | 0.005662% | 0.007744% | 0 |
| 512 | Spectral | 640 | 110.5 | 0.1726 | direct | 7.234e-05% | 0.0001111% | 0 |
| 512 | FD-FFT | 640 | 159.8 | 0.2496 | direct | 0.005661% | 0.007744% | 0 |
| 512 | FD MG-PCG | 640 | 1118 | 1.746 | pressure 5.269, viscous 2 | 0.005662% | 0.007744% | 0 |
| 512 | ROM | 40 | 65.15 | 1.629 | model 4.238 | 0.01167% | 0.0166% | 0 |
| 1024 | FD CG | 640 | 6.072e+04 | 94.88 | pressure 856.3, viscous 5.28 | 0.0014% | 0.001898% | 0 |
| 1024 | Spectral | 640 | 489 | 0.764 | direct | 7.234e-05% | 0.0001111% | 0 |
| 1024 | FD-FFT | 640 | 683.2 | 1.068 | direct | 0.001399% | 0.001897% | 0 |
| 1024 | FD MG-PCG | 640 | 2744 | 4.288 | pressure 5.855, viscous 2 | 0.0014% | 0.001898% | 0 |
| 1024 | ROM | 40 | 70.21 | 1.755 | model 4.238 | 0.01167% | 0.0166% | 0 |
| 1536 | Spectral | 640 | 1466 | 2.29 | direct | 7.234e-05% | 0.0001111% | 0 |
| 1536 | FD-FFT | 640 | 2078 | 3.247 | direct | 0.0006112% | 0.0008163% | 0 |
| 1536 | ROM | 40 | 71.49 | 1.787 | model 4.238 | 0.01167% | 0.0166% | 0 |
| 2048 | Spectral | 640 | 2330 | 3.641 | direct | 7.234e-05% | 0.0001111% | 0 |
| 2048 | FD-FFT | 640 | 3312 | 5.175 | direct | 0.0003363% | 0.0004399% | 0 |
| 2048 | FD MG-PCG | 640 | 1.072e+04 | 16.76 | pressure 6.003, viscous 2 | 0.0003366% | 0.0004403% | 0 |
| 2048 | ROM | 40 | 73.97 | 1.849 | model 4.238 | 0.01167% | 0.0166% | 0 |
| 3072 | Spectral | 640 | 6289 | 9.826 | direct | 7.234e-05% | 0.0001111% | 0 |
| 3072 | FD-FFT | 640 | 9381 | 14.66 | direct | 0.000144% | 0.0001779% | 0 |
| 3072 | ROM | 40 | 82.84 | 2.071 | model 4.238 | 0.01167% | 0.0166% | 0 |
| 4096 | Spectral | 640 | 1.146e+04 | 17.91 | direct | 7.234e-05% | 0.0001111% | 0 |
| 4096 | FD-FFT | 640 | 1.495e+04 | 23.35 | direct | 8.156e-05% | 0.0001066% | 0 |
| 4096 | ROM | 40 | 91.72 | 2.293 | model 4.238 | 0.01167% | 0.0166% | 0 |
| 5120 | Spectral | 640 | 1.828e+04 | 28.57 | direct | 7.234e-05% | 0.0001111% | 0 |
| 5120 | FD-FFT | 640 | 2.609e+04 | 40.76 | direct | 6.678e-05% | 0.0001046% | 0 |
| 5120 | ROM | 40 | 113.3 | 2.834 | model 4.238 | 0.01167% | 0.0166% | 0 |

</details>

### NS 2D · double shear

Seed 2026121903, width 64, rule `1024`. March 80 steps to $T=0.04$ with 5 positive output times. Reference side 2048 with 1600 steps. Score side 256.

**Largest grid, $L=5120$.** Provisional median errors are 0.1765% for the ROM and 0.000109% for Spectral strip. ROM error divided by classical error is **1619×**. The time curves compare output grids at different accuracy levels.

The strip solver exploits the shorter streamwise period and returns the full square. The bank has 8012 frequencies with largest absolute indices 96 and 320. The following coarse grids can alias the input. The inherited projection gathers all frequencies, including indices outside the signed FFT array range on the smallest grid. The decoder masks frequencies at or above Nyquist. These rows time the inherited implementation. Their accuracy is provisional and cannot represent a fully resolved projection.

| Sub-Nyquist $L$ | Masked modes | Out-of-range input indices | Worst provisional ROM error |
|---|---|---|---|
| 256 | 4825 | 1613 | 20.5% |
| 512 | 1625 | 0 | 0.2261% |

**Post-data double-shear sensitivity A5.** Keeping only sizes in the original fit that resolve every bank frequency ($L=1024, 1536, 2048, 3072, 4096, 5120$), the march slope is 0.001 [0.001, 0.002], the I/O slope is 0.900 [0.898, 0.903] and the spectral strip slope is 0.971 [0.971, 0.972]. The absolute I/O slope gap is 0.07143, within the 0.15 limit. The model iteration range is 2–2 per step. The registered fit remains unchanged.

Median iteration count stays within 10% across the accepted ladder — no. The largest split discrepancy is 1.02%. 0 of 8 sizes exceed 20%.

At $L=5120$, Spectral strip takes 1833 ms. Encoding and decoding together take 9.18 ms. March flat — yes. I/O slope similar with smaller endpoint cost — yes.

The absolute I/O slope gap is 0.04973 compared with the limit 0.15.

Times and provisional median errors use the largest side common to that curve and the ROM. All stages share the error of the returned ROM field.

| Curve | Fit sides | $\alpha$ [CI] | Common $L$ | Common $n$ | Curve ms | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| Spectral | 512, 1024, 1536, 2048, 3072, 4096, 5120 | 1.008 [1.008, 1.009] | 5120 | 26214400 | 1.466e+04 | 0.1765% | 0.000109% | 1619× |
| FD-FFT | 512, 1024, 1536, 2048, 3072, 4096, 5120 | 0.998 [0.998, 0.998] | 5120 | 26214400 | 1.934e+04 | 0.1765% | 0.03179% | 5.554× |
| Spectral strip | 512, 1024, 1536, 2048, 3072, 4096, 5120 | 0.793 [0.793, 0.794] | 5120 | 26214400 | 1833 | 0.1765% | 0.000109% | 1619× |
| Encode | 512, 1024, 1536, 2048, 3072, 4096, 5120 | 0.359 [0.349, 0.369] | 5120 | 26214400 | 0.691 | 0.1765% | — | — |
| March | 512, 1024, 1536, 2048, 3072, 4096, 5120 | 0.001 [0.001, 0.002] | 5120 | 26214400 | 45.35 | 0.1765% | — | — |
| Decode | 512, 1024, 1536, 2048, 3072, 4096, 5120 | 0.837 [0.836, 0.838] | 5120 | 26214400 | 8.489 | 0.1765% | — | — |
| Encode + decode | 512, 1024, 1536, 2048, 3072, 4096, 5120 | 0.744 [0.740, 0.747] | 5120 | 26214400 | 9.18 | 0.1765% | — | — |
| ROM total | 512, 1024, 1536, 2048, 3072, 4096, 5120 | 0.033 [0.032, 0.033] | 5120 | 26214400 | 53.97 | 0.1765% | — | — |
| FD MG-PCG | 512, 1024, 2048 | 0.648 [0.643, 0.654] | 2048 | 4194304 | 9104 | 0.1765% | 0.1943% | 0.9088× |
| FD CG | 256, 512, 1024 | 0.760 [0.733, 0.817] descriptive | 1024 | 1048576 | 2.384e+04 | 0.1765% | 0.7313% | 0.2414× |

Of 39 cells, 39 pass. The largest accepted replay discrepancy is 6.07e-16. The smallest wrong-case and shifted-time score changes are 1.468 and 0.07352.

**Reduced stages** in milliseconds per query, with the march also divided by its step count.

| $L$ | Encode | March | Decode | I/O | Total | March/step | Split gap |
|---|---|---|---|---|---|---|---|
| 256 (sub-Nyquist) | 0.1317 | 64.73 | 0.1415 | 0.2724 | 64.87 | 0.8092 | 0.2127% |
| 512 (sub-Nyquist) | 0.1305 | 45.07 | 0.1846 | 0.3147 | 45.37 | 0.5634 | 0.04204% |
| 1024 | 0.1157 | 45.09 | 0.3618 | 0.4775 | 45.56 | 0.5636 | 0.0232% |
| 1536 | 0.1391 | 45.36 | 0.7655 | 0.9029 | 46.13 | 0.567 | 0.2994% |
| 2048 | 0.1577 | 45.31 | 1.221 | 1.379 | 46.58 | 0.5664 | 0.3067% |
| 3072 | 0.2858 | 45.12 | 2.535 | 2.824 | 47.61 | 0.564 | 0.7454% |
| 4096 | 0.3817 | 45.41 | 4.651 | 5.031 | 50.06 | 0.5677 | 0.8069% |
| 5120 | 0.691 | 45.35 | 8.489 | 9.18 | 53.97 | 0.5669 | 1.02% |

<details>
<summary>All costs, counts and sampled errors by configuration</summary>

Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.

| $L$ | Method | Steps | ms/run | ms/step | Iterations per step | Median error | Worst error | Outliers |
|---|---|---|---|---|---|---|---|---|
| 256 | FD CG | 800 | 2901 | 3.626 | pressure 92.55, viscous 2 | 5.366% | 5.445% | 0 |
| 256 | Spectral | 800 | 61.68 | 0.0771 | direct | 2.028% | 2.123% | 0 |
| 256 | FD-FFT | 800 | 108.7 | 0.1359 | direct | 5.366% | 5.445% | 0 |
| 256 | FD MG-PCG | 800 | 1003 | 1.254 | pressure 4.784, viscous 2.611 | 5.366% | 5.445% | 0 |
| 256 | ROM (sub-Nyquist) | 80 | 64.87 | 0.8109 | model 3.006 | 10.68% | 20.5% | 0 |
| 256 | Spectral strip | 800 | 44.62 | 0.05578 | direct | 2.028% | 2.123% | 0 |
| 512 | FD CG | 800 | 6727 | 8.408 | pressure 179.1, viscous 2 | 2.271% | 2.403% | 0 |
| 512 | Spectral | 800 | 134.8 | 0.1685 | direct | 0.292% | 0.351% | 0 |
| 512 | FD-FFT | 800 | 197.1 | 0.2463 | direct | 2.271% | 2.403% | 0 |
| 512 | FD MG-PCG | 800 | 1510 | 1.887 | pressure 4.979, viscous 2.968 | 2.271% | 2.403% | 0 |
| 512 | ROM (sub-Nyquist) | 80 | 45.37 | 0.5671 | model 2 | 0.1919% | 0.2261% | 0 |
| 512 | Spectral strip | 800 | 52.44 | 0.06555 | direct | 0.292% | 0.351% | 0 |
| 1024 | FD CG | 800 | 2.384e+04 | 29.8 | pressure 315.7, viscous 2 | 0.7313% | 0.7514% | 0 |
| 1024 | Spectral | 800 | 546.5 | 0.6831 | direct | 0.005396% | 0.01043% | 0 |
| 1024 | FD-FFT | 800 | 678.3 | 0.8479 | direct | 0.7313% | 0.7514% | 0 |
| 1024 | FD MG-PCG | 800 | 2733 | 3.416 | pressure 5.003, viscous 2 | 0.7313% | 0.7515% | 0 |
| 1024 | ROM | 80 | 45.56 | 0.5695 | model 2 | 0.1765% | 0.2166% | 0 |
| 1024 | Spectral strip | 800 | 83.6 | 0.1045 | direct | 0.005396% | 0.01043% | 0 |
| 1536 | Spectral | 800 | 1333 | 1.666 | direct | 0.0001727% | 0.0004196% | 0 |
| 1536 | FD-FFT | 800 | 1808 | 2.259 | direct | 0.3382% | 0.357% | 0 |
| 1536 | ROM | 80 | 46.13 | 0.5766 | model 2 | 0.1765% | 0.2166% | 0 |
| 1536 | Spectral strip | 800 | 144.8 | 0.1809 | direct | 0.0001727% | 0.0004196% | 0 |
| 2048 | Spectral | 800 | 2065 | 2.582 | direct | 0.0001086% | 0.0001193% | 0 |
| 2048 | FD-FFT | 800 | 2831 | 3.539 | direct | 0.1942% | 0.2035% | 0 |
| 2048 | FD MG-PCG | 800 | 9104 | 11.38 | pressure 5.003, viscous 2 | 0.1943% | 0.2035% | 0 |
| 2048 | ROM | 80 | 46.58 | 0.5823 | model 2 | 0.1765% | 0.2166% | 0 |
| 2048 | Spectral strip | 800 | 220 | 0.275 | direct | 0.0001086% | 0.0001193% | 0 |
| 3072 | Spectral | 800 | 5227 | 6.533 | direct | 0.000109% | 0.0001194% | 0 |
| 3072 | FD-FFT | 800 | 7039 | 8.799 | direct | 0.08765% | 0.09098% | 0 |
| 3072 | ROM | 80 | 47.61 | 0.5951 | model 2 | 0.1765% | 0.2166% | 0 |
| 3072 | Spectral strip | 800 | 593.7 | 0.7421 | direct | 0.000109% | 0.0001194% | 0 |
| 4096 | Spectral | 800 | 8445 | 10.56 | direct | 0.000109% | 0.0001194% | 0 |
| 4096 | FD-FFT | 800 | 1.129e+04 | 14.12 | direct | 0.04955% | 0.05125% | 0 |
| 4096 | ROM | 80 | 50.06 | 0.6257 | model 2 | 0.1765% | 0.2166% | 0 |
| 4096 | Spectral strip | 800 | 1008 | 1.26 | direct | 0.000109% | 0.0001194% | 0 |
| 5120 | Spectral | 800 | 1.466e+04 | 18.33 | direct | 0.000109% | 0.0001194% | 0 |
| 5120 | FD-FFT | 800 | 1.934e+04 | 24.17 | direct | 0.03179% | 0.03281% | 0 |
| 5120 | ROM | 80 | 53.97 | 0.6746 | model 2 | 0.1765% | 0.2166% | 0 |
| 5120 | Spectral strip | 800 | 1833 | 2.291 | direct | 0.000109% | 0.0001194% | 0 |

</details>

## NS 3D · family B / NS 3D · family B (post-data sensitivity)

![Time and iterations against mesh size](figures/ns3d.png)

[Figure data](figures/ns3d.json)

### NS 3D · family B

Seed 2026121703, width 96, rule `584`. March 20 steps to $T=0.2$ with 5 positive output times. Reference side 256 with 800 steps. Score side 32.

**Largest grid, $L=320$.** Provisional median errors are 0.1812% for the ROM and 0.2556% for FD-FFT. ROM error divided by classical error is **0.7091×**. The time curves compare output grids at different accuracy levels.

The seed-zero head uses 3 prescribed sweeps. Its iteration count cannot demonstrate adaptive convergence.

Median iteration count stays within 10% across the accepted ladder — yes. The largest split discrepancy is 2.752%. 0 of 7 sizes exceed 20%.

At $L=320$, FD-FFT takes 2734 ms. Encoding and decoding together take 46.18 ms. March flat — unresolved. I/O slope similar with smaller endpoint cost — unresolved.

The Spectral throughput window is incomplete or too short. The descriptive slope cannot settle the flatness test.

Times and provisional median errors use the largest side common to that curve and the ROM. All stages share the error of the returned ROM field.

| Curve | Fit sides | $\alpha$ [CI] | Common $L$ | Common $n$ | Curve ms | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| Spectral | 96, 128, 192 | 0.911 [0.911, 0.912] descriptive | 192 | 7077888 | 818.7 | 0.1812% | 0.03752% | 4.829× |
| FD-FFT | 192, 256, 320 | 1.018 [1.018, 1.019] descriptive | 320 | 32768000 | 2734 | 0.1812% | 0.2556% | 0.7091× |
| Encode | 192, 256, 320 | 0.395 [0.394, 0.397] descriptive | 320 | 32768000 | 6.518 | 0.1812% | — | — |
| March | 192, 256, 320 | 0.001 [-0.001, 0.018] descriptive | 320 | 32768000 | 7.216 | 0.1812% | — | — |
| Decode | 192, 256, 320 | 0.530 [0.530, 0.530] descriptive | 320 | 32768000 | 39.66 | 0.1812% | — | — |
| Encode + decode | 192, 256, 320 | 0.509 [0.509, 0.510] descriptive | 320 | 32768000 | 46.18 | 0.1812% | — | — |
| ROM total | 192, 256, 320 | 0.416 [0.415, 0.416] descriptive | 320 | 32768000 | 53.01 | 0.1812% | — | — |
| FD MG-PCG | 64, 128, 256 | 0.782 [0.780, 0.782] descriptive | 256 | 16777216 | 5055 | 0.1812% | 0.406% | 0.4463× |
| FD CG | 32, 64, 128 | 0.570 [0.569, 0.573] descriptive | 128 | 2097152 | 2312 | 0.1812% | 1.677% | 0.108× |

Of 28 cells, 26 pass. The largest accepted replay discrepancy is 7.352e-15. The smallest wrong-case and shifted-time score changes are 1.231 and 0.505.

Excluded cells follow. A failed solve, invalid score or failed audit removes that whole cell from comparisons.

| Method | Side | Rejected calls | Nonfinite case IDs | Worst finite error (provisional) | Finite replay gap | Minimum control change |
|---|---|---|---|---|---|---|
| CNAB2 | 256 | 6 | 0, 1 | 0.03113% | 5.421e-20 | 0.5963 |
| CNAB2 | 320 | 6 | 0, 1 | 0.1319% | 2.168e-19 | 0.5963 |

**Reduced stages** in milliseconds per query, with the march also divided by its step count.

| $L$ | Encode | March | Decode | I/O | Total | March/step | Split gap |
|---|---|---|---|---|---|---|---|
| 32 | 3.054 | 7.202 | 11.63 | 14.69 | 21.3 | 0.3601 | 2.752% |
| 64 | 3.103 | 7.173 | 11.81 | 14.92 | 21.77 | 0.3586 | 1.457% |
| 96 | 3.303 | 7.224 | 12.43 | 15.73 | 22.61 | 0.3612 | 1.537% |
| 128 | 3.298 | 7.234 | 10.21 | 13.5 | 20.37 | 0.3617 | 1.824% |
| 192 | 3.531 | 7.206 | 17.47 | 21 | 27.82 | 0.3603 | 1.375% |
| 256 | 4.564 | 7.194 | 25.26 | 29.82 | 36.64 | 0.3597 | 1.026% |
| 320 | 6.518 | 7.216 | 39.66 | 46.18 | 53.01 | 0.3608 | 0.722% |

<details>
<summary>All costs, counts and sampled errors by configuration</summary>

Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.

| $L$ | Method | Steps | ms/run | ms/step | Iterations per step | Median error | Worst error | Outliers |
|---|---|---|---|---|---|---|---|---|
| 32 | FD CG | 160 | 216 | 1.35 | pressure 40.91, viscous 2.947 | 23.91% | 30.57% | 0 |
| 32 | Spectral | 160 | 14.23 | 0.08892 | direct | 10.1% | 15.5% | 0 |
| 32 | FD-FFT | 160 | 15.27 | 0.09545 | direct | 23.91% | 30.57% | 0 |
| 32 | FD MG-PCG | 160 | 116.1 | 0.7254 | pressure 7.013, viscous 3 | 23.91% | 30.57% | 0 |
| 32 | ROM | 20 | 21.3 | 1.065 | model 3 | 2.54% | 4.618% | 0 |
| 64 | FD CG | 160 | 420.2 | 2.626 | pressure 81.17, viscous 3 | 6.862% | 9.342% | 0 |
| 64 | Spectral | 160 | 38.47 | 0.2404 | direct | 1.133% | 2.414% | 0 |
| 64 | FD-FFT | 160 | 33 | 0.2062 | direct | 6.862% | 9.342% | 0 |
| 64 | FD MG-PCG | 160 | 195.9 | 1.224 | pressure 7.013, viscous 3 | 6.862% | 9.342% | 0 |
| 64 | ROM | 20 | 21.77 | 1.088 | model 3 | 0.2602% | 0.4923% | 0 |
| 96 | Spectral | 160 | 123.8 | 0.7738 | direct | 0.2152% | 0.5688% | 0 |
| 96 | FD-FFT | 160 | 88.35 | 0.5522 | direct | 3.035% | 4.147% | 0 |
| 96 | ROM | 20 | 22.61 | 1.131 | model 3 | 0.1812% | 0.2487% | 0 |
| 128 | FD CG | 160 | 2312 | 14.45 | pressure 163.1, viscous 3.069 | 1.677% | 2.376% | 0 |
| 128 | Spectral | 160 | 256.7 | 1.604 | direct | 0.05797% | 0.1355% | 0 |
| 128 | FD-FFT | 160 | 187.1 | 1.169 | direct | 1.677% | 2.376% | 0 |
| 128 | FD MG-PCG | 160 | 756.9 | 4.731 | pressure 7.794, viscous 3 | 1.677% | 2.376% | 0 |
| 128 | ROM | 20 | 20.37 | 1.019 | model 3 | 0.1812% | 0.2484% | 0 |
| 192 | Spectral | 160 | 818.7 | 5.117 | direct | 0.03752% | 0.05535% | 0 |
| 192 | FD-FFT | 160 | 572.9 | 3.581 | direct | 0.7328% | 1.045% | 0 |
| 192 | ROM | 20 | 27.82 | 1.391 | model 3 | 0.1812% | 0.2484% | 0 |
| 256 | FD-FFT | 160 | 1335 | 8.345 | direct | 0.406% | 0.5718% | 0 |
| 256 | FD MG-PCG | 160 | 5055 | 31.6 | pressure 8, viscous 3 | 0.406% | 0.5718% | 0 |
| 256 | ROM | 20 | 36.64 | 1.832 | model 3 | 0.1812% | 0.2484% | 0 |
| 320 | FD-FFT | 160 | 2734 | 17.08 | direct | 0.2556% | 0.356% | 0 |
| 320 | ROM | 20 | 53.01 | 2.651 | model 3 | 0.1812% | 0.2484% | 0 |

</details>

### NS 3D · family B (post-data sensitivity)

Seed 2026121703, width 96, rule `584`. March 20 steps to $T=0.2$ with 5 positive output times. Reference side 256 with 800 steps. Score side 32.

**Largest grid, $L=320$.** Provisional median errors are 0.1812% for the ROM and 0.2556% for FD-FFT. ROM error divided by classical error is **0.7091×**. The time curves compare output grids at different accuracy levels.

The seed-zero head uses 3 prescribed sweeps. Its iteration count cannot demonstrate adaptive convergence.

Post-data sensitivity A2 uses 640 spectral steps. The 160-step FD-FFT and model were timed again in this allocation. All judgments in this panel are descriptive.

Median iteration count stays within 10% across the accepted ladder — yes. The largest split discrepancy is 2%. 0 of 7 sizes exceed 20%.

At $L=320$, FD-FFT takes 2741 ms. Encoding and decoding together take 46.16 ms. March flat — yes. I/O slope similar with smaller endpoint cost — no.

The absolute I/O slope gap is 0.6895 compared with the limit 0.15.

Times and provisional median errors use the largest side common to that curve and the ROM. All stages share the error of the returned ROM field.

| Curve | Fit sides | $\alpha$ [CI] | Common $L$ | Common $n$ | Curve ms | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| Spectral | 64, 96, 128, 192, 256, 320 | 0.953 [0.953, 0.953] post-data | 320 | 32768000 | 1.546e+04 | 0.1812% | 0.0009096% | 199.2× |
| FD-FFT | 64, 96, 128, 192, 256, 320 | 0.915 [0.915, 0.916] post-data | 320 | 32768000 | 2741 | 0.1812% | 0.2556% | 0.7091× |
| Encode | 64, 96, 128, 192, 256, 320 | 0.123 [0.119, 0.129] post-data | 320 | 32768000 | 6.501 | 0.1812% | — | — |
| March | 64, 96, 128, 192, 256, 320 | -0.001 [-0.001, -0.00025] post-data | 320 | 32768000 | 7.113 | 0.1812% | — | — |
| Decode | 64, 96, 128, 192, 256, 320 | 0.248 [0.248, 0.248] post-data | 320 | 32768000 | 39.66 | 0.1812% | — | — |
| Encode + decode | 64, 96, 128, 192, 256, 320 | 0.226 [0.224, 0.227] post-data | 320 | 32768000 | 46.16 | 0.1812% | — | — |
| ROM total | 64, 96, 128, 192, 256, 320 | 0.175 [0.175, 0.176] post-data | 320 | 32768000 | 52.9 | 0.1812% | — | — |

Of 21 cells, 21 pass. The largest accepted replay discrepancy is 9.913e-15. The smallest wrong-case and shifted-time score changes are 1.231 and 0.505.

**Reduced stages** in milliseconds per query, with the march also divided by its step count.

| $L$ | Encode | March | Decode | I/O | Total | March/step | Split gap |
|---|---|---|---|---|---|---|---|
| 32 | 2.77 | 7.116 | 11.62 | 14.39 | 21.12 | 0.3558 | 2% |
| 64 | 3.253 | 7.118 | 11.79 | 15.04 | 21.8 | 0.3559 | 1.661% |
| 96 | 3.35 | 7.153 | 12.42 | 15.77 | 22.55 | 0.3577 | 1.64% |
| 128 | 3.321 | 7.192 | 10.2 | 13.51 | 20.3 | 0.3596 | 1.988% |
| 192 | 3.519 | 7.127 | 17.46 | 20.98 | 27.72 | 0.3563 | 1.409% |
| 256 | 4.552 | 7.133 | 25.25 | 29.8 | 36.55 | 0.3567 | 1.053% |
| 320 | 6.501 | 7.113 | 39.66 | 46.16 | 52.9 | 0.3556 | 0.7353% |

<details>
<summary>All costs, counts and sampled errors by configuration</summary>

Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.

| $L$ | Method | Steps | ms/run | ms/step | Iterations per step | Median error | Worst error | Outliers |
|---|---|---|---|---|---|---|---|---|
| 32 | Spectral | 640 | 52.87 | 0.08261 | direct | 10.1% | 15.49% | 0 |
| 32 | FD-FFT | 160 | 14.61 | 0.09129 | direct | 23.91% | 30.57% | 0 |
| 32 | ROM | 20 | 21.12 | 1.056 | model 3 | 2.54% | 4.618% | 0 |
| 64 | Spectral | 640 | 149.4 | 0.2334 | direct | 1.13% | 2.411% | 0 |
| 64 | FD-FFT | 160 | 32.93 | 0.2058 | direct | 6.862% | 9.342% | 0 |
| 64 | ROM | 20 | 21.8 | 1.09 | model 3 | 0.2602% | 0.4923% | 0 |
| 96 | Spectral | 640 | 487.4 | 0.7615 | direct | 0.2094% | 0.5675% | 0 |
| 96 | FD-FFT | 160 | 88.13 | 0.5508 | direct | 3.035% | 4.147% | 0 |
| 96 | ROM | 20 | 22.55 | 1.127 | model 3 | 0.1812% | 0.2487% | 0 |
| 128 | Spectral | 640 | 1012 | 1.581 | direct | 0.03586% | 0.1282% | 1 |
| 128 | FD-FFT | 160 | 186.5 | 1.166 | direct | 1.677% | 2.376% | 0 |
| 128 | ROM | 20 | 20.3 | 1.015 | model 3 | 0.1812% | 0.2484% | 0 |
| 192 | Spectral | 640 | 3238 | 5.059 | direct | 0.001741% | 0.008177% | 1 |
| 192 | FD-FFT | 160 | 572.3 | 3.577 | direct | 0.7328% | 1.045% | 0 |
| 192 | ROM | 20 | 27.72 | 1.386 | model 3 | 0.1812% | 0.2484% | 0 |
| 256 | Spectral | 640 | 7633 | 11.93 | direct | 0.0008766% | 0.001287% | 0 |
| 256 | FD-FFT | 160 | 1335 | 8.346 | direct | 0.406% | 0.5718% | 0 |
| 256 | ROM | 20 | 36.55 | 1.828 | model 3 | 0.1812% | 0.2484% | 0 |
| 320 | Spectral | 640 | 1.546e+04 | 24.15 | direct | 0.0009096% | 0.001288% | 0 |
| 320 | FD-FFT | 160 | 2741 | 17.13 | direct | 0.2556% | 0.356% | 0 |
| 320 | ROM | 20 | 52.9 | 2.645 | model 3 | 0.1812% | 0.2484% | 0 |

</details>

## Vlasov–Poisson · Landau / Vlasov–Poisson · two-stream

![Time and iterations against mesh size](figures/vlasov4d.png)

[Figure data](figures/vlasov4d.json)

### Vlasov–Poisson · Landau

Seed 2026121802, width 40, rule `96`. March 64 steps to $T=16$ with 2 positive output times. Reference side 64 with 1024 steps. Score side 16.

**Largest grid, $L=144$.** Provisional median errors are 4.892% for the ROM and 0.5401% for Centered Strang. ROM error divided by classical error is **9.058×**. The time curves compare output grids at different accuracy levels.

The input is a pair of scalar parameters. Its analytic projection does not read a dense distribution. The implicit march uses fixed-point iterations. Neither classical transport routine uses Krylov iteration.

Median iteration count stays within 10% across the accepted ladder — yes. The largest split discrepancy is 3.195%. 0 of 8 sizes exceed 20%.

At $L=144$, Centered Strang takes 8705 ms. Encoding and decoding together take 17.85 ms. March flat — yes. I/O slope similar with smaller endpoint cost — no.

The absolute I/O slope gap is 0.2304 compared with the limit 0.15.

Times and provisional median errors use the largest side common to that curve and the ROM. All stages share the error of the returned ROM field.

| Curve | Fit sides | $\alpha$ [CI] | Common $L$ | Common $n$ | Curve ms | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| Spectral Strang | 32, 48, 64, 80, 96, 112, 128, 144 | 0.981 [0.980, 0.981] | 144 | 429981696 | 8706 | 4.892% | 0.6416% | 7.625× |
| Centered Strang | 32, 48, 64, 80, 96, 112, 128, 144 | 0.980 [0.980, 0.981] | 144 | 429981696 | 8705 | 4.892% | 0.5401% | 9.058× |
| Encode | 32, 48, 64, 80, 96, 112, 128, 144 | 0.008 [0.004, 0.016] | 144 | 429981696 | 0.06471 | 4.892% | — | — |
| March | 32, 48, 64, 80, 96, 112, 128, 144 | 0.006 [0.002, 0.011] | 144 | 429981696 | 7.877 | 4.892% | — | — |
| Decode | 32, 48, 64, 80, 96, 112, 128, 144 | 0.799 [0.795, 0.801] | 144 | 429981696 | 17.74 | 4.892% | — | — |
| Encode + decode | 32, 48, 64, 80, 96, 112, 128, 144 | 0.750 [0.747, 0.752] | 144 | 429981696 | 17.85 | 4.892% | — | — |
| ROM total | 32, 48, 64, 80, 96, 112, 128, 144 | 0.188 [0.184, 0.190] | 144 | 429981696 | 25.74 | 4.892% | — | — |

Of 24 cells, 24 pass. The largest accepted replay discrepancy is 1.102e-14. The smallest wrong-case and shifted-time score changes are 0.01819 and 1.442.

**Reduced stages** in milliseconds per query, with the march also divided by its step count.

| $L$ | Encode | March | Decode | I/O | Total | March/step | Split gap |
|---|---|---|---|---|---|---|---|
| 32 | 0.06034 | 7.652 | 0.1698 | 0.2312 | 7.726 | 0.1196 | 2.09% |
| 48 | 0.06452 | 7.914 | 0.3486 | 0.4144 | 8.206 | 0.1237 | 3.195% |
| 64 | 0.06355 | 8.039 | 0.8073 | 0.8757 | 8.823 | 0.1256 | 1.057% |
| 80 | 0.0631 | 7.925 | 1.762 | 1.831 | 9.835 | 0.1238 | 0.5336% |
| 96 | 0.06519 | 8.031 | 3.647 | 3.71 | 11.72 | 0.1255 | 0.2031% |
| 112 | 0.0647 | 8.062 | 6.472 | 6.543 | 14.56 | 0.126 | 0.04863% |
| 128 | 0.06329 | 8.069 | 11.18 | 11.24 | 19.26 | 0.1261 | 0.09901% |
| 144 | 0.06471 | 7.877 | 17.74 | 17.85 | 25.74 | 0.1231 | 0.2036% |

<details>
<summary>All costs, counts and sampled errors by configuration</summary>

Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.

| $L$ | Method | Steps | ms/run | ms/step | Iterations per step | Median error | Worst error | Outliers |
|---|---|---|---|---|---|---|---|---|
| 32 | Centered Strang | 64 | 23.52 | 0.3675 | direct | 9.528% | 9.748% | 0 |
| 32 | ROM | 64 | 7.726 | 0.1207 | model 3 | 4.892% | 5.472% | 0 |
| 32 | Spectral Strang | 64 | 23.21 | 0.3627 | direct | 0.6416% | 0.702% | 0 |
| 48 | Centered Strang | 64 | 120.6 | 1.885 | direct | 4.24% | 4.371% | 0 |
| 48 | ROM | 64 | 8.206 | 0.1282 | model 3 | 4.892% | 5.472% | 0 |
| 48 | Spectral Strang | 64 | 120.7 | 1.886 | direct | 0.6416% | 0.7019% | 0 |
| 64 | Centered Strang | 64 | 354.3 | 5.535 | direct | 2.375% | 2.471% | 0 |
| 64 | ROM | 64 | 8.823 | 0.1379 | model 3 | 4.892% | 5.472% | 0 |
| 64 | Spectral Strang | 64 | 354.2 | 5.534 | direct | 0.6416% | 0.7019% | 0 |
| 80 | Centered Strang | 64 | 841 | 13.14 | direct | 1.516% | 1.595% | 0 |
| 80 | ROM | 64 | 9.835 | 0.1537 | model 3 | 4.892% | 5.472% | 0 |
| 80 | Spectral Strang | 64 | 840.9 | 13.14 | direct | 0.6416% | 0.7019% | 0 |
| 96 | Centered Strang | 64 | 1759 | 27.48 | direct | 1.058% | 1.126% | 0 |
| 96 | ROM | 64 | 11.72 | 0.1831 | model 3 | 4.892% | 5.472% | 0 |
| 96 | Spectral Strang | 64 | 1744 | 27.26 | direct | 0.6416% | 0.7019% | 0 |
| 112 | Centered Strang | 64 | 3246 | 50.72 | direct | 0.79% | 0.8515% | 0 |
| 112 | ROM | 64 | 14.56 | 0.2275 | model 3 | 4.892% | 5.472% | 0 |
| 112 | Spectral Strang | 64 | 3217 | 50.27 | direct | 0.6416% | 0.7019% | 0 |
| 128 | Centered Strang | 64 | 5442 | 85.03 | direct | 0.6251% | 0.681% | 0 |
| 128 | ROM | 64 | 19.26 | 0.301 | model 3 | 4.892% | 5.472% | 0 |
| 128 | Spectral Strang | 64 | 5450 | 85.16 | direct | 0.6416% | 0.7019% | 0 |
| 144 | Centered Strang | 64 | 8705 | 136 | direct | 0.5401% | 0.5985% | 0 |
| 144 | ROM | 64 | 25.74 | 0.4022 | model 3 | 4.892% | 5.472% | 0 |
| 144 | Spectral Strang | 64 | 8706 | 136 | direct | 0.6416% | 0.7019% | 0 |

</details>

### Vlasov–Poisson · two-stream

Seed 2026121812, width 40, rule `96`. March 64 steps to $T=16$ with 2 positive output times. Reference side 64 with 1024 steps. Score side 16.

**Largest grid, $L=144$.** Provisional median errors are 3.328% for the ROM and 1.345% for Spectral Strang. ROM error divided by classical error is **2.474×**. The time curves compare output grids at different accuracy levels.

The input is a pair of scalar parameters. Its analytic projection does not read a dense distribution. The implicit march uses fixed-point iterations. Neither classical transport routine uses Krylov iteration.

Median iteration count stays within 10% across the accepted ladder — yes. The largest split discrepancy is 3.768%. 0 of 8 sizes exceed 20%.

At $L=144$, Spectral Strang takes 8398 ms. Encoding and decoding together take 17 ms. March flat — yes. I/O slope similar with smaller endpoint cost — no.

The absolute I/O slope gap is 0.2505 compared with the limit 0.15.

Times and provisional median errors use the largest side common to that curve and the ROM. All stages share the error of the returned ROM field.

| Curve | Fit sides | $\alpha$ [CI] | Common $L$ | Common $n$ | Curve ms | ROM error | Classical error | Error ratio ROM/classical |
|---|---|---|---|---|---|---|---|---|
| Spectral Strang | 32, 48, 64, 80, 96, 112, 128, 144 | 0.979 [0.979, 0.979] | 144 | 429981696 | 8398 | 3.328% | 1.345% | 2.474× |
| Centered Strang | 32, 48, 64, 80, 96, 112, 128, 144 | 0.977 [0.976, 0.977] | 144 | 429981696 | 8398 | 3.328% | 0.4775% | 6.969× |
| Encode | 32, 48, 64, 80, 96, 112, 128, 144 | -0.017 [-0.025, 0.100] | 144 | 429981696 | 0.06855 | 3.328% | — | — |
| March | 32, 48, 64, 80, 96, 112, 128, 144 | 0.006 [0.001, 0.009] | 144 | 429981696 | 8.309 | 3.328% | — | — |
| Decode | 32, 48, 64, 80, 96, 112, 128, 144 | 0.788 [0.784, 0.789] | 144 | 429981696 | 16.92 | 3.328% | — | — |
| Encode + decode | 32, 48, 64, 80, 96, 112, 128, 144 | 0.729 [0.724, 0.735] | 144 | 429981696 | 17 | 3.328% | — | — |
| ROM total | 32, 48, 64, 80, 96, 112, 128, 144 | 0.176 [0.173, 0.181] | 144 | 429981696 | 25.26 | 3.328% | — | — |

Of 24 cells, 24 pass. The largest accepted replay discrepancy is 8.734e-15. The smallest wrong-case and shifted-time score changes are 0.06553 and 7.602.

**Reduced stages** in milliseconds per query, with the march also divided by its step count.

| $L$ | Encode | March | Decode | I/O | Total | March/step | Split gap |
|---|---|---|---|---|---|---|---|
| 32 | 0.07922 | 8.037 | 0.1715 | 0.2518 | 8.243 | 0.1256 | 0.7333% |
| 48 | 0.06831 | 8.257 | 0.3556 | 0.4271 | 8.531 | 0.129 | 3.768% |
| 64 | 0.06954 | 8.297 | 0.791 | 0.8601 | 9.138 | 0.1296 | 0.2421% |
| 80 | 0.09447 | 8.314 | 1.796 | 1.906 | 10.27 | 0.1299 | 0.3998% |
| 96 | 0.06443 | 8.447 | 3.53 | 3.598 | 12 | 0.132 | 0.08084% |
| 112 | 0.07124 | 8.245 | 6.173 | 6.287 | 14.63 | 0.1288 | 0.3065% |
| 128 | 0.06842 | 8.477 | 10.71 | 10.78 | 19.26 | 0.1325 | 0.1207% |
| 144 | 0.06855 | 8.309 | 16.92 | 17 | 25.26 | 0.1298 | 0.6508% |

<details>
<summary>All costs, counts and sampled errors by configuration</summary>

Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.

| $L$ | Method | Steps | ms/run | ms/step | Iterations per step | Median error | Worst error | Outliers |
|---|---|---|---|---|---|---|---|---|
| 32 | Centered Strang | 64 | 23.38 | 0.3654 | direct | 23.71% | 23.87% | 0 |
| 32 | ROM | 64 | 8.243 | 0.1288 | model 3.297 | 3.328% | 3.593% | 0 |
| 32 | Spectral Strang | 64 | 22.91 | 0.3579 | direct | 1.346% | 1.402% | 0 |
| 48 | Centered Strang | 64 | 116.1 | 1.815 | direct | 10.7% | 10.75% | 0 |
| 48 | ROM | 64 | 8.531 | 0.1333 | model 3.297 | 3.328% | 3.593% | 0 |
| 48 | Spectral Strang | 64 | 116 | 1.813 | direct | 1.345% | 1.401% | 0 |
| 64 | Centered Strang | 64 | 341.3 | 5.333 | direct | 5.646% | 5.652% | 0 |
| 64 | ROM | 64 | 9.138 | 0.1428 | model 3.297 | 3.328% | 3.593% | 0 |
| 64 | Spectral Strang | 64 | 341.3 | 5.333 | direct | 1.345% | 1.401% | 0 |
| 80 | Centered Strang | 64 | 811.8 | 12.68 | direct | 3.214% | 3.229% | 0 |
| 80 | ROM | 64 | 10.27 | 0.1604 | model 3.297 | 3.328% | 3.593% | 0 |
| 80 | Spectral Strang | 64 | 811.5 | 12.68 | direct | 1.345% | 1.401% | 0 |
| 96 | Centered Strang | 64 | 1734 | 27.09 | direct | 1.876% | 1.908% | 0 |
| 96 | ROM | 64 | 12 | 0.1875 | model 3.297 | 3.328% | 3.593% | 0 |
| 96 | Spectral Strang | 64 | 1722 | 26.9 | direct | 1.345% | 1.401% | 0 |
| 112 | Centered Strang | 64 | 3121 | 48.77 | direct | 1.082% | 1.141% | 0 |
| 112 | ROM | 64 | 14.63 | 0.2286 | model 3.297 | 3.328% | 3.593% | 0 |
| 112 | Spectral Strang | 64 | 3096 | 48.37 | direct | 1.345% | 1.401% | 0 |
| 128 | Centered Strang | 64 | 5240 | 81.88 | direct | 0.706% | 0.7557% | 0 |
| 128 | ROM | 64 | 19.26 | 0.301 | model 3.297 | 3.328% | 3.593% | 0 |
| 128 | Spectral Strang | 64 | 5247 | 81.98 | direct | 1.345% | 1.401% | 0 |
| 144 | Centered Strang | 64 | 8398 | 131.2 | direct | 0.4775% | 0.508% | 0 |
| 144 | ROM | 64 | 25.26 | 0.3947 | model 3.297 | 3.328% | 3.593% | 0 |
| 144 | Spectral Strang | 64 | 8398 | 131.2 | direct | 1.345% | 1.401% | 0 |

</details>

## Attempts and provenance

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

The accepted logs show `jax_backend=gpu`, float64 and highest matrix precision. Each job has an isolated directory. The archive includes input hashes, timed repetitions, execution logs, outputs, scheduler accounting and verified cleanup evidence. See [the plan](DESIGN.md), [original results](checks/summary.json), [post-data comparisons](checks/comparisons.json) and [all allocation times](checks/accounting.json). [Offline repetitions and audits](checks/basis.json) are archived separately.

## Glossary

- **Family and seed** identify a distribution of starting fields and the random draw. A case is one starting field and its parameters. A panel holds a family fixed across a ladder of grid sizes.
- **$L$, $d$, $n$ and common size** mean grid side, dimension, number of grid cells and the largest accepted size shared by a method and the reduced model. Side counts intervals when there are walls.
- **ROM, bank, width and rule** mean reduced-order model, its learned basis functions, the number kept and the off-grid sample rule used to assemble the equations. A head maps a smaller set of variables into basis coefficients. A test is a smooth function used to measure residuals.
- **Interior rows, $R$, GB and build time** are the stored grid points away from walls, the number of basis columns, decimal gigabytes and the time to construct that reusable array. Min and max give the fastest and slowest timed builds.
- **CFL** is the Courant–Friedrichs–Lewy condition. For explicit transport it can limit how far a wave travels in a time step compared with a grid cell.
- **Over-resolution** means obtaining lower error than the specified target. The error ratio uses ROM error divided by classical error. Only the post-data ladder search gives a time multiple. That multiple compares a coarse classical output with the large-grid ROM output and excludes interpolation.
- **NS** means Navier–Stokes. **CC** uses centered differences and Crank–Nicolson after a damped start. **UB** uses upwind differences and backward Euler. **CN/AB2** combines implicit Crank–Nicolson diffusion with explicit Adams–Bashforth advection. A strip is one repeating part of the domain. Strang splitting alternates transport in position and velocity.
- **FD, FFT, DST** mean finite differences, fast Fourier transform and discrete sine transform. Spectral solvers evolve Fourier modes. The FFT or DST also inverts a constant-coefficient linear system directly.
- **Nyquist limit** is half the sampling rate. A sub-Nyquist grid here cannot separate all the bank's frequencies. Aliasing makes distinct waves look alike at sampled locations. Masked modes are removed from the output. Out-of-range indices have no corresponding input array entry.
- **Newton, LM and fixed point** are iterations to solve nonlinear equations. LM is damped Gauss–Newton for least squares. Fixed sweeps always perform the same number of updates. A fixed-point method repeats an update until its residual is small.
- **CG, BiCGStab, MG-PCG** denote conjugate gradients, a Krylov method for nonsymmetric systems and conjugate gradients preconditioned by multigrid. A V-cycle corrects errors using progressively coarser and finer grids. A contraction factor is the residual norm after a cycle divided by its previous value. The geometric factor summarizes all cycles. Solution and trajectory gaps are relative norm differences from the manufactured field and the comparison run.
- **Encode, march, decode, I/O, total** mean fitting the initial state, advancing coefficients, reconstructing physical fields, combined encode and decode, and independently timed complete latency. A split gap compares median summed stage time with complete latency. Times are milliseconds per query or divided by the number of steps. Counts average over steps within case and then take the case median.
- **$\alpha$, fit sides and CI** mean the log–log slope of cost versus size, the grid sides used and the case-bootstrap confidence interval. The bootstrap redraws cases with replacement. A descriptive estimate does not meet the registered fitting conditions.
- **Error, worst and outliers** use the largest positive-time sampled discrepancy per case, divided by the initial reference norm or the perturbation norm at that time for Vlasov. Worst takes the largest case. Outliers count cases above three times the median.
- **Job, attempt, state and commit** identify the scheduler allocation, isolated submission, terminal outcome and source revision. Seconds are allocated wall time on one GPU. A rejected call is a failed solve or invalid score. Replay gap measures disagreement on reloading a saved prediction. A negative control deliberately changes the case or time assignment.
