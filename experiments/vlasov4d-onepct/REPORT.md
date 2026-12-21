# Accuracy and cost of the trained Vlasov–Poisson bank

## Empirical quadrature with accuracy-driven grid refinement

We tested 24 fresh trajectories per dimension (2D → 4D → 6D) with 16 output points per axis. Each method chooses an internal discretization to meet a common perturbation-error ceiling.

**Velocity compression and fewer steps explain most of the gain.** At the 1% target in 6D, the model advances 224 velocity modes in 4 Runge–Kutta steps per output interval. The grid solver uses 13,824 velocity cells and 13 steps. At batch 8, the factor model already beats the grid by 22.3× while visiting every training position. Sampling positions by pivoted interpolation (Q-DEIM) adds a factor of 2.4×.

Velocity and streaming terms independent of position sampling account for 57.3 million of 113.0 million principal multiply-accumulates per stage. Even eliminating all remaining position work could reduce this count by at most another 1.97× at these ranks. That ceiling applies to arithmetic, with no guarantee of the same speedup in elapsed time.

**6D final state at 1%.** Each ratio divides the fastest eligible grid time by model time at the same batch. The clock stops at the native state. Each setting had to pass the development trajectory test.

| Position rule | Batch 1 | Batch 8 | Batch 64 |
|---|---|---|---|
| Full sum | 13.0× | 22.3× | 30.5× |
| Empirical quadrature (EQ) | 17.5× | 37.3× | 55.6× |
| Pivoted interpolation (Q-DEIM) | 20.6× | 53.6× | 86.9× |

**Evidence for a growing advantage rests on one jump, from 4D to 6D.** GPU launch overhead dominates the lower-dimensional measurements through batch 8. In 2D the full sum, tensor, EQ and Q-DEIM calls took 0.123–0.124 ms per query despite different site counts. In 4D the full sum took 1.11× the Q-DEIM time for 1.77× the principal work. Only in 6D does grid computation clearly dominate the launch cost.

The ratio of grid cell updates to model multiply-accumulates dips before rising (0.029 → 0.016 → 0.099). We multiply grid cells by grid steps and divide by Q-DEIM work per stage times 4 stages per Runge–Kutta step times model steps. The two operations cost different amounts, so this ratio cannot predict elapsed time.

At batch 8, grid / EQ was 1.637× → 2.359× → 37.317× and grid / Q-DEIM was 1.630× → 2.753× → 53.630×. The full sums gave 1.645× → 2.477× → 22.347× and the tensor rules 1.630× → 2.010× → 24.322×.

**Which positions were sampled at 1%?** The grid columns refer to the fastest final-state solver at batch 8. The training side counts positions per axis. The rules count positions across all axes. The last column counts the grid’s position and velocity cells together.

| Phase dimension | Training side | Position rank $r$ | Tensor | EQ | Q-DEIM | Grid positions | Grid phase cells |
|---|---|---|---|---|---|---|---|
| 2D | 24 | 16 | 16 | 24 | 15 | 20 | 720 |
| 4D | 16 | 64 | 144 | 181 | 96 | 144 | 82,944 |
| 6D | 12 | 144 | 1,000 | 679 | 288 | 1,000 | 13,824,000 |

With $p$ position axes the selected ranks follow $r=16p^2$ on this ladder. Q-DEIM used about 1–2 times the position rank (0.94 → 1.5 → 2.0). EQ used 1.5–4.7 times the rank.

The equivalent fraction of each training side used by Q-DEIM, $a^{1/p}/x$ for $a$ positions and training side $x$, stayed roughly flat at 0.63 → 0.61 → 0.55. These 3 observations cannot distinguish rank dependence from geometric growth. They rule out a law linear in dimension on this ladder, since direct proportionality would give only a 3× increase.

**The menu limits precision.** In 6D, 192 Q-DEIM positions reached 0.8048%, just 0.005 percentage points above the 0.8% development gate. The next entry, 288, passed. Relative to 15 positions in 2D, this brackets the tested transition at about 13–19×. Intermediate counts were untested. In 4D, 72 sites reached 0.804% and 96 passed.

**The training mesh capped EQ in 2D.** The 23-point rule failed at 3.3%. The passing rule kept every position with weights all equal to 1.0 to rounding. That endpoint cannot anchor a growth estimate for sparse EQ. EQ used more positions than the grid in both 2D (24 versus 20) and 4D (181 versus 144).

**Sampling velocity as well.** Joint EQ needed 648 → 34,213 → 636,900 phase pairs (982.87×) and joint Q-DEIM 210 → 9,216 → 110,592 (526.63×). The corresponding final-state ratios were 0.897× → 1.324× → 10.325× and 0.895× → 2.141× → 46.534×. In the highest dimension the principal stage work went from 188,697,600 to 650,076,672 for EQ. Sharing the position contraction across velocities still leaves a costly velocity projection. The initial condition also sees the entire training velocity mesh.

**What changes when the grid refines?** 1% → 0.5% → 0.25% are the successive ceilings. The following comparisons use final states at the same batch. A dash means there was no qualified match.

- In 2D the winning grids used 720 → 1,232 → 1,536 cells and took 0.202 → 0.2868 → 0.3846 ms. EQ used 24 → 24 → 24 positions. Its times were 0.1235 → 0.171 → 0.2033 ms. Grid / EQ was 1.637× → 1.677× → 1.892×, grid / Q-DEIM 1.630× → 1.414× → 1.642×.
- In 4D the winning grids used 82,944 → 153,664 → 262,144 cells and took 0.8031 → 1.417 → 2.261 ms. EQ used 181 → 193 → 245 positions. Its times were 0.3404 → 0.4834 → 0.8471 ms. Grid / EQ was 2.359× → 2.931× → 2.669×, grid / Q-DEIM 2.753× → 4.371× → 3.735×.
- In 6D the winning grids used 13,824,000 → 23,887,872 → 37,933,056 cells and took 50.97 → 120.7 → 246 ms. EQ used 679 → 927 → — positions. Its times were 1.366 → 3.204 → — ms. Grid / EQ was 37.317× → 37.685× → —, grid / Q-DEIM 53.630× → 72.497× → —.

**Refinement gave a mixed result.** In the middle dimension the advantage first rose and then fell. In 6D at 0.5%, the final-state Q-DEIM ratio was 31.0× at batch 1 and 72.5× at batch 8. There was no grid measurement at batch 64 for this target. The EQ ratio changed little at batch 8. For dense output at the same batch, tightening the ceiling from 1% to 0.5% changed grid / EQ from 25.870× to 29.622× and grid / Q-DEIM from 31.512× to 46.016×.

**Position sampling alone.** Dividing full-factor time by sampled time at 1% and batch 8 gives 0.995× → 0.952× → 1.670× for EQ and 0.991× → 1.111× → 2.400× for Q-DEIM. The principal per-stage work grew 7,678× for position EQ and 5,660× for Q-DEIM. Joint sampling raised these growth factors to 15,772× and 6,785×.

**Call time and output.** Holding each batch-8 grid winner fixed across batches 1 → 2 → 8 → 64, a whole call took 1.612 → 1.615 → 1.616 → 2.051 ms in the lowest dimension and 59.36 → 109.7 → 407.7 → 3,189 ms in 6D. At 1% and batch 8, dense grid / EQ ratios were 1.748× → 2.312× → 25.870× and grid / Q-DEIM ratios were 1.728× → 2.670× → 31.512×. Memory limits excluded the largest dense grid batch in 6D.

**Fit-only payback.** At 1% in 6D the Q-DEIM fit cost 54.93 seconds, equivalent to 1,099 queries at the batch-8 final-state saving. One 6D factor-model development search took 778 seconds. Recovering that cost at the same saving takes about 15,600 queries. The two payback estimates overlap because the search includes fitting.

**Tensor misses on fresh cases.** The 1,000-site 6D tensor setting reached 0.99137% on the final frame but at least 1.1151% over the trajectory. Its final-only ratio is sensitive to the ceiling. The denser 1,331-site setting met 1% over time but missed 0.5% at 0.51091%. The chart shows the development counts. All development-selected empirical and Q-DEIM supports passed at their own ceilings on the fresh trajectories.

**Global POD.** The ordered surrogate used ranks 256 → 3,072 and 96 → 768 training runs in the lower dimensions. EQ retained 24 → 206 positions there. At 1% the grid / POD-with-EQ ratios were 0.973× → 0.432× for the final state and 1.061× → 0.434× for dense output. In 4D, mapping 3,072 global modes into the factor basis and back costs about 110 million of 140 million multiply-accumulates per stage. Quadrature leaves both dense maps untouched. This explains why the global method stays slower there. It was near a tie with the lowest-dimensional grid. The factor solver was faster in both.

![Position samples, conditional pairs and winning grid cells](figures/empirical.png)

**How fast at the same error ceiling?** Each service uses batch 8, with per-query milliseconds, median / worst sealed error and grid time divided by row time. Brackets give paired timing intervals. A value above unity favors the row. Grid mesh lists position × velocity side for state / dense. Grid counts refer to the final-state winner. For a model the table gives the screened factor ranks, first passing point count and estimated matrix multiply-accumulates per stage. POD shows its surrounding support. Joint points count position–velocity pairs. A star marks a timing winner with a different support or budget from the screening row. Setup and fit-only payback in queries use the final-state winner.


| D | Ceiling | Method | Mesh or ranks | Cells or points | Stage work | State error | State ms | State ratio | Dense error | Dense ms | Dense ratio | Fit s | Fit-only payback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1% | Grid | 20×36 / 24×36 | 720 | — | 0.55304% / 0.61936% | Real 0.202 | — | 0.71818% / 0.76394% | Real 0.2314 | — | — | — |
| 2 | 1% | Full | 16×16 | 24 | 24,576 | 0.25014% / 0.47872% | 0.1228 | 1.645 [1.615, 1.662] | 0.27454% / 0.4787% | 0.1335 | 1.734 [1.698, 1.760] | 6.425 | 81,100 |
| 2 | 1% | Tensor | 16×16 | 16 | 20,480 | 0.25208% / 0.46642% | 0.1239 | 1.630 [1.613, 1.651] | 0.2749% / 0.46642% | 0.1336 | 1.731 [1.673, 1.756] | 6.713 | 85,944 |
| 2 | 1% | EQ | 16×16 | 24 | 24,576 | 0.25014% / 0.47872% | 0.1235 | 1.637 [1.621, 1.651] | 0.27461% / 0.47872% | 0.1323 | 1.748 [1.712, 1.766] | 16.52 | 210,161 |
| 2 | 1% | DEIM | 16×16 | 15 | 19,968 | 0.25176% / 0.50131% | 0.124 | 1.630 [1.614, 1.646] | 0.27803% / 0.50129% | 0.1339 | 1.728 [1.710, 1.762] | 12.47 | 159,776 |
| 2 | 1% | JointEQ | 16×16 | 648 | 41,216 | 0.24985% / 0.48688% | 0.2252 | 0.897 [0.888, 0.903] | 0.27512% / 0.48688% | 0.2341 | 0.988 [0.977, 0.994] | 19.1 | — |
| 2 | 1% | JointDEIM | 16×16 | 210 | 22,592 | 0.26207% / 0.56254% | 0.2257 | 0.895 [0.888, 0.901] | 0.28425% / 0.57078% | 0.2346 | 0.986 [0.982, 0.990] | 14.86 | — |
| 2 | 1% | POD | 24×40 | 24 | 637,440 | 0.24088% / 0.4113% | 0.2088 | 0.967 [0.957, 0.973] | 0.26937% / 0.4113% | 0.2168 | 1.067 [1.049, 1.074] | 10.52 | — |
| 2 | 1% | PodEQ | 24×40 | 24 | 637,440 | 0.24088% / 0.4113% | 0.2077 | 0.973 [0.963, 0.975] | 0.26937% / 0.4113% | 0.2181 | 1.061 [1.051, 1.072] | 20.61 | — |
| 2 | 0.5% | Grid | 28×44 / 24×40 | 1,232 | — | 0.25374% / 0.27358% | Real 0.2868 | — | 0.34092% / 0.3615% | Real 0.326 | — | — | — |
| 2 | 0.5% | Full | 20×20 | 24 | 43,200 | 0.090521% / 0.15558% | 0.1723 | 1.665 [1.659, 1.682] | 0.10417% / 0.15557% | 0.1809 | 1.803 [1.794, 1.820] | 6.425 | 56,116 |
| 2 | 0.5% | Tensor | 20×20 | 18 | 38,400 | 0.092084% / 0.19423% | 0.1725 | 1.663 [1.651, 1.681] | 0.10542% / 0.21892% | 0.1819 | 1.792 [1.779, 1.808] | 6.93 | 60,632 |
| 2 | 0.5% | EQ | 20×20 | 24 | 43,200 | 0.090521% / 0.15558% | 0.171 | 1.677 [1.660, 1.687] | 0.10417% / 0.15556% | 0.1805 | 1.807 [1.791, 1.819] | 16.32 | 140,950 |
| 2 | 0.5% | DEIM | 20×20 | 16 | 36,800 | 0.043001% / 0.21322% | 0.2028 | 1.414 [1.403, 1.424] | 0.048248% / 0.21322% | 0.2123 | 1.536 [1.527, 1.550] | 12.97 | 154,375 |
| 2 | 0.5% | JointEQ | 20×20 | 648 | 61,120 | 0.091247% / 0.16968% | 0.2981 | 0.962 [0.957, 0.968] | 0.10649% / 0.16968% | 0.3065 | 1.064 [1.054, 1.065] | 20.16 | — |
| 2 | 0.5% | JointDEIM | 20×20 | 288 | 40,320 | 0.043247% / 0.21453% | 0.3526 | 0.813 [0.809, 0.815] | 0.048614% / 0.21453% | 0.3617 | 0.901 [0.892, 0.903] | 15.01 | — |
| 2 | 0.5% | POD | 24×40 | 24 | 637,440 | 0.094566% / 0.20689% | 0.2576 | 1.113 [1.107, 1.123] | 0.10489% / 0.20689% | 0.2667 | 1.222 [1.217, 1.232] | 10.52 | 360,496 |
| 2 | 0.5% | PodEQ | 24×40 | 24 | 637,440 | 0.094566% / 0.20689% | 0.257 | 1.116 [1.113, 1.124] | 0.10489% / 0.20689% | 0.2657 | 1.227 [1.217, 1.233] | 20.61 | 692,739 |
| 2 | 0.25% | Grid | 32×48 / 32×48 | 1,536 | — | 0.13897% / 0.14887% | Real 0.3846 | — | 0.18292% / 0.19506% | Real 0.4252 | — | — | — |
| 2 | 0.25% | Full | 20×20 | 24 | 43,200 | 0.039729% / 0.090001% | 0.2029 | 1.896 [1.885, 1.932] | 0.045601% / 0.090001% | 0.2111 | 2.014 [1.978, 2.023] | 6.425 | 35,350 |
| 2 | 0.25% | Tensor | 20×20 | 19 | 39,200 | 0.041052% / 0.11313% | 0.2021 | 1.904 [1.891, 1.910] | 0.046167% / 0.11315% | 0.2118 | 2.007 [1.982, 2.022] | 6.974 | 38,197 |
| 2 | 0.25% | EQ | 20×20 | 24 | 43,200 | 0.039776% / 0.090015% | 0.2033 | 1.892 [1.885, 1.905] | 0.0456% / 0.089998% | 0.2118 | 2.007 [1.981, 2.017] | 16.32 | 90,011 |
| 2 | 0.25% | DEIM | 20×20 | 19 | 39,200 | 0.021165% / 0.098376% | 0.2343 | 1.642 [1.634, 1.658] | 0.021931% / 0.098376% | 0.2432 | 1.748 [1.713, 1.759] | 13.77 | 91,573 |
| 2 | 0.25% | JointEQ | 20×20 | 720 | 64,000 | 0.039031% / 0.088791% | 0.353 | 1.090 [1.084, 1.096] | 0.045067% / 0.088804% | 0.3623 | 1.174 [1.162, 1.178] | 18.48 | 583,833 |
| 2 | 0.25% | JointDEIM | 20×20 | 342 | 44,880 | 0.023046% / 0.10072% | 0.4098 | 0.939 [0.934, 0.948] | 0.023046% / 0.10072% | 0.4184 | 1.016 [1.003, 1.020] | 16.31 | — |
| 4 | 1% | Grid | 12×24 / 12×24 | 82,944 | — | 0.54082% / 0.63827% | FFT 0.8031 | — | 0.68673% / 0.74892% | FFT 0.8203 | — | — | — |
| 4 | 1% | Full | 64×80 | 256 | 7,536,640 | 0.26149% / 0.40227% | 0.3242 | 2.477 [2.442, 2.485] | 0.28405% / 0.40227% | 0.34 | 2.413 [2.392, 2.418] | 10.48 | 21,879 |
| 4 | 1% | Tensor | 64×80 | 144 | 5,242,880 | 0.20148% / 0.45609% | 0.3995 | 2.010 [1.990, 2.019] | 0.20148% / 0.45609% | 0.4016 | 2.042 [2.015, 2.068] | 11.18 | 27,693 |
| 4 | 1% | EQ | 64×80 | 181 | 6,000,640 | 0.27654% / 0.44273% | 0.3404 | 2.359 [2.326, 2.373] | 0.29593% / 0.44273% | 0.3547 | 2.312 [2.283, 2.320] | 19.71 | 42,601 |
| 4 | 1% | DEIM | 64×80 | 96 | 4,259,840 | 0.26199% / 0.40483% | 0.2918 | 2.753 [2.698, 2.769] | 0.28466% / 0.40483% | 0.3072 | 2.670 [2.636, 2.679] | 15.57 | 30,441 |
| 4 | 1% | JointEQ | 64×80 | 34,213 | 11,539,120 | 0.28014% / 0.55779% | 0.6066 | 1.324 [1.309, 1.329] | 0.28014% / 0.55957% | 0.6221 | 1.319 [1.307, 1.324] | 28.49 | 144,947 |
| 4 | 1% | JointDEIM | 64×80 | 9,216 | 4,669,440 | 0.26591% / 0.41346% | 0.3751 | 2.141 [2.117, 2.150] | 0.28608% / 0.41346% | 0.4053 | 2.024 [2.003, 2.030] | 18.14 | 42,369 |
| 4 | 1% | POD | 112×160 | 256 | 143,933,440 | 0.29015% / 0.38796% | 1.859 | 0.432 [0.430, 0.434] | 0.34092% / 0.43115% | 1.889 | 0.434 [0.431, 0.436] | 28.86 | — |
| 4 | 1% | PodEQ | 112×160 | 206 | 140,349,440 | 0.31703% / 0.44363% | 1.86 | 0.432 [0.430, 0.434] | 0.37016% / 0.51717% | 1.892 | 0.434 [0.431, 0.436] | 41.25 | — |
| 4 | 0.5% | Grid | 14×28 / 14×28 | 153,664 | — | 0.24842% / 0.28343% | FFT 1.417 | — | 0.32188% / 0.35489% | FFT 1.476 | — | — | — |
| 4 | 0.5% | Full | 80×96 | 256 | 12,042,240 | 0.23243% / 0.28864% | 0.4088 | 3.465 [3.414, 3.474] | 0.26144% / 0.29736% | 0.4381 | 3.369 [3.334, 3.378] | 10.48 | 10,398 |
| 4 | 0.5% | Tensor | 80×96 | 196 | 10,199,040 | 0.11067% / 0.24032% | 0.4825 | 2.936 [2.901, 2.939] | 0.11346% / 0.26674% | 0.5005 | 2.949 [2.924, 2.966] | 11.21 | 12,003 |
| 4 | 0.5% | EQ | 80×96 | 193 | 10,106,880 | 0.1391% / 0.29349% | 0.4834 | 2.931 [2.920, 2.939] | 0.1391% / 0.31654% | 0.5191 | 2.843 [2.822, 2.847] | 21.24 | 22,756 |
| 4 | 0.5% | DEIM | 80×96 | 96 | 7,127,040 | 0.23559% / 0.30482% | 0.3241 | 4.371 [4.323, 4.384] | 0.26221% / 0.30482% | 0.3402 | 4.339 [4.270, 4.363] | 15.66 | 14,331 |
| 4 | 0.5% | JointEQ | 80×96 | 51,244 | 20,426,112 | 0.14766% / 0.30216% | 0.6519 | 2.173 [2.161, 2.184] | 0.14855% / 0.32076% | 0.6834 | 2.160 [2.140, 2.164] | 32.07 | 41,938 |
| 4 | 0.5% | JointDEIM | 80×96 | 12,288 | 7,716,864 | 0.23606% / 0.30596% | 0.4616 | 3.069 [3.024, 3.080] | 0.26216% / 0.30595% | 0.4874 | 3.028 [2.994, 3.032] | 18.9 | 19,794 |
| 4 | 0.25% | Grid | 16×32 / 16×32 | 262,144 | — | 0.070693% / 0.084184% | FFT4 2.261 | — | 0.10338% / 0.11293% | FFT4 2.32 | — | — | — |
| 4 | 0.25% | Full | 112×144 | 256 | 29,417,472 | 0.084179% / 0.09991% | 0.6891 | 3.281 [3.262, 3.290] | 0.10041% / 0.11058% | 0.7067 | 3.283 [3.273, 3.293] | 10.48 | 6,666 |
| 4 | 0.25% | Tensor | 112×144 | 225 | 27,417,600 | 0.085393% / 0.1286% | 0.7068 | 3.199 [3.179, 3.208] | 0.10054% / 0.14871% | 0.7254 | 3.199 [3.183, 3.207] | 11.22 | 7,219 |
| 4 | 0.25% | EQ | 112×144 | 245 | 28,707,840 | 0.046279% / 0.099432% | 0.8471 | 2.669 [2.653, 2.674] | 0.051488% / 0.11339% | 0.8645 | 2.684 [2.676, 2.693] | 23.14 | 16,365 |
| 4 | 0.25% | DEIM | 112×144 | 144 | 22,192,128 | 0.084217% / 0.099993% | 0.6053 | 3.735 [3.707, 3.742] | 0.10042% / 0.11054% | 0.6246 | 3.715 [3.693, 3.730] | 16.67 | 10,068 |
| 4 | 0.25% | JointEQ | 112×144 | 91,010 | 55,476,576 | 0.047638% / 0.1009% | 1.128 | 2.004 [1.989, 2.018] | 0.05191% / 0.11419% | 1.137 | 2.041 [2.028, 2.045] | 35.85 | 31,643 |
| 4 | 0.25% | JointDEIM | 112×144 | 23,040 | 22,855,680 | 0.084768% / 0.10157% | 0.648 | 3.489 [3.469, 3.497] | 0.10034% / 0.11016% | 0.6667 | 3.480 [3.466, 3.494] | 19.9 | 12,336 |
| 6 | 1% | Grid | 10×24 / 10×24 | 13,824,000 | — | 0.60959% / 0.80299% | FFT 50.97 | — | 0.74674% / 0.80299% | FFT 56.97 | — | — | — |
| 6 | 1% | Full | 144×224 | 1,728 | 391,716,864 | 0.35671% / 0.60521% | 2.281 | 22.347 [22.296, 22.394] | 0.35671% / 0.60521% | 3.105 | 18.348 [18.310, 18.398] | 35.15 | 722 |
| 6 | 1% | Tensor | 144×224 | 1,000 | 250,822,656 | 0.47293% / 0.99137% | 2.096 | 24.322 [24.297, 24.395] | 0.29909% / 0.51094% | 4.203* | 13.556 [13.522, 13.571] | 36.14 | 740 |
| 6 | 1% | EQ | 144×224 | 679 | 188,697,600 | 0.41727% / 0.69105% | 1.366 | 37.317 [37.250, 37.367] | 0.42491% / 0.69105% | 2.202 | 25.870 [25.854, 25.936] | 60.96 | 1,230 |
| 6 | 1% | DEIM | 144×224 | 288 | 113,025,024 | 0.36014% / 0.61197% | 0.9504 | 53.630 [53.404, 53.671] | 0.36012% / 0.61198% | 1.808 | 31.512 [31.384, 31.581] | 54.93 | 1,099 |
| 6 | 1% | JointEQ | 144×224 | 636,900 | 650,076,672 | 0.37723% / 0.70155% | 4.936 | 10.325 [10.304, 10.346] | 0.3832% / 0.72007% | 5.914 | 9.633 [9.591, 9.649] | 94.37 | 2,051 |
| 6 | 1% | JointDEIM | 144×224 | 110,592 | 153,280,512 | 0.36779% / 0.63015% | 1.095 | 46.534 [46.272, 46.579] | 0.36779% / 0.63015% | 1.989 | 28.642 [28.511, 28.704] | 59.6 | 1,196 |
| 6 | 0.5% | Grid | 12×24 / 12×24 | 23,887,872 | — | 0.29608% / 0.38409% | FFT 120.7 | — | 0.36036% / 0.39693% | FFT4 128.4 | — | — | — |
| 6 | 0.5% | Full | 192×320 | 1,728 | 790,364,160 | 0.26631% / 0.40483% | 3.669 | 32.908 [32.892, 32.944] | 0.28145% / 0.40483% | 4.772 | 26.910 [26.829, 26.924] | 35.15 | 301 |
| 6 | 0.5% | Tensor | 192×320 | 1,331 | 644,014,080 | miss | — | — | miss | — | — | — | — |
| 6 | 0.5% | EQ | 192×320 | 927 | 495,083,520 | 0.19892% / 0.37698% | 3.204 | 37.685 [37.600, 37.770] | 0.19892% / 0.37698% | 4.335 | 29.622 [29.556, 29.637] | 63.01 | 537 |
| 6 | 0.5% | DEIM | 192×320 | 384 | 294,912,000 | 0.26768% / 0.40687% | 1.665 | 72.497 [72.364, 72.647] | 0.28218% / 0.40691% | 2.79 | 46.016 [45.996, 46.106] | 55.17 | 464 |
| 6 | 0.5% | JointEQ | 192×320 | 1,235,217 | 1,789,359,360 | 0.20051% / 0.38618% | 8.469 | 14.256 [14.174, 14.365] | 0.20051% / 0.38618% | 9.652 | 13.304 [13.219, 13.369] | 128.8 | 1,148 |
| 6 | 0.5% | JointDEIM | 192×320 | 196,608 | 393,216,000 | 0.18298% / 0.36823% | 2.365 | 51.062 [50.989, 51.160] | 0.18298% / 0.36823% | 3.384 | 37.948 [37.865, 37.991] | 60.94 | 515 |
| 6 | 0.25% | Grid | 12×28 / 12×28 | 37,933,056 | — | 0.090629% / 0.17205% | FFT4 246 | — | 0.11359% / 0.2124% | FFT4 257.3 | — | — | — |

### What the point counts can tell us

Fit counts in log space to proportional dimension, proportional rank and geometric growth, in that order. At 1% the multiplicative prediction errors when leaving one dimension out were 3.98× / 2.02× / 1.83× for EQ, 3.15× / 1.60× / 1.93× for Q-DEIM, 35.05× / 3.52× / 2.47× for joint EQ and 24.16× / 2.40× / 3.07× for joint Q-DEIM. Position rules use position rank. Joint rules use the product of ranks. Rank has the smallest observed Q-DEIM error. The coarse site menu and the full-mesh EQ endpoint limit what these fits can establish. Varying tolerance here cannot identify a power of per-axis resolution at fixed accuracy.

**Which result was about 30×?** The previous 6D final-state ratio at batch 8 was 30.3× for the tensor sub-grid at ranks 128 × 224. The comparable tensor result here is 24.3× at ranks 144 × 224. The earlier site counts were 16 → 196 → 1,331, including the separate post hoc repeat in the middle dimension. The ranks and cases changed between rounds.

**The basis and closure limit the tightest target.** At 0.25% in 6D, the largest stored ranks (192 × 320) gave a 0.365% full-position rollout error against a 0.20% development gate. Even the best projection into that span left 0.2082% error. The additional rollout error can include closure and time integration. Position sampling alone cannot clear this gate. The grid reached the target with 37.9 million cells and 246 ms per final state at batch 8 (worst error 0.17205%).

**Stability.** Of the screened factor configurations, 3 crossed unit relative error or became nonfinite. Tensor_20_20_4_64_16 (100.07%), JointEQ_112_144_2490160_64_16 (2.4845e+148%), JointEQ_112_144_2490192_64_16 (nonfinite). The conditional rule uses alternating groups of positions. The velocity supports coincided for JointDEIM_20_20_160018, JointDEIM_20_20_190018. Those cases do not demonstrate a non-Cartesian pair set.

### What was measured

The family is the wide nonlinear counterstream test below. Initial amplitudes, wavenumber, beam speed, temperature, relative mode weights and phases vary. Each trajectory runs to 7.2 in plasma units. The error at each of 4 outputs is $\|f-f_{ref}\|_2/\|f_{ref}-F\|_2$, normalized by the reference perturbation away from equilibrium $F$. Dense uses the largest error across times. State uses the last error, with the timed native state decoded afterwards. We held both services to the same trajectory-qualified menu in development. A solver optimized solely for the last frame could be faster.

Factor models used 24 training cases and 96 snapshots per dimension. The development cohorts had 24 → 72 → 24 cases. Each setting had to stay below 0.8% at the loosest ceiling and the same relative margin at tighter ceilings. After seeing development failures, E2 continued the menus through all positions in the lower dimensions and enlarged the velocity budgets. Every original selected setting survived. [The freeze](checks/empirical_freeze.json) at commit 3f0166c29c predates the fresh draws. Each new cohort has 24 distinct cases disjoint from earlier tests, training and development.

The screened counts are the smallest passing tested supports in the registered search order. Neither greedy NNLS nor pivoted interpolation guarantees a global minimum. EQ fits nonnegative weights on the projected nonlinear force of the training snapshots. Q-DEIM chooses rows by pivoted QR on a singular basis and interpolates the force. Joint rules sample physical velocity derivatives conditionally on position. The equilibrium forcing remains exact. The comparison uses the same factor supports for all sampling arms at a given target.

For $p$ position axes, factor ranks $r,m$, position count $a$ and phase-pair count $J$, the position term costs about $2parm+prm^2$ matrix multiply-accumulates per stage. The grouped joint term costs $2arm+(p+1)Jm$. Both include streaming work $prm(r+m)$ in the table. The global POD surrogate also maps into and out of its factor support at cost $2Rrm$ for global rank $R$. These estimates omit lower-order field and vector operations. A grid cell has a different cost.

The grid search includes spectral splitting and its perturbation formulation at both orders, plus the real-space stencil. The last is capped in 6D and qualified only at 1% on development. Meshes, step counts, precisions and point budgets form finite menus. A faster method outside these menus is possible. We bisected steps to an adjacent failure. The highest dimension uses single precision first for grids and double on high-count failure. Lower dimensions try both. Models try both. Test qualification requires every case to pass at the reported batch for the service. We minimize the measured cost over all qualifying frozen choices. Selection on these clocks can favor noisy winners.

We ran batches 1, 2, 8, 64. Batches larger than the cohort cycle through the same inputs. The interval resamples timed groups and repetitions together across methods (2,000 draws, seed 20261211). It recomputes the minima each draw. With a single group it describes clock variability only. It does not cover fresh training sets, tolerance uncertainty, model selection or hardware variation. The lower-dimensional small calls are launch-sensitive. H200 ratios use one allocation per dimension. Elapsed times across dimensions are descriptive. Setup uses development training, the extra force library when used and cumulative fitting of the selected rule. Payback divides setup by savings per query. It excludes reference production and search. Development jobs including repeats took 4,426 GPU-seconds.

**Checks and evidence.** [All settings, timings, error pairs, speed intervals, fit coefficients and failures](EMPIRICAL-MENU.md) cover 1,889 timed configurations and 23 memory exclusions. A second calculation verified 921 ratios and intervals. Full-grid replay sums job-computed norm blocks. It also re-decodes 432 coefficient traces on saved velocity samples, with maximum absolute gap 7.01e-08. Swapping cases and shifting time failed the probe check. The largest test reference change across space and time refinement on the first 2 cases of each dimension was 0.0070171%. This is a spot check, so near-threshold judgments remain sensitive to the reference.

## Uniform tensor sampling on fresh cases

**6D solve only.** At output sides 16 → 24, final native state took 3.89 → 3.95 ms per sampled query. The grid / sampled ratios were 15.134× → 14.896× for single calls and 43.454× → 42.738× at equal batch 64. Sampling the nonlinear term improved native-state throughput over the full-site factor model by 1.175× → 2.374× in 6D and 1.066× → 1.473× → 2.177× in the separate 4D repeat.

**Side means output size.** Each per-axis output side also selects a training mesh for the factor model. The grid chooses a source mesh from a side-independent list and interpolates. In 6D it kept 10 position points and 24 velocity points per axis. Changing output size did not force grid refinement. This sweep cannot test grid solve cost proportional to $N^d$.

**The old sampling rule is a uniform tensor trapezoid sub-grid.** It still uses the full training velocity grid for initialization. The main compression is in velocity, with 224 modes versus 13,824 grid values. Position counts are comparable to or larger than the grid in the higher dimensions. Site contractions consume 82.2% of the 6D principal work estimate. The table counts position points separately from velocities.


| Dimensions (repeat for 4D) | Side | Tensor positions | Grid positions | Velocity rank | Grid velocities |
|---|---|---|---|---|---|
| 2 | 16 | 16 | 20 | 16 | 36 |
| 2 | 24 | 16 | 24 | 16 | 36 |
| 2 | 32 | 16 | 24 | 16 | 36 |
| 4 | 16 | 196 | 144 | 80 | 576 |
| 4 | 24 | 225 | 144 | 80 | 576 |
| 4 | 32 | 225 | 144 | 80 | 576 |
| 6 | 16 | 1,331 | 1,000 | 224 | 13,824 |
| 6 | 24 | 1,331 | 1,000 | 224 | 13,824 |

**Dense output.** At equal batch 8, grid / sampled drops from 22.651× to 6.037×. The output is responsible for most of the drop. The larger output writes 4 distributions per query. At batch 8 the sampled dense and final-state clocks are 2.51 → 10.53 and 1.68 → 1.69 ms. Differences include reconstruction and output traffic.

**What changed from the earlier paired result?** At the smaller side, the old paired ratio was 8.188×. The same-batch successor is 15.243×. The grid clock changed from 32.33 to 60.41 ms (1.87×), while the reduced clock contributed 1.00×. Increasing the common batch from 2 to 8 adds 1.49×. This accounting compares ratios across two different cohorts and jobs. It is not a controlled speedup for the sampling method.

**Charge and energy.** Equal batch 64 gives 44.515× → 43.954× under a single configuration selected for all outputs. At batch 2 the smaller-side grid needed 56.24 ms, while the earlier separately tuned service used 17.07 ms on its own cohort. The joint search cannot establish the gain against a service-tuned grid.

GPU launches dominate 2D even at batch 64. The winning grid repetition range divided by its median spans 26%–56%. The 4D timings at batches 1 and 2 are launch-bound too. Only the model in the 4D repeat faced the tighter development margin. Neither the original selected 2D nor 6D rank pair met it. The original screens stopped at the first primary pass.

**6D dense output.** Compare equal batches before comparing the best throughput allowed by the memory gates. Each ratio divides grid time by sampled-model time.


| Side | Single | Common batch | Equal batch | Grid batch | Sample batch | Best throughput | Payback queries |
|---|---|---|---|---|---|---|---|
| 16 | 13.200× [13.147, 13.250] | 8 | 22.651× [22.590, 22.662] | 8 | 64 | 29.092× [29.005, 29.142] | 671 |
| 24 | 5.117× [5.100, 5.121] | 8 | 6.037× [5.987, 6.042] | 8 | 8 | 6.037× [5.987, 6.042] | 2,425 |

**Why this differs from the earlier paired comparison.** The old dense winner used 8 position and 24 velocity points per axis. Under the new joint development rule this mesh already reached 0.92544% → 0.95463% at the two output sizes by case 5. The screening runs stopped there. This excludes the smaller mesh at the development margin and leaves its fresh-cohort performance at the nominal target unknown. The current fastest dense source has 10 position and 24 velocity points per axis. These ratios apply to the frozen menu. The full-site versus sampled comparison holds rank and cohort fixed.

**Does work grow more slowly?** Between the lowest and highest dimensions, the sampled site count went from 16 to 1,331. Site contractions grew faster than the winning grid cell count. Including the rank-only matrix products changes that comparison because their share is greater in the lowest dimension. A count of grid cells cannot establish the actual operation count for a spectral time step. The measured speed ratios are stronger evidence for this hardware and menu than extrapolating these counts.


| Side | Lowest-D grid cells | Highest-D grid cells | Cell growth | Site work growth | Principal matrix work growth |
|---|---|---|---|---|---|
| 16 | 720 | 13,824,000 | 19,200× | 27,951× | 13,600× |
| 24 | 864 | 13,824,000 | 16,000× | 27,951× | 13,600× |

**The data do not establish linear sample growth.** Within 6D the selected ranks and sampled side stayed fixed. Using 11 points along every position direction still gives a tensor product. At fixed target both a sampled model and a grid solver can solve on coarser internal meshes and interpolate. A fixed site count on this short ladder does not identify an asymptotic exponent. The remaining velocity projection uses the entire training velocity grid. The speedups do not imply a fully sampled online solver.

**Why there are two four-dimensional cohorts.** In the original cohort the full factor model with 3,584 coefficients reached 1.3047% → 1.2962% → 1.2937% worst dense error at sides 16 → 24 → 32. Sampling gave 1.3051% → 1.3086% → 1.3058%. Both miss the target at every side. Case 7 has the largest error at output 3 in both methods across all batches and precisions. Removing samples alone cannot explain these failures. The sampled global POD surrogate passed but ran at 0.561× → 0.549× → 0.508× the grid throughput.

**Separate 4D repeat.** After those misses we expanded development from 24 to 72 cases, tightened the factor ceiling to 0.5% and froze 6,400 coefficients. We kept the original grid and POD menu. On another 24 fresh cases the sampled model reached 0.43409% → 0.43271% → 0.43161% worst error and 2.583× → 2.397× → 2.412× the grid throughput. Full-site throughput ratios were 2.410× → 1.677× → 1.245×. This changes the model and cohort together. The repeat does not repair the initial failure or isolate the effect of margin.

At sides 16 → 24 → 32, the 2D sampled solver reached 1.837× → 1.825× → 1.916× the grid throughput. The full-site solver reached 1.833× → 1.824× → 1.861×. On these short calls, saving site work has little effect. Many queries are needed for the fit to pay back.

The complete sweep contains 3,245 timed settings. An independent reduction of clock arrays reproduced 1,191 ratios and timing intervals. Every match uses a shared ceiling. Actual errors differ between methods.

![Speed and position samples](figures/sites.png)

### Complete distribution at every output

R labels the separate replication. MISS gives the fastest observed failing time for context. It receives no matched speedup. The grid row names the fastest qualifying grid by throughput. Its size counts source cells. Reduced sizes give position × velocity ranks or the number of POD modes. Sites count online nonlinear quadrature points over all training positions. Work shows site contractions and then principal matrix products including those contractions, in multiply-accumulates per RK stage. POD work includes both basis transformations described below. Errors describe the throughput winner. Clocks are milliseconds per query with batch size in parentheses. Each speed ratio uses the fastest eligible grid in its own column. Above unity favors the row. A dash in payback means no positive savings or no fit.


| Dim | Side | Solver | Size | Sites | Site / total work | Median / worst | Latency | Grid / row | Throughput ms | Grid / row | Fit s | Payback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 16 | Real | 720 | — | — | 0.73053% / 0.77354% | 1.788 (1) | 1.000× [1.000, 1.000] | 0.03378 (64) | 1.000× [1.000, 1.000] | — | — |
| 2 | 16 | Full | 256 (16 × 16) | 24/24 | 12,288 / 24,576 | 0.27496% / 0.59754% | 0.9138 (1) | 1.957× [1.939, 1.967] | 0.01843 (64) | 1.833× [1.816, 2.226] | 7.503 | 488,612 |
| 2 | 16 | Sample | 256 (16 × 16) | 16/24 | 8,192 / 20,480 | 0.27788% / 0.62714% | 0.7839 (1) | 2.281× [2.262, 2.295] | 0.01839 (64) | 1.837× [1.830, 2.238] | 7.127 | 462,840 |
| 2 | 16 | POD | 256 | 16/24 | 30,720 / 622,080 | 0.28897% / 0.51607% | 1.313 (1) | 1.362× [1.356, 1.368] | 0.03373 (64) | 1.002× [0.992, 1.234] | 11.24 | 195,757,017 |
| 2 | 24 | Real | 864 | — | — | 0.71949% / 0.77163% | 1.79 (1) | 1.000× [1.000, 1.000] | 0.03359 (64) | 1.000× [1.000, 1.000] | — | — |
| 2 | 24 | Full | 256 (16 × 16) | 36/36 | 18,432 / 30,720 | 0.27322% / 0.53002% | 0.9179 (1) | 1.950× [1.933, 1.962] | 0.01841 (64) | 1.824× [1.776, 2.106] | 8.546 | 563,066 |
| 2 | 24 | Sample | 256 (16 × 16) | 16/36 | 8,192 / 20,480 | 0.28673% / 0.58454% | 0.7819 (1) | 2.289× [2.264, 2.303] | 0.0184 (64) | 1.825× [1.814, 2.161] | 8.127 | 535,111 |
| 2 | 24 | POD | 256 | 16/36 | 30,720 / 622,080 | 0.33616% / 0.52847% | 1.302 (1) | 1.374× [1.366, 1.387] | 0.03347 (64) | 1.003× [0.986, 1.198] | 12.58 | 111,359,638 |
| 2 | 32 | Real | 864 | — | — | 0.71972% / 0.77211% | 1.709 (1) | 1.000× [1.000, 1.000] | 0.03451 (64) | 1.000× [1.000, 1.000] | — | — |
| 2 | 32 | Full | 256 (16 × 16) | 48/48 | 24,576 / 36,864 | 0.27528% / 0.53709% | 0.9277 (1) | 1.842× [1.805, 1.851] | 0.01854 (64) | 1.861× [1.824, 2.097] | 9.503 | 595,158 |
| 2 | 32 | Sample | 256 (16 × 16) | 16/48 | 8,192 / 20,480 | 0.28708% / 0.5811% | 0.7976 (1) | 2.142× [2.106, 2.160] | 0.01801 (64) | 1.916× [1.877, 2.186] | 9.046 | 548,332 |
| 2 | 32 | POD | 256 | 16/48 | 30,720 / 622,080 | 0.33804% / 0.53628% | 1.334 (1) | 1.281× [1.270, 1.288] | 0.03406 (64) | 1.013× [0.993, 1.235] | 13.81 | 30,375,515 |
| 4 | 16 | FFT | 82,944 | — | — | 0.71356% / 0.80778% | 5.073 (1) | 1.000× [1.000, 1.000] | 0.3232 (64) | 1.000× [1.000, 1.000] | — | — |
| 4 | 16 | Full MISS | 3,584 (64 × 56) | 256/256 | 3,670,016 / 4,931,584 | 0.39852% / 1.3047% | 1.742 (1) | — | 0.07884 (64) | — | 12.43 | — |
| 4 | 16 | Sample MISS | 3,584 (64 × 56) | 169/256 | 2,422,784 / 3,684,352 | 0.4003% / 1.3051% | 1.741 (1) | — | 0.07123 (64) | — | 12.21 | — |
| 4 | 16 | POD | 3,072 | 169/256 | 12,113,920 / 137,697,280 | 0.39482% / 0.80506% | 10.13 (1) | 0.501× [0.500, 0.503] | 0.5765 (64) | 0.561× [0.560, 0.579] | 31.43 | — |
| 4 | 24 | FFT | 82,944 | — | — | 0.71396% / 0.82843% | 5.088 (1) | 1.000× [1.000, 1.000] | 0.3281 (64) | 1.000× [1.000, 1.000] | — | — |
| 4 | 24 | Full MISS | 3,584 (64 × 56) | 576/576 | 8,257,536 / 9,519,104 | 0.4006% / 1.2962% | 1.892 (1) | — | 0.1145 (64) | — | 15.29 | — |
| 4 | 24 | Sample MISS | 3,584 (64 × 56) | 144/576 | 2,064,384 / 3,325,952 | 0.3888% / 1.3086% | 2.149 (1) | — | 0.09231 (64) | — | 14.73 | — |
| 4 | 24 | POD | 3,072 | 196/576 | 14,049,280 / 139,632,640 | 0.3779% / 0.68746% | 10.3 (1) | 0.494× [0.491, 0.495] | 0.5973 (64) | 0.549× [0.548, 0.575] | 42.46 | — |
| 4 | 32 | FFT | 82,944 | — | — | 0.71396% / 0.81389% | 5.129 (1) | 1.000× [1.000, 1.000] | 0.3823 (64) | 1.000× [1.000, 1.000] | — | — |
| 4 | 32 | Full MISS | 3,584 (64 × 56) | 1,024/1,024 | 14,680,064 / 15,941,632 | 0.40057% / 1.2937% | 2.009 (1) | — | 0.169 (64) | — | 14.47 | — |
| 4 | 32 | Sample MISS | 3,584 (64 × 56) | 144/1,024 | 2,064,384 / 3,325,952 | 0.38722% / 1.3058% | 2.154 (1) | — | 0.1156 (64) | — | 14.18 | — |
| 4 | 32 | POD | 3,072 | 169/1,024 | 12,113,920 / 137,697,280 | 0.39988% / 0.88078% | 12.55 (1) | 0.409× [0.408, 0.410] | 0.7519 (64) | 0.508× [0.507, 0.524] | 52.2 | — |
| 6 | 16 | FFT | 13,824,000 | — | — | 0.72355% / 0.77278% | 64.2 (1) | 1.000× [1.000, 1.000] | 56.9 (8) | 1.000× [1.000, 1.000] | — | — |
| 6 | 16 | Full | 28,672 (128 × 224) | 1,728/1,728 | 297,271,296 / 346,816,512 | 0.35788% / 0.72766% | 5.422 (1) | 11.841× [11.808, 11.863] | 2.156 (64) | 26.393× [26.318, 26.439] | 36.88 | 674 |
| 6 | 16 | Sample | 28,672 (128 × 224) | 1,331/1,728 | 228,974,592 / 278,519,808 | 0.36195% / 0.73551% | 4.864 (1) | 13.200× [13.147, 13.250] | 1.956 (64) | 29.092× [29.005, 29.142] | 36.83 | 671 |
| 6 | 24 | FFT | 13,824,000 | — | — | 0.72637% / 0.77277% | 68.09 (1) | 1.000× [1.000, 1.000] | 63.56 (8) | 1.000× [1.000, 1.000] | — | — |
| 6 | 24 | Full | 28,672 (128 × 224) | 4,096/4,096 | 704,643,072 / 754,188,288 | 0.34568% / 0.70491% | 15.54 (1) | 4.380× [4.376, 4.385] | 12.87 (8) | 4.940× [4.928, 4.946] | 128.6 | 2,537 |
| 6 | 24 | Sample | 28,672 (128 × 224) | 1,331/4,096 | 228,974,592 / 278,519,808 | 0.34736% / 0.70662% | 13.31 (1) | 5.117× [5.100, 5.121] | 10.53 (8) | 6.037× [5.987, 6.042] | 128.6 | 2,425 |
| 4R | 16 | FFT | 82,944 | — | — | 0.69228% / 0.76161% | 5.136 (1) | 1.000× [1.000, 1.000] | 0.3225 (64) | 1.000× [1.000, 1.000] | — | — |
| 4R | 16 | Full | 6,400 (80 × 80) | 256/256 | 6,553,600 / 9,625,600 | 0.14765% / 0.4325% | 2.085 (1) | 2.463× [2.450, 2.477] | 0.1338 (64) | 2.410× [2.382, 2.418] | 11.92 | 63,207 |
| 4R | 16 | Sample | 6,400 (80 × 80) | 196/256 | 5,017,600 / 8,089,600 | 0.15728% / 0.43409% | 1.969 (1) | 2.608× [2.595, 2.630] | 0.1248 (64) | 2.583× [2.571, 2.593] | 11.66 | 58,981 |
| 4R | 16 | POD | 3,072 | 169/256 | 12,113,920 / 137,697,280 | 0.38026% / 0.62925% | 10.04 (1) | 0.512× [0.511, 0.513] | 0.5613 (64) | 0.574× [0.565, 0.590] | 30.56 | — |
| 4R | 24 | FFT | 82,944 | — | — | 0.6922% / 0.7633% | 5.022 (1) | 1.000× [1.000, 1.000] | 0.3299 (64) | 1.000× [1.000, 1.000] | — | — |
| 4R | 24 | Full | 6,400 (80 × 80) | 576/576 | 14,745,600 / 17,817,600 | 0.14868% / 0.43263% | 2.311 (1) | 2.173× [2.167, 2.181] | 0.1967 (64) | 1.677× [1.670, 1.682] | 14.21 | 106,683 |
| 4R | 24 | Sample | 6,400 (80 × 80) | 225/576 | 5,760,000 / 8,832,000 | 0.14883% / 0.43271% | 1.995 (1) | 2.517× [2.490, 2.539] | 0.1376 (64) | 2.397× [2.387, 2.406] | 13.75 | 71,491 |
| 4R | 24 | POD | 3,072 | 196/576 | 14,049,280 / 139,632,640 | 0.37575% / 0.5177% | 10.26 (1) | 0.490× [0.489, 0.492] | 0.5683 (64) | 0.581× [0.572, 0.589] | 41.58 | — |
| 4R | 32 | FFT | 82,944 | — | — | 0.6922% / 0.75968% | 5.158 (1) | 1.000× [1.000, 1.000] | 0.3805 (64) | 1.000× [1.000, 1.000] | — | — |
| 4R | 32 | Full | 6,400 (80 × 80) | 1,024/1,024 | 26,214,400 / 29,286,400 | 0.1488% / 0.43161% | 2.436 (1) | 2.118× [2.086, 2.142] | 0.3055 (64) | 1.245× [1.242, 1.251] | 15.25 | 203,340 |
| 4R | 32 | Sample | 6,400 (80 × 80) | 225/1,024 | 5,760,000 / 8,832,000 | 0.14883% / 0.43161% | 2.046 (1) | 2.521× [2.488, 2.543] | 0.1577 (64) | 2.412× [2.404, 2.434] | 14.63 | 65,674 |
| 4R | 32 | POD | 3,072 | 169/1,024 | 12,113,920 / 137,697,280 | 0.39325% / 0.83863% | 12.53 (1) | 0.412× [0.411, 0.413] | 0.7542 (64) | 0.505× [0.503, 0.518] | 52.14 | — |

[All settings, missed targets and memory exclusions](SITES-MENU.md)

For a failure the table shows the best observed maximum on the failed step of the study. Early development stops give only a lower bound.


| Dim | Side | Model | Stage | Observed miss |
|---|---|---|---|---|
| 4 | 16 | Full | Test | 1.3047% |
| 4 | 16 | Sample | Test | 1.3051% |
| 4 | 24 | Full | Test | 1.2962% |
| 4 | 24 | Sample | Test | 1.3086% |
| 4 | 32 | Full | Test | 1.2936% |
| 4 | 32 | Sample | Test | 1.3058% |

### Output size, dimension and the work inside a stage

Read across each row in the order shown. Grid cells count the source grid of the fastest eligible dense solver at its best batch. Requested values per frame count output points, including interpolated values. A changing source can reflect a different method, precision or batch. Only ratios measured inside a job enter the speed trends.


| Comparison | Order | Values per frame | Source cells | Unknowns | Full sites | Sampled sites | Sampled work | Grid / full | Grid / sampled | Full / sampled |
|---|---|---|---|---|---|---|---|---|---|---|
| Side 16 | 2 → 4 → 6 | 256 → 65,536 → 16,777,216 | 720 → 82,944 → 13,824,000 | 256 → 3,584 → 28,672 | 24 → 256 → 1,728 | 16 → 169 → 1,331 | 20,480 → 3,684,352 → 278,519,808 | 1.833× → Miss → 26.393× | 1.837× → Miss → 29.092× | 1.002× → — → 1.102× |
| Side 24 | 2 → 4 → 6 | 576 → 331,776 → 191,102,976 | 864 → 82,944 → 13,824,000 | 256 → 3,584 → 28,672 | 36 → 576 → 4,096 | 16 → 144 → 1,331 | 20,480 → 3,325,952 → 278,519,808 | 1.824× → Miss → 4.940× | 1.825× → Miss → 6.037× | 1.001× → — → 1.222× |
| Side 32 | 2 → 4 | 1,024 → 1,048,576 | 864 → 82,944 | 256 → 3,584 | 48 → 1,024 | 16 → 144 | 20,480 → 3,325,952 | 1.861× → Miss | 1.916× → Miss | 1.029× → — |
| 2D | 16 → 24 → 32 | 256 → 576 → 1,024 | 720 → 864 → 864 | 256 → 256 → 256 | 24 → 36 → 48 | 16 → 16 → 16 | 20,480 → 20,480 → 20,480 | 1.833× → 1.824× → 1.861× | 1.837× → 1.825× → 1.916× | 1.002× → 1.001× → 1.029× |
| 4D | 16 → 24 → 32 | 65,536 → 331,776 → 1,048,576 | 82,944 → 82,944 → 82,944 | 3,584 → 3,584 → 3,584 | 256 → 576 → 1,024 | 169 → 144 → 144 | 3,684,352 → 3,325,952 → 3,325,952 | Miss → Miss → Miss | Miss → Miss → Miss | — → — → — |
| 6D | 16 → 24 | 16,777,216 → 191,102,976 | 13,824,000 → 13,824,000 | 28,672 → 28,672 | 1,728 → 4,096 | 1,331 → 1,331 | 278,519,808 → 278,519,808 | 26.393× → 4.940× | 29.092× → 6.037× | 1.102× → 1.222× |

Here full / sampled divides the time for the full-site factor method by the sampled time. A value below unity means the extra sampling step saved no elapsed time. Both models still project the equilibrium on the velocity grid, and dense reconstruction must touch every requested output. At fixed error, a larger requested side need not require a larger internal grid. The output-size experiment measures both quantities separately.

### What was frozen and checked

In the primary study each dimension has 24 fresh cases. The same cases recur at every side. Training and development each used 24 cases for the factor models. We kept the earlier nonlinear beam family and horizon $T=7.2$. We froze ranks, quadrature sides, admissible grids and precision-specific steps before drawing the cohort. Only training data entered the fits. The largest refinement gap in the checked subset was 0.023782%. The refinement checks use the first 2 cases per panel. They are sensitivity checks with no guaranteed error bound.

For the primary study, a case passes development only when every distribution, charge and energy error meets the 0.8% ceiling. The grid search uses the same finite source list for each method, screening until two pass, testing their smaller neighbours and retaining the two smallest passes. Each reduced model takes the first passing rank pair in its registered menu. We scan every smaller quadrature side at that rank, then bisect steps for every method, including both precisions. These are discrete menu minima. Faster untested grids or rank pairs could exist. Each test service requires all cases at or below 1%. A failed service is excluded even if the median passes. Timings use the fastest passing frozen candidate separately for each service, with the same development protocol across services.

The factor state is a matrix with $r$ position and $m$ velocity directions. The position functions $X$ and Poisson response $G$ are interpolated onto $S$ equally spaced sites in all $p$ position dimensions. We integrate the equilibrium forcing with precomputed $X^T G$. Only the nonlinear force needs samples. Its two tall matrix products cost $2pSrm$. Streaming and the velocity projection contribute $prm(r+2m)$ more. These are work proxies, excluding vector operations, projection of initial data and reconstruction. A tensor rule still multiplies its side count across axes.

In the separate 4D repeat, the two factor variants use the stricter margin and expanded development set recorded above. The grid and POD settings carry over unchanged from the primary development freeze and run again on the new cohort.
The sampled POD surrogate also uses this nonlinear rule. It expands and projects the coefficient vector in the larger support at each stage. Multiply the number of POD modes by twice the support size for the extra work. The earlier failed trajectory and expensive fit motivated the registered exclusion in the highest dimension.

All clocks use NVIDIA H200. Each comparison uses a single allocation. The reference solution uses fourth-order composition in double precision. For the largest 6D side (24), cached transferred perturbations use single precision after a round-trip check. The score accumulates in double. Development timing includes references and search. Offline fit covers data generation, factorization, operators and first construction for that row. Payback divides this cost by the per-query throughput saving in that allocation, excluding selection. It is an estimate for repeat use.

Take the median synchronized time per query across repetitions and then groups. When a batch exceeds the cohort size, it cycles through the same cases. Hardware limits and conservative work-buffer allowances exclude some sizes. Intervals give central 95% ranges over 2,000 bootstrap draws with seed 20261211. Resample groups through shared case indices and resample timing repetitions, repeating the minimum over eligible settings and batches. With a single group the interval covers timing noise alone. Neither the accuracy cutoff nor its uncertainty is resampled.

CPU replay reconstructed 248 sets of velocity samples from saved projected rows. The largest absolute discrepancy was 9.25e-08. Full error replay uses archived GPU block sums and energy traces. Each job also tested a passing trajectory on a fixed sub-lattice. All 672 swaps and 672 shifts exceeded the error target. The checks do not recompute the entire reference.


| Dim | Side | Train | Reference | Space gap | Time gap | Development s | Fit s | Memory skips |
|---|---|---|---|---|---|---|---|---|
| 2 | 16 | 24 × 40 | 24 × 40 | 0.00062639% | 0.0066885% | 135.8 | 6.774 | 0 |
| 2 | 24 | 36 × 48 | 36 × 48 | 0.00010853% | 0.006693% | 140.4 | 7.763 | 0 |
| 2 | 32 | 48 × 56 | 48 × 56 | 8.9806e-05% | 0.006693% | 144.4 | 8.644 | 0 |
| 4 | 16 | 16 × 32 | 16 × 32 | 0.016846% | 0.0060166% | 221.7 | 11.45 | 0 |
| 4 | 24 | 24 × 36 | 24 × 36 | 0.00094782% | 0.0060535% | 242.4 | 13.84 | 0 |
| 4 | 32 | 32 × 40 | 32 × 40 | 0.00011509% | 0.0060535% | 249.9 | 13.38 | 0 |
| 6 | 16 | 12 × 24 | 16 × 28 | 0.007616% | 0.0063917% | 953.6 | 35.28 | 53 |
| 6 | 24 | 16 × 28 | 16 × 28 | 0.0079432% | 0.0063924% | 1909 | 127 | 74 |
| 4R | 16 | 16 × 32 | 16 × 32 | 0.01524% | 0.0068284% | 86.24 | 10.91 | 0 |
| 4R | 24 | 24 × 36 | 24 × 36 | 0.00021043% | 0.0068389% | 93.56 | 12.92 | 0 |
| 4R | 32 | 32 × 40 | 32 × 40 | 2.0809e-05% | 0.006839% | 97.63 | 13.66 | 0 |

The previous side is the next smaller integer quadrature side at the screening step count. A blank means no smaller site rule was needed for this row. The last column gives the worst across selected precisions and outputs on development.


| Dim | Side | Method | Support | Site side | Previous error | Bits and steps per interval | Dev worst |
|---|---|---|---|---|---|---|---|
| 2 | 16 | Full | 16 × 16 | 24 | — | 64b 4 / 32b 4 | 0.63265% |
| 2 | 16 | Sample | 16 × 16 | 16 | 0.82421% | 64b 4 / 32b 4 | 0.65028% |
| 2 | 16 | POD | 24 × 40 | 16 | 0.86222% | 64b 4 / 32b 4 | 0.70147% |
| 2 | 24 | Full | 16 × 16 | 36 | — | 64b 4 / 32b 4 | 0.62638% |
| 2 | 24 | Sample | 16 × 16 | 16 | 0.82297% | 64b 4 / 32b 4 | 0.63919% |
| 2 | 24 | POD | 24 × 40 | 16 | 0.98989% | 64b 4 / 32b 4 | 0.74565% |
| 2 | 32 | Full | 16 × 16 | 48 | — | 64b 4 / 32b 4 | 0.61209% |
| 2 | 32 | Sample | 16 × 16 | 16 | 0.8227% | 64b 4 / 32b 4 | 0.63863% |
| 2 | 32 | POD | 24 × 40 | 16 | 0.99934% | 64b 4 / 32b 4 | 0.74175% |
| 4 | 16 | Full | 64 × 56 | 16 | — | 64b 4 / 32b 4 | 0.75503% |
| 4 | 16 | Sample | 64 × 56 | 13 | 0.88391% | 64b 4 / 32b 4 | 0.7562% |
| 4 | 16 | POD | 112 × 160 | 13 | 0.8375% | 64b 4 / 32b 4 | 0.75698% |
| 4 | 24 | Full | 64 × 56 | 24 | — | 64b 4 / 32b 4 | 0.75434% |
| 4 | 24 | Sample | 64 × 56 | 12 | 1.7558% | 64b 5 / 32b 5 | 0.75611% |
| 4 | 24 | POD | 112 × 160 | 14 | 0.81018% | 64b 4 / 32b 4 | 0.62929% |
| 4 | 32 | Full | 64 × 56 | 32 | — | 64b 4 / 32b 4 | 0.7516% |
| 4 | 32 | Sample | 64 × 56 | 12 | 1.7591% | 64b 5 / 32b 5 | 0.75594% |
| 4 | 32 | POD | 112 × 160 | 13 | 1.1995% | 64b 5 / 32b 5 | 0.78893% |
| 6 | 16 | Full | 128 × 224 | 12 | — | 64b 4 / 32b 4 | 0.7614% |
| 6 | 16 | Sample | 128 × 224 | 11 | 0.96248% | 64b 4 / 32b 4 | 0.76171% |
| 6 | 24 | Full | 128 × 224 | 16 | — | 64b 4 / 32b 4 | 0.75896% |
| 6 | 24 | Sample | 128 × 224 | 11 | 0.82326% | 64b 4 / 32b 4 | 0.75896% |
| 4R | 16 | Full | 80 × 80 | 16 | — | 64b 5 / 32b 5 | 0.45995% |
| 4R | 16 | Sample | 80 × 80 | 14 | 0.64037% | 64b 5 / 32b 5 | 0.48196% |
| 4R | 16 | POD | 112 × 160 | 13 | 0.8375% | 64b 4 / 32b 4 | 0.75698% |
| 4R | 24 | Full | 80 × 80 | 24 | — | 64b 5 / 32b 5 | 0.46101% |
| 4R | 24 | Sample | 80 × 80 | 15 | 0.72171% | 64b 5 / 32b 5 | 0.46031% |
| 4R | 24 | POD | 112 × 160 | 14 | 0.81018% | 64b 4 / 32b 4 | 0.62929% |
| 4R | 32 | Full | 80 × 80 | 32 | — | 64b 5 / 32b 5 | 0.46157% |
| 4R | 32 | Sample | 80 × 80 | 15 | 0.70205% | 64b 5 / 32b 5 | 0.46312% |
| 4R | 32 | POD | 112 × 160 | 13 | 1.1995% | 64b 5 / 32b 5 | 0.78893% |

### Query cost versus batch size

The best eligible time per query in milliseconds is shown for each batch. Accuracy, throughput ratio and payback refer to the fastest batch. Single ratios use the fastest single-query configuration. Native state latency excludes decoding. Charge and energy and the distribution include output at every requested time.


| Dim | Side | Output | Method | 1 | 2 | 8 | 64 | Best batch | Median | Worst | Single ratio | Throughput ratio | Payback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 16 | Final state | Grid | 1.587 | 0.7931 | 0.2004 | 0.03183 | 64 | 0.55022% | 0.73682% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 16 | Final state | Full | 0.8455 | 0.4898 | 0.1229 | 0.01742 | 64 | 0.2473% | 0.59753% | 1.876× [1.862, 1.884] | 1.827× [1.771, 2.146] | 520,970 |
| 2 | 16 | Final state | Sample | 0.7148 | 0.4829 | 0.1223 | 0.01734 | 64 | 0.25289% | 0.62714% | 2.220× [2.208, 2.230] | 1.836× [1.818, 2.200] | 491,870 |
| 2 | 16 | Final state | POD | 1.244 | 0.8894 | 0.2054 | 0.03185 | 64 | 0.24695% | 0.51165% | 1.275× [1.271, 1.280] | 0.999× [0.989, 1.214] | — |
| 2 | 16 | Final state | Real | 1.587 | 0.7931 | 0.2004 | 0.03183 | 64 | 0.55022% | 0.73682% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 16 | Final state | FFT | 2.781 | 1.4 | 0.3503 | 0.04357 | 64 | 0.54704% | 0.65126% | 0.571× [0.569, 0.573] | 0.730× [0.725, 0.870] | — |
| 2 | 16 | Final state | Delta | 2.858 | 1.435 | 0.358 | 0.04475 | 64 | 0.54743% | 0.6511% | 0.555× [0.554, 0.559] | 0.711× [0.704, 0.769] | — |
| 2 | 16 | Final state | FFT4 | 3.188 | 1.594 | 0.4003 | 0.05005 | 64 | 0.2759% | 0.79766% | 0.498× [0.496, 0.501] | 0.636× [0.629, 0.701] | — |
| 2 | 16 | Final state | Delta4 | 3.281 | 1.63 | 0.4095 | 0.05113 | 64 | 0.25528% | 0.49283% | 0.484× [0.482, 0.487] | 0.622× [0.616, 0.678] | — |
| 2 | 16 | Charge + energy | Grid | 1.664 | 0.8389 | 0.21 | 0.03316 | 64 | 0.69635% | 0.71246% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 16 | Charge + energy | Full | 0.9385 | 0.5323 | 0.1336 | 0.01881 | 64 | 0.37618% | 0.50778% | 1.773× [1.764, 1.785] | 1.763× [1.763, 2.115] | 522,888 |
| 2 | 16 | Charge + energy | Sample | 0.8066 | 0.5237 | 0.1335 | 0.01868 | 64 | 0.37632% | 0.58735% | 2.063× [2.048, 2.077] | 1.775× [1.760, 2.083] | 492,142 |
| 2 | 16 | Charge + energy | POD | 1.332 | 0.9377 | 0.2173 | 0.03331 | 64 | 0.40181% | 0.78137% | 1.249× [1.241, 1.257] | 0.995× [0.984, 1.209] | — |
| 2 | 16 | Charge + energy | Real | 1.664 | 0.8389 | 0.21 | 0.03316 | 64 | 0.69635% | 0.71246% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 16 | Charge + energy | FFT | 2.888 | 1.453 | 0.364 | 0.04566 | 64 | 0.69998% | 0.80119% | 0.576× [0.574, 0.581] | 0.726× [0.725, 0.795] | — |
| 2 | 16 | Charge + energy | Delta | 2.997 | 1.491 | 0.3704 | 0.04635 | 64 | 0.70059% | 0.80092% | 0.555× [0.553, 0.562] | 0.715× [0.709, 0.775] | — |
| 2 | 16 | Charge + energy | FFT4 | 3.32 | 1.664 | 0.4172 | 0.05176 | 64 | 0.47134% | 0.6697% | 0.501× [0.499, 0.506] | 0.641× [0.639, 0.708] | — |
| 2 | 16 | Charge + energy | Delta4 | 3.399 | 1.705 | 0.4258 | 0.05353 | 64 | 0.47151% | 0.65035% | 0.490× [0.487, 0.494] | 0.619× [0.616, 0.692] | — |
| 2 | 16 | Dense distribution | Grid | 1.788 | 0.9025 | 0.2283 | 0.03378 | 64 | 0.73053% | 0.77354% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 16 | Dense distribution | Full | 0.9138 | 0.5191 | 0.1313 | 0.01843 | 64 | 0.27496% | 0.59754% | 1.957× [1.939, 1.967] | 1.833× [1.816, 2.226] | 488,612 |
| 2 | 16 | Dense distribution | Sample | 0.7839 | 0.5184 | 0.1307 | 0.01839 | 64 | 0.27788% | 0.62714% | 2.281× [2.262, 2.295] | 1.837× [1.830, 2.238] | 462,840 |
| 2 | 16 | Dense distribution | POD | 1.313 | 0.9207 | 0.2139 | 0.03373 | 64 | 0.28897% | 0.51607% | 1.362× [1.356, 1.368] | 1.002× [0.992, 1.234] | 195,757,017 |
| 2 | 16 | Dense distribution | Real | 1.788 | 0.9025 | 0.2283 | 0.03378 | 64 | 0.73053% | 0.77354% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 16 | Dense distribution | FFT | 2.923 | 1.459 | 0.3671 | 0.04566 | 64 | 0.72026% | 0.86206% | 0.612× [0.610, 0.616] | 0.740× [0.735, 0.811] | — |
| 2 | 16 | Dense distribution | Delta | 3.003 | 1.496 | 0.3726 | 0.04669 | 64 | 0.71976% | 0.86055% | 0.595× [0.593, 0.599] | 0.724× [0.719, 0.793] | — |
| 2 | 16 | Dense distribution | FFT4 | 3.354 | 1.66 | 0.4166 | 0.05199 | 64 | 0.36285% | 0.79786% | 0.533× [0.531, 0.537] | 0.650× [0.644, 0.719] | — |
| 2 | 16 | Dense distribution | Delta4 | 3.442 | 1.711 | 0.4258 | 0.05399 | 64 | 0.35436% | 0.49754% | 0.520× [0.517, 0.523] | 0.626× [0.620, 0.706] | — |
| 2 | 24 | Final state | Grid | 1.575 | 0.7961 | 0.1977 | 0.03171 | 64 | 0.55648% | 0.68654% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 24 | Final state | Full | 0.848 | 0.49 | 0.1231 | 0.01735 | 64 | 0.24433% | 0.53002% | 1.858× [1.842, 1.867] | 1.827× [1.826, 2.210] | 595,466 |
| 2 | 24 | Final state | Sample | 0.7189 | 0.4272 | 0.1226 | 0.01737 | 64 | 0.26295% | 0.56899% | 2.191× [2.168, 2.204] | 1.825× [1.823, 2.184] | 567,051 |
| 2 | 24 | Final state | POD | 1.232 | 0.8878 | 0.207 | 0.0318 | 64 | 0.3201% | 0.52847% | 1.279× [1.273, 1.287] | 0.997× [0.987, 1.212] | — |
| 2 | 24 | Final state | Real | 1.575 | 0.7961 | 0.1977 | 0.03171 | 64 | 0.55648% | 0.68654% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 24 | Final state | FFT | 2.785 | 1.386 | 0.349 | 0.04355 | 64 | 0.56071% | 0.89266% | 0.566× [0.564, 0.569] | 0.728× [0.721, 0.791] | — |
| 2 | 24 | Final state | Delta | 2.852 | 1.434 | 0.3619 | 0.04534 | 64 | 0.56086% | 0.8986% | 0.552× [0.551, 0.555] | 0.699× [0.699, 0.761] | — |
| 2 | 24 | Final state | FFT4 | 3.18 | 1.611 | 0.397 | 0.0499 | 64 | 0.25437% | 0.42932% | 0.495× [0.494, 0.498] | 0.635× [0.631, 0.699] | — |
| 2 | 24 | Final state | Delta4 | 3.312 | 1.626 | 0.4132 | 0.05137 | 64 | 0.25461% | 0.42908% | 0.476× [0.474, 0.478] | 0.617× [0.612, 0.677] | — |
| 2 | 24 | Charge + energy | Grid | 1.662 | 0.832 | 0.21 | 0.0329 | 64 | 0.69558% | 0.71201% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 24 | Charge + energy | Full | 0.9485 | 0.5337 | 0.1442 | 0.01879 | 64 | 0.37634% | 0.50647% | 1.752× [1.746, 1.770] | 1.751× [1.751, 2.057] | 605,835 |
| 2 | 24 | Charge + energy | Sample | 0.803 | 0.4814 | 0.1337 | 0.01845 | 64 | 0.38065% | 0.52218% | 2.069× [2.030, 2.083] | 1.783× [1.717, 2.129] | 562,410 |
| 2 | 24 | Charge + energy | POD | 1.315 | 0.9394 | 0.2189 | 0.03333 | 64 | 0.42689% | 0.75784% | 1.264× [1.256, 1.279] | 0.987× [0.974, 1.221] | — |
| 2 | 24 | Charge + energy | Real | 1.662 | 0.832 | 0.21 | 0.0329 | 64 | 0.69558% | 0.71201% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 24 | Charge + energy | FFT | 2.893 | 1.45 | 0.3634 | 0.04553 | 64 | 0.69942% | 0.80172% | 0.574× [0.572, 0.580] | 0.723× [0.723, 0.792] | — |
| 2 | 24 | Charge + energy | Delta | 2.954 | 1.482 | 0.3674 | 0.04633 | 64 | 0.70058% | 0.80138% | 0.563× [0.561, 0.567] | 0.710× [0.709, 0.773] | — |
| 2 | 24 | Charge + energy | FFT4 | 3.288 | 1.656 | 0.4112 | 0.05238 | 64 | 0.46826% | 0.56351% | 0.505× [0.503, 0.510] | 0.628× [0.628, 0.706] | — |
| 2 | 24 | Charge + energy | Delta4 | 3.402 | 1.7 | 0.4225 | 0.05301 | 64 | 0.47152% | 0.65074% | 0.488× [0.487, 0.493] | 0.621× [0.621, 0.687] | — |
| 2 | 24 | Dense distribution | Grid | 1.79 | 0.9043 | 0.2276 | 0.03359 | 64 | 0.71949% | 0.77163% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 24 | Dense distribution | Full | 0.9179 | 0.5214 | 0.1437 | 0.01841 | 64 | 0.27322% | 0.53002% | 1.950× [1.933, 1.962] | 1.824× [1.776, 2.106] | 563,066 |
| 2 | 24 | Dense distribution | Sample | 0.7819 | 0.4695 | 0.1314 | 0.0184 | 64 | 0.28673% | 0.58454% | 2.289× [2.264, 2.303] | 1.825× [1.814, 2.161] | 535,111 |
| 2 | 24 | Dense distribution | POD | 1.302 | 0.9232 | 0.2148 | 0.03347 | 64 | 0.33616% | 0.52847% | 1.374× [1.366, 1.387] | 1.003× [0.986, 1.198] | 111,359,638 |
| 2 | 24 | Dense distribution | Real | 1.79 | 0.9043 | 0.2276 | 0.03359 | 64 | 0.71949% | 0.77163% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 24 | Dense distribution | FFT | 2.893 | 1.461 | 0.3632 | 0.04621 | 64 | 0.72341% | 0.89296% | 0.619× [0.616, 0.622] | 0.727× [0.720, 0.786] | — |
| 2 | 24 | Dense distribution | Delta | 2.977 | 1.493 | 0.3766 | 0.0474 | 64 | 0.72323% | 0.8986% | 0.601× [0.599, 0.606] | 0.709× [0.707, 0.769] | — |
| 2 | 24 | Dense distribution | FFT4 | 3.341 | 1.669 | 0.4181 | 0.05205 | 64 | 0.36512% | 0.74527% | 0.536× [0.534, 0.540] | 0.645× [0.639, 0.690] | — |
| 2 | 24 | Dense distribution | Delta4 | 3.403 | 1.709 | 0.4258 | 0.05363 | 64 | 0.37242% | 0.85713% | 0.526× [0.524, 0.530] | 0.626× [0.620, 0.679] | — |
| 2 | 32 | Final state | Grid | 1.632 | 0.811 | 0.2031 | 0.03215 | 64 | 0.55602% | 0.66625% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 32 | Final state | Full | 0.8523 | 0.4931 | 0.1338 | 0.01758 | 64 | 0.24341% | 0.5371% | 1.915× [1.902, 1.942] | 1.829× [1.793, 2.275] | 652,104 |
| 2 | 32 | Final state | Sample | 0.7254 | 0.4604 | 0.1251 | 0.01617 | 64 | 0.26288% | 0.57328% | 2.250× [2.220, 2.273] | 1.989× [1.960, 2.339] | 565,849 |
| 2 | 32 | Final state | POD | 1.263 | 0.9041 | 0.2079 | 0.03233 | 64 | 0.32059% | 0.53628% | 1.292× [1.284, 1.309] | 0.995× [0.975, 1.294] | — |
| 2 | 32 | Final state | Real | 1.632 | 0.811 | 0.2031 | 0.03215 | 64 | 0.55602% | 0.66625% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 32 | Final state | FFT | 2.895 | 1.429 | 0.3591 | 0.0453 | 64 | 0.54947% | 0.61382% | 0.564× [0.561, 0.573] | 0.710× [0.699, 0.839] | — |
| 2 | 32 | Final state | Delta | 2.943 | 1.45 | 0.3612 | 0.04523 | 64 | 0.54905% | 0.61371% | 0.555× [0.551, 0.562] | 0.711× [0.702, 0.732] | — |
| 2 | 32 | Final state | FFT4 | 3.247 | 1.608 | 0.4028 | 0.05083 | 64 | 0.25607% | 0.43306% | 0.503× [0.500, 0.510] | 0.633× [0.623, 0.691] | — |
| 2 | 32 | Final state | Delta4 | 3.327 | 1.676 | 0.419 | 0.05242 | 64 | 0.27951% | 0.81621% | 0.491× [0.488, 0.498] | 0.613× [0.604, 0.688] | — |
| 2 | 32 | Charge + energy | Grid | 1.718 | 0.8567 | 0.2123 | 0.03381 | 64 | 0.69559% | 0.71202% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 32 | Charge + energy | Full | 0.9567 | 0.5404 | 0.1414 | 0.01893 | 64 | 0.37637% | 0.50649% | 1.796× [1.770, 1.809] | 1.786× [1.767, 2.102] | 638,799 |
| 2 | 32 | Charge + energy | Sample | 0.8182 | 0.5257 | 0.1346 | 0.01896 | 64 | 0.38071% | 0.52132% | 2.100× [2.062, 2.113] | 1.783× [1.770, 2.145] | 609,035 |
| 2 | 32 | Charge + energy | POD | 1.355 | 0.9501 | 0.2234 | 0.03383 | 64 | 0.42611% | 0.75805% | 1.268× [1.258, 1.278] | 0.999× [0.999, 1.255] | — |
| 2 | 32 | Charge + energy | Real | 1.718 | 0.8567 | 0.2123 | 0.03381 | 64 | 0.69559% | 0.71202% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 32 | Charge + energy | FFT | 2.946 | 1.469 | 0.3752 | 0.04615 | 64 | 0.69415% | 0.71106% | 0.583× [0.580, 0.588] | 0.733× [0.723, 0.823] | — |
| 2 | 32 | Charge + energy | Delta | 3.065 | 1.547 | 0.3801 | 0.04694 | 64 | 0.69416% | 0.71208% | 0.560× [0.557, 0.566] | 0.720× [0.711, 0.796] | — |
| 2 | 32 | Charge + energy | FFT4 | 3.338 | 1.669 | 0.4217 | 0.05293 | 64 | 0.47134% | 0.67005% | 0.515× [0.512, 0.519] | 0.639× [0.632, 0.765] | — |
| 2 | 32 | Charge + energy | Delta4 | 3.418 | 1.728 | 0.4335 | 0.05357 | 64 | 0.46849% | 0.56324% | 0.503× [0.499, 0.506] | 0.631× [0.623, 0.754] | — |
| 2 | 32 | Dense distribution | Grid | 1.709 | 0.9193 | 0.2309 | 0.03451 | 64 | 0.71972% | 0.77211% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 32 | Dense distribution | Full | 0.9277 | 0.526 | 0.1453 | 0.01854 | 64 | 0.27528% | 0.53709% | 1.842× [1.805, 1.851] | 1.861× [1.824, 2.097] | 595,158 |
| 2 | 32 | Dense distribution | Sample | 0.7976 | 0.5055 | 0.1345 | 0.01801 | 64 | 0.28708% | 0.5811% | 2.142× [2.106, 2.160] | 1.916× [1.877, 2.186] | 548,332 |
| 2 | 32 | Dense distribution | POD | 1.334 | 0.9425 | 0.2175 | 0.03406 | 64 | 0.33804% | 0.53628% | 1.281× [1.270, 1.288] | 1.013× [0.993, 1.235] | 30,375,515 |
| 2 | 32 | Dense distribution | Real | 1.709 | 0.9193 | 0.2309 | 0.03451 | 64 | 0.71972% | 0.77211% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 2 | 32 | Dense distribution | FFT | 3.008 | 1.483 | 0.3736 | 0.04689 | 64 | 0.70846% | 0.75449% | 0.568× [0.563, 0.572] | 0.736× [0.727, 0.760] | — |
| 2 | 32 | Dense distribution | Delta | 3.051 | 1.511 | 0.3827 | 0.04974 | 64 | 0.70814% | 0.75324% | 0.560× [0.556, 0.562] | 0.694× [0.679, 0.718] | — |
| 2 | 32 | Dense distribution | FFT4 | 3.361 | 1.688 | 0.4209 | 0.05394 | 64 | 0.36416% | 0.76764% | 0.508× [0.507, 0.511] | 0.640× [0.632, 0.718] | — |
| 2 | 32 | Dense distribution | Delta4 | 3.438 | 1.726 | 0.4315 | 0.05494 | 64 | 0.36806% | 0.81621% | 0.497× [0.494, 0.499] | 0.628× [0.622, 0.664] | — |
| 4 | 16 | Final state | Grid | 5.057 | 2.662 | 0.801 | 0.3 | 64 | 0.55238% | 0.75299% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 16 | Final state | POD | 9.944 | 6.508 | 1.84 | 0.5628 | 64 | 0.33034% | 0.80506% | 0.509× [0.505, 0.510] | 0.533× [0.533, 0.550] | — |
| 4 | 16 | Final state | Real | 5.141 | 2.944 | 1.677 | 1.491 | 64 | 0.5003% | 0.69038% | 0.984× [0.974, 0.990] | 0.201× [0.201, 0.202] | — |
| 4 | 16 | Final state | FFT | 5.057 | 2.662 | 0.802 | 0.3 | 64 | 0.55238% | 0.75299% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 16 | Final state | Delta | 5.272 | 2.76 | 0.801 | 0.3041 | 64 | 0.55224% | 0.7509% | 0.959× [0.946, 0.963] | 0.986× [0.965, 0.990] | — |
| 4 | 16 | Final state | FFT4 | 6.008 | 3.388 | 0.9882 | 0.4057 | 64 | 0.27076% | 0.55015% | 0.842× [0.835, 0.844] | 0.739× [0.734, 0.745] | — |
| 4 | 16 | Final state | Delta4 | 6.297 | 3.364 | 0.9993 | 0.4095 | 64 | 0.27265% | 0.64073% | 0.803× [0.797, 0.805] | 0.733× [0.718, 0.736] | — |
| 4 | 16 | Charge + energy | Grid | 5.138 | 2.808 | 0.8171 | 0.313 | 64 | 0.68701% | 0.71358% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 16 | Charge + energy | POD | 10.1 | 6.61 | 1.879 | 0.5737 | 64 | 0.41965% | 0.77471% | 0.509× [0.507, 0.512] | 0.546× [0.543, 0.564] | — |
| 4 | 16 | Charge + energy | Real | 5.138 | 2.992 | 1.712 | 1.493 | 64 | 0.60432% | 0.7002% | 1.000× [1.000, 1.000] | 0.210× [0.209, 0.210] | — |
| 4 | 16 | Charge + energy | FFT | 5.227 | 2.808 | 0.8201 | 0.313 | 64 | 0.68701% | 0.71358% | 0.983× [0.975, 0.990] | 1.000× [1.000, 1.000] | — |
| 4 | 16 | Charge + energy | Delta | 5.488 | 2.844 | 0.8171 | 0.3157 | 64 | 0.68591% | 0.71374% | 0.936× [0.930, 0.939] | 0.991× [0.977, 0.995] | — |
| 4 | 16 | Charge + energy | FFT4 | 6.263 | 3.314 | 1.017 | 0.4153 | 64 | 0.46777% | 0.51194% | 0.820× [0.815, 0.824] | 0.754× [0.752, 0.754] | — |
| 4 | 16 | Charge + energy | Delta4 | 6.429 | 3.419 | 1.027 | 0.4194 | 64 | 0.47036% | 0.51492% | 0.799× [0.796, 0.803] | 0.746× [0.728, 0.748] | — |
| 4 | 16 | Dense distribution | Grid | 5.073 | 2.714 | 0.8238 | 0.3232 | 64 | 0.71356% | 0.80778% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 16 | Dense distribution | POD | 10.13 | 6.594 | 1.865 | 0.5765 | 64 | 0.39482% | 0.80506% | 0.501× [0.500, 0.503] | 0.561× [0.560, 0.579] | — |
| 4 | 16 | Dense distribution | Real | 5.25 | 3.039 | 1.717 | 1.511 | 64 | 0.64036% | 0.79718% | 0.966× [0.957, 0.976] | 0.214× [0.213, 0.214] | — |
| 4 | 16 | Dense distribution | FFT | 5.073 | 2.714 | 0.83 | 0.3232 | 64 | 0.71356% | 0.80778% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 16 | Dense distribution | Delta | 5.379 | 2.918 | 0.8238 | 0.327 | 64 | 0.71338% | 0.81069% | 0.943× [0.939, 0.948] | 0.989× [0.952, 0.992] | — |
| 4 | 16 | Dense distribution | FFT4 | 6.193 | 3.331 | 1.049 | 0.4353 | 64 | 0.36911% | 0.55015% | 0.819× [0.816, 0.822] | 0.742× [0.735, 0.750] | — |
| 4 | 16 | Dense distribution | Delta4 | 6.508 | 3.454 | 1.048 | 0.4364 | 64 | 0.37222% | 0.64826% | 0.779× [0.777, 0.783] | 0.741× [0.723, 0.747] | — |
| 4 | 24 | Final state | Grid | 4.845 | 2.556 | 0.7558 | 0.3002 | 64 | 0.55205% | 0.73366% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 24 | Final state | Sample | 2.037 | 1.142 | 0.3607 | 0.08342 | 64 | 0.36147% | 0.99705% | 2.379× [2.372, 2.385] | 3.598× [3.479, 3.602] | 67,970 |
| 4 | 24 | Final state | POD | 10.11 | 6.513 | 1.856 | 0.5618 | 64 | 0.31267% | 0.52579% | 0.479× [0.478, 0.481] | 0.534× [0.523, 0.547] | — |
| 4 | 24 | Final state | Real | 5.263 | 3.128 | 1.8 | 1.592 | 64 | 0.45376% | 0.69962% | 0.921× [0.917, 0.928] | 0.189× [0.188, 0.189] | — |
| 4 | 24 | Final state | FFT | 4.953 | 2.556 | 0.7558 | 0.3002 | 64 | 0.55205% | 0.73366% | 0.978× [0.976, 0.988] | 1.000× [1.000, 1.000] | — |
| 4 | 24 | Final state | Delta | 4.845 | 2.596 | 0.7952 | 0.3027 | 64 | 0.55193% | 0.73243% | 1.000× [1.000, 1.000] | 0.992× [0.965, 0.995] | — |
| 4 | 24 | Final state | FFT4 | 5.801 | 3.091 | 0.9606 | 0.4009 | 64 | 0.2711% | 0.54952% | 0.835× [0.832, 0.837] | 0.749× [0.747, 0.750] | — |
| 4 | 24 | Final state | Delta4 | 6.07 | 3.234 | 0.9684 | 0.4061 | 64 | 0.26922% | 0.67383% | 0.798× [0.795, 0.801] | 0.739× [0.717, 0.740] | — |
| 4 | 24 | Charge + energy | Grid | 5.007 | 2.591 | 0.7962 | 0.3092 | 64 | 0.687% | 0.71357% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 24 | Charge + energy | POD | 10.27 | 6.61 | 1.888 | 0.5848 | 64 | 0.41415% | 0.71237% | 0.488× [0.487, 0.490] | 0.529× [0.527, 0.552] | — |
| 4 | 24 | Charge + energy | Real | 5.406 | 3.198 | 1.828 | 1.595 | 64 | 0.52888% | 0.65967% | 0.926× [0.916, 0.945] | 0.194× [0.194, 0.195] | — |
| 4 | 24 | Charge + energy | FFT | 5.007 | 2.591 | 0.7962 | 0.3092 | 64 | 0.687% | 0.71357% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 24 | Charge + energy | Delta | 5.034 | 2.644 | 0.8002 | 0.3134 | 64 | 0.6859% | 0.71373% | 0.995× [0.990, 0.999] | 0.987× [0.960, 0.989] | — |
| 4 | 24 | Charge + energy | FFT4 | 5.969 | 3.214 | 0.9998 | 0.411 | 64 | 0.46775% | 0.51172% | 0.839× [0.834, 0.843] | 0.752× [0.751, 0.755] | — |
| 4 | 24 | Charge + energy | Delta4 | 6.189 | 3.313 | 0.9946 | 0.4142 | 64 | 0.47038% | 0.51384% | 0.809× [0.803, 0.812] | 0.747× [0.730, 0.748] | — |
| 4 | 24 | Dense distribution | Grid | 5.088 | 2.745 | 0.8155 | 0.3281 | 64 | 0.71396% | 0.82843% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 24 | Dense distribution | POD | 10.3 | 6.624 | 1.898 | 0.5973 | 64 | 0.3779% | 0.68746% | 0.494× [0.491, 0.495] | 0.549× [0.548, 0.575] | — |
| 4 | 24 | Dense distribution | Real | 5.27 | 3.248 | 1.889 | 1.642 | 64 | 0.5732% | 0.84562% | 0.965× [0.958, 0.970] | 0.200× [0.199, 0.201] | — |
| 4 | 24 | Dense distribution | FFT | 5.096 | 2.803 | 0.8155 | 0.3281 | 64 | 0.71396% | 0.82843% | 0.998× [0.993, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 24 | Dense distribution | Delta | 5.088 | 2.745 | 0.8216 | 0.3323 | 64 | 0.71394% | 0.83415% | 1.000× [0.994, 1.000] | 0.987× [0.958, 0.989] | — |
| 4 | 24 | Dense distribution | FFT4 | 5.955 | 3.213 | 1.059 | 0.4309 | 64 | 0.36693% | 0.54952% | 0.854× [0.850, 0.856] | 0.761× [0.759, 0.764] | — |
| 4 | 24 | Dense distribution | Delta4 | 6.255 | 3.521 | 1.03 | 0.4361 | 64 | 0.37283% | 0.7664% | 0.813× [0.806, 0.815] | 0.752× [0.741, 0.753] | — |
| 4 | 32 | Final state | Grid | 4.923 | 2.666 | 0.7965 | 0.2996 | 64 | 0.55205% | 0.74198% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 32 | Final state | Sample | 2.054 | 1.113 | 0.36 | 0.08529 | 64 | 0.36073% | 0.9967% | 2.396× [2.386, 2.404] | 3.512× [3.485, 3.519] | 66,176 |
| 4 | 32 | Final state | POD | 12.32 | 8.076 | 2.281 | 0.6885 | 64 | 0.32995% | 0.79474% | 0.400× [0.398, 0.401] | 0.435× [0.433, 0.448] | — |
| 4 | 32 | Final state | Real | 5.078 | 2.926 | 1.698 | 1.488 | 64 | 0.49396% | 0.73393% | 0.969× [0.964, 0.975] | 0.201× [0.201, 0.202] | — |
| 4 | 32 | Final state | FFT | 4.923 | 2.666 | 0.7965 | 0.2996 | 64 | 0.55205% | 0.74198% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 32 | Final state | Delta | 5.234 | 2.766 | 0.8097 | 0.3029 | 64 | 0.55194% | 0.74146% | 0.941× [0.936, 0.944] | 0.989× [0.973, 0.992] | — |
| 4 | 32 | Final state | FFT4 | 6.031 | 3.238 | 0.9801 | 0.4 | 64 | 0.27252% | 0.56013% | 0.816× [0.813, 0.819] | 0.749× [0.747, 0.750] | — |
| 4 | 32 | Final state | Delta4 | 6.29 | 3.357 | 0.9908 | 0.4046 | 64 | 0.27157% | 0.63693% | 0.783× [0.779, 0.785] | 0.740× [0.729, 0.742] | — |
| 4 | 32 | Charge + energy | Grid | 5.041 | 2.755 | 0.822 | 0.3108 | 64 | 0.687% | 0.71358% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 32 | Charge + energy | POD | 12.52 | 8.176 | 2.318 | 0.6988 | 64 | 0.35053% | 0.84589% | 0.403× [0.402, 0.404] | 0.445× [0.441, 0.464] | — |
| 4 | 32 | Charge + energy | Real | 5.109 | 2.978 | 1.712 | 1.493 | 64 | 0.60444% | 0.69815% | 0.987× [0.984, 0.989] | 0.208× [0.208, 0.209] | — |
| 4 | 32 | Charge + energy | FFT | 5.041 | 2.755 | 0.822 | 0.3108 | 64 | 0.687% | 0.71358% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 32 | Charge + energy | Delta | 5.428 | 2.821 | 0.8221 | 0.3149 | 64 | 0.6859% | 0.71374% | 0.929× [0.926, 0.932] | 0.987× [0.978, 0.989] | — |
| 4 | 32 | Charge + energy | FFT4 | 6.166 | 3.327 | 1.013 | 0.4149 | 64 | 0.46774% | 0.51172% | 0.818× [0.815, 0.819] | 0.749× [0.748, 0.752] | — |
| 4 | 32 | Charge + energy | Delta4 | 6.495 | 3.432 | 1.025 | 0.4187 | 64 | 0.47037% | 0.51372% | 0.776× [0.775, 0.778] | 0.742× [0.735, 0.744] | — |
| 4 | 32 | Dense distribution | Grid | 5.129 | 2.748 | 0.9107 | 0.3823 | 64 | 0.71396% | 0.81389% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 32 | Dense distribution | POD | 12.55 | 8.213 | 2.369 | 0.7519 | 64 | 0.39988% | 0.88078% | 0.409× [0.408, 0.410] | 0.508× [0.507, 0.524] | — |
| 4 | 32 | Dense distribution | Real | 5.237 | 3.003 | 1.764 | 1.543 | 64 | 0.6516% | 0.89127% | 0.979× [0.976, 0.986] | 0.248× [0.247, 0.248] | — |
| 4 | 32 | Dense distribution | FFT | 5.129 | 2.748 | 0.9107 | 0.3823 | 64 | 0.71396% | 0.81389% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4 | 32 | Dense distribution | Delta | 5.5 | 2.961 | 0.9145 | 0.3844 | 64 | 0.71394% | 0.81683% | 0.933× [0.931, 0.937] | 0.995× [0.982, 0.996] | — |
| 4 | 32 | Dense distribution | FFT4 | 6.272 | 3.405 | 1.095 | 0.4823 | 64 | 0.36879% | 0.56013% | 0.818× [0.816, 0.822] | 0.793× [0.792, 0.795] | — |
| 4 | 32 | Dense distribution | Delta4 | 6.504 | 3.534 | 1.101 | 0.4892 | 64 | 0.37057% | 0.65254% | 0.789× [0.786, 0.792] | 0.782× [0.775, 0.783] | — |
| 6 | 16 | Final state | Grid | 58.92 | 54.41 | 50.9 | 50.27 | 64 | 0.56358% | 0.66738% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 16 | Final state | Full | 4.39 | 3.583 | 2.115 | 1.36 | 64 | 0.35788% | 0.72766% | 13.423× [13.337, 13.445] | 36.975× [36.866, 36.991] | 754 |
| 6 | 16 | Final state | Sample | 3.893 | 3.001 | 1.68 | 1.157 | 64 | 0.36195% | 0.73551% | 15.134× [15.089, 15.181] | 43.454× [43.326, 43.504] | 750 |
| 6 | 16 | Final state | Real | 879.5 | 838.1 | 835 | — | 8 | 0.48384% | 0.58573% | 0.067× [0.067, 0.067] | 0.060× [0.060, 0.060] | — |
| 6 | 16 | Final state | FFT | 58.92 | 54.41 | 50.9 | 50.27 | 64 | 0.56358% | 0.66738% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 16 | Final state | Delta | 59.46 | 55.08 | 51.51 | 50.8 | 64 | 0.56307% | 0.66702% | 0.991× [0.991, 0.991] | 0.990× [0.986, 0.993] | — |
| 6 | 16 | Final state | FFT4 | 80.28 | 74.53 | 70.29 | 69.24 | 64 | 0.28795% | 0.51059% | 0.734× [0.734, 0.734] | 0.726× [0.724, 0.726] | — |
| 6 | 16 | Final state | Delta4 | 81.07 | 75.45 | 71.21 | 70.13 | 64 | 0.28965% | 0.50966% | 0.727× [0.727, 0.727] | 0.717× [0.715, 0.717] | — |
| 6 | 16 | Charge + energy | Grid | 60.78 | 56.24 | 52.7 | 51.92 | 64 | 0.69292% | 0.71113% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 16 | Charge + energy | Full | 4.586 | 3.656 | 2.136 | 1.371 | 64 | 0.38385% | 0.47252% | 13.253× [13.235, 13.270] | 37.876× [37.797, 37.995] | 730 |
| 6 | 16 | Charge + energy | Sample | 4.114 | 3.085 | 1.703 | 1.166 | 64 | 0.38384% | 0.48091% | 14.771× [14.704, 14.827] | 44.515× [44.387, 44.609] | 726 |
| 6 | 16 | Charge + energy | Real | 880.4 | 842.7 | 838.7 | — | 8 | 0.6024% | 0.61892% | 0.069× [0.069, 0.069] | 0.062× [0.062, 0.062] | — |
| 6 | 16 | Charge + energy | FFT | 60.78 | 56.24 | 52.7 | 51.92 | 64 | 0.69292% | 0.71113% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 16 | Charge + energy | Delta | 61.36 | 56.93 | 53.24 | 52.55 | 64 | 0.69257% | 0.71297% | 0.990× [0.990, 0.991] | 0.988× [0.987, 0.991] | — |
| 6 | 16 | Charge + energy | FFT4 | 82.28 | 76.36 | 72 | 70.89 | 64 | 0.47072% | 0.48876% | 0.739× [0.738, 0.739] | 0.732× [0.732, 0.734] | — |
| 6 | 16 | Charge + energy | Delta4 | 83.06 | 77.24 | 72.76 | 71.78 | 64 | 0.46925% | 0.48837% | 0.732× [0.731, 0.732] | 0.723× [0.723, 0.725] | — |
| 6 | 16 | Dense distribution | Grid | 64.2 | 60.41 | 56.9 | — | 8 | 0.72355% | 0.77278% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 16 | Dense distribution | Full | 5.422 | 4.41 | 2.932 | 2.156 | 64 | 0.35788% | 0.72766% | 11.841× [11.808, 11.863] | 26.393× [26.318, 26.439] | 674 |
| 6 | 16 | Dense distribution | Sample | 4.864 | 3.963 | 2.512 | 1.956 | 64 | 0.36195% | 0.73551% | 13.200× [13.147, 13.250] | 29.092× [29.005, 29.142] | 671 |
| 6 | 16 | Dense distribution | Real | 889.2 | 850.2 | 845.4 | — | 8 | 0.6218% | 0.6747% | 0.072× [0.072, 0.072] | 0.067× [0.067, 0.067] | — |
| 6 | 16 | Dense distribution | FFT | 64.2 | 60.41 | 56.9 | — | 8 | 0.72355% | 0.77278% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 16 | Dense distribution | Delta | 64.79 | 61.05 | 57.48 | — | 8 | 0.72373% | 0.77378% | 0.991× [0.991, 0.991] | 0.990× [0.988, 0.992] | — |
| 6 | 16 | Dense distribution | FFT4 | 85.67 | 80.54 | 76.18 | — | 8 | 0.3878% | 0.53163% | 0.749× [0.749, 0.750] | 0.747× [0.745, 0.749] | — |
| 6 | 16 | Dense distribution | Delta4 | 86.56 | 81.46 | 76.96 | — | 8 | 0.38695% | 0.53083% | 0.742× [0.742, 0.742] | 0.739× [0.738, 0.741] | — |
| 6 | 24 | Final state | Grid | 58.78 | 54.28 | 50.48 | 49.69 | 64 | 0.56092% | 0.66056% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 24 | Final state | Full | 6.427 | 5.509 | 3.945 | 2.761 | 64 | 0.34568% | 0.7049% | 9.146× [9.128, 9.159] | 17.999× [17.960, 18.020] | 2,741 |
| 6 | 24 | Final state | Sample | 3.946 | 3.037 | 1.693 | 1.163 | 64 | 0.34736% | 0.70662% | 14.896× [14.849, 14.909] | 42.738× [42.599, 42.902] | 2,650 |
| 6 | 24 | Final state | Real | 877.9 | 841.8 | 834.7 | — | 8 | 0.48482% | 0.58051% | 0.067× [0.067, 0.067] | 0.060× [0.059, 0.060] | — |
| 6 | 24 | Final state | FFT | 58.78 | 54.28 | 50.48 | 49.69 | 64 | 0.56092% | 0.66056% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 24 | Final state | Delta | 59.38 | 54.94 | 51.11 | 50.36 | 64 | 0.561% | 0.66036% | 0.990× [0.989, 0.990] | 0.987× [0.985, 0.987] | — |
| 6 | 24 | Final state | FFT4 | 80.1 | 74.33 | 69.61 | 68.44 | 64 | 0.28904% | 0.50469% | 0.734× [0.733, 0.734] | 0.726× [0.724, 0.726] | — |
| 6 | 24 | Final state | Delta4 | 80.94 | 75.26 | 70.38 | 69.37 | 64 | 0.28663% | 0.49972% | 0.726× [0.726, 0.726] | 0.716× [0.716, 0.716] | — |
| 6 | 24 | Charge + energy | Grid | 60.78 | 56.11 | 52.34 | 51.63 | 64 | 0.69293% | 0.71114% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 24 | Charge + energy | Full | 6.611 | 5.588 | 3.965 | 2.766 | 64 | 0.38382% | 0.47178% | 9.194× [9.175, 9.205] | 18.663× [18.646, 18.703] | 2,633 |
| 6 | 24 | Charge + energy | Sample | 4.103 | 3.118 | 1.713 | 1.175 | 64 | 0.38382% | 0.4735% | 14.814× [14.776, 14.915] | 43.954× [43.932, 44.049] | 2,549 |
| 6 | 24 | Charge + energy | Real | 879.7 | 842.6 | 835.3 | — | 8 | 0.60224% | 0.61862% | 0.069× [0.069, 0.069] | 0.062× [0.062, 0.062] | — |
| 6 | 24 | Charge + energy | FFT | 60.78 | 56.11 | 52.34 | 51.63 | 64 | 0.69293% | 0.71114% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 24 | Charge + energy | Delta | 61.34 | 56.73 | 52.91 | 52.12 | 64 | 0.69257% | 0.71298% | 0.991× [0.990, 0.991] | 0.991× [0.990, 0.993] | — |
| 6 | 24 | Charge + energy | FFT4 | 82.07 | 76.16 | 71.44 | 70.33 | 64 | 0.47072% | 0.48875% | 0.741× [0.740, 0.741] | 0.734× [0.731, 0.736] | — |
| 6 | 24 | Charge + energy | Delta4 | 82.88 | 77.04 | 72.28 | 71.05 | 64 | 0.46924% | 0.48836% | 0.733× [0.733, 0.734] | 0.727× [0.726, 0.728] | — |
| 6 | 24 | Dense distribution | Grid | 68.09 | 66.68 | 63.56 | — | 8 | 0.72637% | 0.77277% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 24 | Dense distribution | Full | 15.54 | 14.44 | 12.87 | — | 8 | 0.34568% | 0.70491% | 4.380× [4.376, 4.385] | 4.940× [4.928, 4.946] | 2,537 |
| 6 | 24 | Dense distribution | Sample | 13.31 | 12.04 | 10.53 | — | 8 | 0.34736% | 0.70662% | 5.117× [5.100, 5.121] | 6.037× [5.987, 6.042] | 2,425 |
| 6 | 24 | Dense distribution | Real | 904.7 | 885.7 | — | — | 2 | 0.638% | 0.70719% | 0.075× [0.075, 0.075] | 0.072× [0.072, 0.072] | — |
| 6 | 24 | Dense distribution | FFT | 68.09 | 66.68 | 63.56 | — | 8 | 0.72637% | 0.77277% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 6 | 24 | Dense distribution | Delta | 68.63 | 67.37 | 64.09 | — | 8 | 0.72671% | 0.77381% | 0.992× [0.992, 0.992] | 0.992× [0.991, 0.992] | — |
| 6 | 24 | Dense distribution | FFT4 | 89.53 | 86.64 | 82.49 | — | 8 | 0.38187% | 0.53531% | 0.761× [0.760, 0.761] | 0.771× [0.770, 0.772] | — |
| 6 | 24 | Dense distribution | Delta4 | 90.34 | 87.54 | 83.19 | — | 8 | 0.3872% | 0.53979% | 0.754× [0.753, 0.754] | 0.764× [0.763, 0.764] | — |
| 4R | 16 | Final state | Grid | 4.967 | 2.59 | 0.7791 | 0.3008 | 64 | 0.53621% | 0.64495% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 16 | Final state | Full | 2.034 | 1.272 | 0.4404 | 0.1295 | 64 | 0.14238% | 0.4325% | 2.442× [2.431, 2.450] | 2.322× [2.315, 2.330] | 69,613 |
| 4R | 16 | Final state | Sample | 1.888 | 1.191 | 0.441 | 0.1216 | 64 | 0.15323% | 0.43409% | 2.631× [2.615, 2.636] | 2.475× [2.462, 2.480] | 65,029 |
| 4R | 16 | Final state | POD | 9.858 | 6.457 | 1.83 | 0.553 | 64 | 0.31572% | 0.52839% | 0.504× [0.503, 0.504] | 0.544× [0.543, 0.565] | — |
| 4R | 16 | Final state | Real | 5.003 | 2.962 | 1.67 | 1.492 | 64 | 0.48483% | 0.61323% | 0.993× [0.991, 0.994] | 0.202× [0.202, 0.202] | — |
| 4R | 16 | Final state | FFT | 4.967 | 2.59 | 0.7791 | 0.3008 | 64 | 0.53621% | 0.64495% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 16 | Final state | Delta | 5.059 | 2.791 | 0.7853 | 0.304 | 64 | 0.53619% | 0.64282% | 0.982× [0.973, 0.984] | 0.990× [0.966, 0.990] | — |
| 4R | 16 | Final state | FFT4 | 6.02 | 3.229 | 0.9806 | 0.4048 | 64 | 0.26722% | 0.44038% | 0.825× [0.823, 0.826] | 0.743× [0.742, 0.744] | — |
| 4R | 16 | Final state | Delta4 | 6.277 | 3.345 | 0.9843 | 0.4086 | 64 | 0.26858% | 0.47712% | 0.791× [0.789, 0.792] | 0.736× [0.727, 0.737] | — |
| 4R | 16 | Charge + energy | Grid | 5.103 | 2.678 | 0.806 | 0.3124 | 64 | 0.67822% | 0.7229% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 16 | Charge + energy | Full | 2.142 | 1.324 | 0.4547 | 0.1306 | 64 | 0.16465% | 0.38719% | 2.382× [2.375, 2.387] | 2.392× [2.364, 2.396] | 65,583 |
| 4R | 16 | Charge + energy | Sample | 1.986 | 1.251 | 0.4716 | 0.1236 | 64 | 0.16704% | 0.38759% | 2.570× [2.561, 2.575] | 2.528× [2.508, 2.530] | 61,739 |
| 4R | 16 | Charge + energy | POD | 10.05 | 6.563 | 1.861 | 0.5559 | 64 | 0.43468% | 0.58368% | 0.508× [0.507, 0.510] | 0.562× [0.553, 0.572] | — |
| 4R | 16 | Charge + energy | Real | 5.106 | 3.007 | 1.708 | 1.494 | 64 | 0.597% | 0.7464% | 0.999× [0.996, 1.000] | 0.209× [0.209, 0.210] | — |
| 4R | 16 | Charge + energy | FFT | 5.103 | 2.678 | 0.806 | 0.3124 | 64 | 0.67822% | 0.7229% | 1.000× [0.998, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 16 | Charge + energy | Delta | 5.221 | 2.715 | 0.8197 | 0.3166 | 64 | 0.67735% | 0.72395% | 0.977× [0.975, 0.979] | 0.987× [0.972, 0.988] | — |
| 4R | 16 | Charge + energy | FFT4 | 6.226 | 3.295 | 1.01 | 0.4161 | 64 | 0.46034% | 0.48592% | 0.820× [0.817, 0.822] | 0.751× [0.743, 0.753] | — |
| 4R | 16 | Charge + energy | Delta4 | 6.413 | 3.402 | 1.021 | 0.4196 | 64 | 0.4611% | 0.48457% | 0.796× [0.794, 0.798] | 0.744× [0.736, 0.745] | — |
| 4R | 16 | Dense distribution | Grid | 5.136 | 2.728 | 0.8174 | 0.3225 | 64 | 0.69228% | 0.76161% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 16 | Dense distribution | Full | 2.085 | 1.287 | 0.4564 | 0.1338 | 64 | 0.14765% | 0.4325% | 2.463× [2.450, 2.477] | 2.410× [2.382, 2.418] | 63,207 |
| 4R | 16 | Dense distribution | Sample | 1.969 | 1.242 | 0.4752 | 0.1248 | 64 | 0.15728% | 0.43409% | 2.608× [2.595, 2.630] | 2.583× [2.571, 2.593] | 58,981 |
| 4R | 16 | Dense distribution | POD | 10.04 | 6.557 | 1.86 | 0.5613 | 64 | 0.38026% | 0.62925% | 0.512× [0.511, 0.513] | 0.574× [0.565, 0.590] | — |
| 4R | 16 | Dense distribution | Real | 5.136 | 3.028 | 1.713 | 1.512 | 64 | 0.62102% | 0.74276% | 1.000× [1.000, 1.000] | 0.213× [0.213, 0.214] | — |
| 4R | 16 | Dense distribution | FFT | 5.174 | 2.728 | 0.8174 | 0.3225 | 64 | 0.69228% | 0.76161% | 0.993× [0.991, 0.996] | 1.000× [1.000, 1.000] | — |
| 4R | 16 | Dense distribution | Delta | 5.188 | 2.774 | 0.8375 | 0.3274 | 64 | 0.69218% | 0.76272% | 0.990× [0.987, 0.992] | 0.985× [0.971, 0.989] | — |
| 4R | 16 | Dense distribution | FFT4 | 6.182 | 3.319 | 1.025 | 0.4291 | 64 | 0.35031% | 0.45697% | 0.831× [0.829, 0.833] | 0.751× [0.750, 0.753] | — |
| 4R | 16 | Dense distribution | Delta4 | 6.426 | 3.436 | 1.041 | 0.4312 | 64 | 0.355% | 0.50065% | 0.799× [0.797, 0.801] | 0.748× [0.738, 0.750] | — |
| 4R | 24 | Final state | Grid | 4.9 | 2.576 | 0.7781 | 0.3007 | 64 | 0.53363% | 0.62649% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 24 | Final state | Full | 2.219 | 1.436 | 0.5428 | 0.1849 | 64 | 0.14257% | 0.43263% | 2.208× [2.202, 2.216] | 1.626× [1.620, 1.627] | 122,694 |
| 4R | 24 | Final state | Sample | 1.885 | 1.2 | 0.4623 | 0.1255 | 64 | 0.14272% | 0.43271% | 2.599× [2.581, 2.608] | 2.396× [2.380, 2.399] | 78,476 |
| 4R | 24 | Final state | POD | 10.06 | 6.502 | 1.849 | 0.5508 | 64 | 0.30528% | 0.49363% | 0.487× [0.486, 0.488] | 0.546× [0.542, 0.564] | — |
| 4R | 24 | Final state | Real | 5.358 | 3.15 | 1.806 | 1.595 | 64 | 0.43696% | 0.57722% | 0.914× [0.912, 0.916] | 0.189× [0.188, 0.189] | — |
| 4R | 24 | Final state | FFT | 4.9 | 2.576 | 0.7915 | 0.3007 | 64 | 0.53363% | 0.62649% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 24 | Final state | Delta | 5.122 | 2.745 | 0.7781 | 0.3052 | 64 | 0.53386% | 0.62188% | 0.957× [0.951, 0.961] | 0.985× [0.970, 0.987] | — |
| 4R | 24 | Final state | FFT4 | 6.028 | 3.214 | 0.9802 | 0.4042 | 64 | 0.25773% | 0.39089% | 0.813× [0.811, 0.814] | 0.744× [0.743, 0.745] | — |
| 4R | 24 | Final state | Delta4 | 6.259 | 3.328 | 0.9832 | 0.4086 | 64 | 0.25725% | 0.43368% | 0.783× [0.781, 0.784] | 0.736× [0.726, 0.736] | — |
| 4R | 24 | Charge + energy | Grid | 5.008 | 2.665 | 0.7978 | 0.3125 | 64 | 0.67822% | 0.72287% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 24 | Charge + energy | Full | 2.173 | 1.488 | 0.5561 | 0.1878 | 64 | 0.16463% | 0.38878% | 2.305× [2.277, 2.315] | 1.664× [1.664, 1.667] | 113,966 |
| 4R | 24 | Charge + energy | Sample | 1.981 | 1.272 | 0.4778 | 0.1275 | 64 | 0.1714% | 0.3887% | 2.528× [2.492, 2.537] | 2.450× [2.427, 2.461] | 74,344 |
| 4R | 24 | Charge + energy | POD | 10.25 | 6.597 | 1.88 | 0.5561 | 64 | 0.43746% | 0.49054% | 0.488× [0.488, 0.490] | 0.562× [0.558, 0.574] | — |
| 4R | 24 | Charge + energy | Real | 5.444 | 3.172 | 1.828 | 1.598 | 64 | 0.52419% | 0.69901% | 0.920× [0.917, 0.922] | 0.196× [0.195, 0.196] | — |
| 4R | 24 | Charge + energy | FFT | 5.008 | 2.665 | 0.7978 | 0.3125 | 64 | 0.67822% | 0.72287% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 24 | Charge + energy | Delta | 5.387 | 2.75 | 0.807 | 0.3155 | 64 | 0.67736% | 0.72393% | 0.930× [0.927, 0.933] | 0.990× [0.974, 0.995] | — |
| 4R | 24 | Charge + energy | FFT4 | 6.136 | 3.295 | 1.013 | 0.4142 | 64 | 0.46035% | 0.4858% | 0.816× [0.814, 0.818] | 0.754× [0.753, 0.756] | — |
| 4R | 24 | Charge + energy | Delta4 | 6.4 | 3.387 | 1.022 | 0.4179 | 64 | 0.4611% | 0.48444% | 0.782× [0.781, 0.784] | 0.748× [0.737, 0.751] | — |
| 4R | 24 | Dense distribution | Grid | 5.022 | 2.773 | 0.8338 | 0.3299 | 64 | 0.6922% | 0.7633% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 24 | Dense distribution | Full | 2.311 | 1.495 | 0.5675 | 0.1967 | 64 | 0.14868% | 0.43263% | 2.173× [2.167, 2.181] | 1.677× [1.670, 1.682] | 106,683 |
| 4R | 24 | Dense distribution | Sample | 1.995 | 1.264 | 0.4884 | 0.1376 | 64 | 0.14883% | 0.43271% | 2.517× [2.490, 2.539] | 2.397× [2.387, 2.406] | 71,491 |
| 4R | 24 | Dense distribution | POD | 10.26 | 6.603 | 1.892 | 0.5683 | 64 | 0.37575% | 0.5177% | 0.490× [0.489, 0.492] | 0.581× [0.572, 0.589] | — |
| 4R | 24 | Dense distribution | Real | 5.566 | 3.34 | 1.892 | 1.648 | 64 | 0.55683% | 0.74887% | 0.902× [0.900, 0.904] | 0.200× [0.200, 0.201] | — |
| 4R | 24 | Dense distribution | FFT | 5.022 | 2.773 | 0.8497 | 0.3299 | 64 | 0.6922% | 0.7633% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 24 | Dense distribution | Delta | 5.431 | 2.869 | 0.8338 | 0.3344 | 64 | 0.69218% | 0.76578% | 0.925× [0.923, 0.927] | 0.987× [0.971, 0.987] | — |
| 4R | 24 | Dense distribution | FFT4 | 6.167 | 3.311 | 1.035 | 0.4352 | 64 | 0.3519% | 0.45743% | 0.814× [0.812, 0.816] | 0.758× [0.757, 0.759] | — |
| 4R | 24 | Dense distribution | Delta4 | 6.455 | 3.452 | 1.042 | 0.4385 | 64 | 0.35346% | 0.56165% | 0.778× [0.776, 0.780] | 0.752× [0.742, 0.754] | — |
| 4R | 32 | Final state | Grid | 4.95 | 2.552 | 0.7665 | 0.2975 | 64 | 0.53387% | 0.62209% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 32 | Final state | Full | 2.305 | 1.517 | 0.6244 | 0.2764 | 64 | 0.14243% | 0.43161% | 2.148× [2.126, 2.166] | 1.077× [1.070, 1.078] | 720,501 |
| 4R | 32 | Final state | Sample | 1.925 | 1.196 | 0.4629 | 0.1269 | 64 | 0.14472% | 0.43161% | 2.571× [2.558, 2.581] | 2.344× [2.325, 2.346] | 85,778 |
| 4R | 32 | Final state | POD | 12.32 | 8.076 | 2.276 | 0.6992 | 64 | 0.33378% | 0.81034% | 0.402× [0.401, 0.403] | 0.426× [0.425, 0.441] | — |
| 4R | 32 | Final state | Real | 5.033 | 2.938 | 1.677 | 1.489 | 64 | 0.48459% | 0.6245% | 0.983× [0.981, 0.987] | 0.200× [0.199, 0.200] | — |
| 4R | 32 | Final state | FFT | 4.95 | 2.552 | 0.7665 | 0.2975 | 64 | 0.53387% | 0.62209% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 32 | Final state | Delta | 5.042 | 2.628 | 0.7802 | 0.3012 | 64 | 0.53412% | 0.62106% | 0.982× [0.970, 0.989] | 0.988× [0.955, 0.990] | — |
| 4R | 32 | Final state | FFT4 | 5.918 | 3.139 | 0.9603 | 0.3971 | 64 | 0.26602% | 0.4327% | 0.836× [0.833, 0.841] | 0.749× [0.747, 0.751] | — |
| 4R | 32 | Final state | Delta4 | 6.119 | 3.284 | 0.9682 | 0.4026 | 64 | 0.26583% | 0.45701% | 0.809× [0.806, 0.811] | 0.739× [0.721, 0.739] | — |
| 4R | 32 | Charge + energy | Grid | 5.085 | 2.648 | 0.7854 | 0.3085 | 64 | 0.67822% | 0.72288% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 32 | Charge + energy | Full | 2.457 | 1.576 | 0.6375 | 0.2782 | 64 | 0.16467% | 0.38923% | 2.070× [2.058, 2.098] | 1.109× [1.105, 1.112] | 503,520 |
| 4R | 32 | Charge + energy | Sample | 2 | 1.249 | 0.486 | 0.1282 | 64 | 0.1724% | 0.3892% | 2.542× [2.500, 2.549] | 2.406× [2.213, 2.411] | 81,152 |
| 4R | 32 | Charge + energy | POD | 12.52 | 8.18 | 2.312 | 0.6995 | 64 | 0.35829% | 0.83965% | 0.406× [0.404, 0.407] | 0.441× [0.434, 0.457] | — |
| 4R | 32 | Charge + energy | Real | 5.087 | 3.004 | 1.697 | 1.492 | 64 | 0.59684% | 0.74658% | 1.000× [0.994, 1.000] | 0.207× [0.207, 0.208] | — |
| 4R | 32 | Charge + energy | FFT | 5.09 | 2.648 | 0.7854 | 0.3085 | 64 | 0.67822% | 0.72288% | 0.999× [0.996, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 32 | Charge + energy | Delta | 5.085 | 2.71 | 0.7944 | 0.3128 | 64 | 0.67736% | 0.72394% | 1.000× [0.995, 1.000] | 0.986× [0.972, 0.991] | — |
| 4R | 32 | Charge + energy | FFT4 | 6.232 | 3.208 | 0.985 | 0.412 | 64 | 0.46034% | 0.48579% | 0.816× [0.801, 0.824] | 0.749× [0.746, 0.750] | — |
| 4R | 32 | Charge + energy | Delta4 | 6.298 | 3.333 | 0.999 | 0.4145 | 64 | 0.4611% | 0.48443% | 0.807× [0.802, 0.811] | 0.744× [0.743, 0.745] | — |
| 4R | 32 | Dense distribution | Grid | 5.158 | 2.775 | 0.8727 | 0.3805 | 64 | 0.6922% | 0.75968% | 1.000× [1.000, 1.000] | 1.000× [1.000, 1.000] | — |
| 4R | 32 | Dense distribution | Full | 2.436 | 1.619 | 0.6584 | 0.3055 | 64 | 0.1488% | 0.43161% | 2.118× [2.086, 2.142] | 1.245× [1.242, 1.251] | 203,340 |
| 4R | 32 | Dense distribution | Sample | 2.046 | 1.295 | 0.5164 | 0.1577 | 64 | 0.14883% | 0.43161% | 2.521× [2.488, 2.543] | 2.412× [2.404, 2.434] | 65,674 |
| 4R | 32 | Dense distribution | POD | 12.53 | 8.207 | 2.362 | 0.7542 | 64 | 0.39325% | 0.83863% | 0.412× [0.411, 0.413] | 0.505× [0.503, 0.518] | — |
| 4R | 32 | Dense distribution | Real | 5.158 | 2.992 | 1.769 | 1.54 | 64 | 0.62986% | 0.78895% | 1.000× [1.000, 1.000] | 0.247× [0.246, 0.248] | — |
| 4R | 32 | Dense distribution | FFT | 5.206 | 2.775 | 0.8727 | 0.3805 | 64 | 0.6922% | 0.75968% | 0.991× [0.986, 0.996] | 1.000× [0.999, 1.000] | — |
| 4R | 32 | Dense distribution | Delta | 5.171 | 2.818 | 0.8971 | 0.3819 | 64 | 0.69219% | 0.76093% | 0.997× [0.993, 1.000] | 0.996× [0.985, 1.000] | — |
| 4R | 32 | Dense distribution | FFT4 | 6.075 | 3.341 | 1.069 | 0.4797 | 64 | 0.35377% | 0.45931% | 0.849× [0.845, 0.852] | 0.793× [0.790, 0.796] | — |
| 4R | 32 | Dense distribution | Delta4 | 6.355 | 3.461 | 1.081 | 0.485 | 64 | 0.35581% | 0.49448% | 0.812× [0.809, 0.815] | 0.785× [0.776, 0.787] | — |

## Earlier tuned comparison on the four reused cases

**At batch 64, the factor model beats the grid in both lower dimensions.** The pair measurements there are launch-overhead-bound. Nearly constant call time as batch doubles reflects sequential GPU dispatch and cannot establish an arithmetic advantage. Dense grid time rises sharply in the highest dimension, where this earlier study stopped at pairs.


| Dimensions | Largest shared batch | Grid / factor state | Charge + energy | Dense | Grid dense single ms per call | Grid dense pair ms per call |
|---|---|---|---|---|---|---|
| 2 | 64 | 1.288× | 1.299× | 1.453× | 1.701 | 1.697 |
| 4 | 64 | 2.090× | 1.872× | 2.339× | 3.601 | 3.918 |
| 6 | 2 | 9.736× | 5.193× | 8.188× | 32.62 | 64.66 |

Each RK stage visits **every** training position. The proxy $2pSr m$ counts multiply-accumulates for the two field contractions in each of $p$ spatial directions with $S$ sites and ranks $r,m$. It omits streaming, velocity operators and output. Compare growth, since grid cells have different work per cell.


| Dimensions | Factor unknowns | Sites | Field work per stage | Pair dense grid cells | Tuned dev worst across services | Reused dense worst |
|---|---|---|---|---|---|---|
| 2 | 224 | 24 | 10,752 | 512 | 0.99048% | 0.34701% |
| 4 | 3,072 | 256 | 3,145,728 | 78,400 | 0.99858% | 0.3111% |
| 6 | 21,504 | 1,728 | 222,953,472 | 7,077,888 | 0.94913% | 0.81954% |

Field work grew 20,736× against 13,824× for grid cells. The 4 reused tests are milder than the development tail in the lower dimensions. Ranks and steps were selected near the cutoff. Individual 6D dense errors were 0.81954% → 0.42519% → 0.41555% → 0.45765%.


| Dimensions | Device | Fit s | Whole development s | State payback | Common payback | Dense payback |
|---|---|---|---|---|---|---|
| 2 | NVIDIA H200 | 7.541 | 113 | 38,466 | 29,701 | 23,407 |
| 4 | NVIDIA H200 | 12.46 | 338 | 24,388 | 22,139 | 17,115 |
| 6 | NVIDIA A100 80GB PCIe | 58.61 | 3413 | 2,415 | 4,254 | 2,065 |

Payback divides setup by median pair savings per query, rounded up. It excludes development references and selection. The slowest setup came from an A100. The H200 replicate took 36.53 s for setup and 713 s for the whole development run. These costs vary with hardware and the search performed.

**Global denotes a plain POD-Galerkin stand-in throughout these tables.** It has no hyper-reduction. It expands in the entire factor support learned on the original cohort. The project’s sampled bank would require a separate test.

**The compact factor model was fastest for all three outputs in every dimension in the equal-pair comparison.** It learns separate position and joint velocity spaces. The tuned product-grid method also beats the grid on median elapsed time in pairs. The global POD surrogate advances one coefficient per full function. It loses the paired comparison in the lower dimensions and misses the full development target in the highest dimension.

This repeat uses the same 4 test inputs per dimension at side 16. Training and development are disjoint from them. Previous test results were known. The main comparison admits only representations that passed all development services. Final-state-only exceptions have a separate comparison below. Each number below compares methods on NVIDIA H200 job 8495299 with the same batch size and the same error ceiling. A grid can meet the ceiling at a different error from the model.


| Fastest at equal batch 2 | 2D | 4D | 6D |
|---|---|---|---|
| Charge + energy | Factor | Factor | Factor |
| Dense distribution | Factor | Factor | Factor |
| Final state | Factor | Factor | Factor |

Time ratios below divide the fastest eligible grid time by the reduced time. Above unity favors the reduced method. A dash means the method did not qualify.


| Grid / model | Method | 2D | 4D | 6D |
|---|---|---|---|---|
| Charge + energy | Product | 1.235× | 1.109× | 1.669× |
| Charge + energy | Factor | 1.469× | 1.551× | 5.193× |
| Charge + energy | Global | 0.844× | 0.312× | — |
| Dense distribution | Product | 1.329× | 1.387× | 2.909× |
| Dense distribution | Factor | 1.612× | 1.592× | 8.188× |
| Dense distribution | Global | 0.914× | 0.387× | — |
| Final state | Product | 1.186× | 1.402× | 3.291× |
| Final state | Factor | 1.447× | 1.475× | 9.736× |
| Final state | Global | 0.802× | 0.389× | — |

### What this tells us about dimension

The compact factor state grows through 224 → 3,072 → 21,504 coefficients, a 96× increase overall. The fastest dense grids use 512 → 78,400 → 7,077,888 cells. The full position-grid product solver grows 6,750× in unknowns. The factor advantage for charge grows with dimension. For the dense distribution the first two point estimates are similar and the largest gain occurs in 6D.

**These data do not establish $O(N)$ sampling.** The per-axis output side is fixed. The factor solver still visits a full spatial grid to evaluate the field coupling. It uses full training fields and evaluates the background on a velocity grid. Coefficients count evolving unknowns. Samples and arithmetic costs are separate quantities. The cost of dense output itself grows as $N^d$. A resolution sweep with independent sample-count tuning would be needed to test the proposed law.

The fastest 6D final-state grid has 0.99846% worst error. Its margin is smaller than the 0.016454% spatial refinement gap. The compact factor model still wins if that grid is excluded. The intervals here measure repeated timings on the same inputs. They exclude reference uncertainty and variation across test cohorts.

A separate [final-state-only check](#additional-global-models-for-final-state-alone) found a 6,144-mode global POD surrogate meeting the final target at 0.87647%. Its paired grid / global ratio is 0.861×, or 1.030× with the reference buffer. Its development trajectory failed.

[Matched results and projection floors](#three-reduced-models-on-the-same-wide-family) · [All measured configurations](THREE-MENU.md)

## Earlier wide-family comparison

**Historical comparison only.** Every ratio in this earlier study uses the product-basis Galerkin solver at an untuned 64 RK4 steps in float64. The grids were tuned in float32 and float64 unless restricted to one precision. This solver advances a full position grid times a tensor product of per-axis learned velocity functions. It differs from the project’s small global bank. Both grid and product state counts can grow exponentially with dimension.

At equal batch size 2 in 6D, grid time divided by product time was 0.320× [0.320, 0.325] for charge and energy, 0.590× [0.590, 0.594] for dense output and 0.507× [0.506, 0.511] for native state. The dense winners had 512 → 57,600 → 7,077,888 cells versus 256 → 20,736 → 1,728,000 product unknowns. The 6D maximum-batch native grid passed at 0.99848%, only 0.001521 percentage points below the threshold. The reference space gap of 0.016454% exceeds that margin. Eligibility is sensitive to reference uncertainty. Only the measured product configuration was slower throughout. No tuned-model conclusion follows.

On the wider family over 1.15 plasma periods, the worst errors across all services were Tensor 0.43138% → 0.38389% → 0.43638% and Sobol 0.3382% → 0.45163% → 0.499% in 2 → 4 → 6 dimensions. None of the training-table baselines passed the development target.

At side 16, grid time divided by product time favors the product solver above unity. The following series use the original maximum batch of each implementation and single queries.

- **Charge and energy** — one query 0.419× → 0.305× → 0.300× and batch 0.363× → 0.268× → 0.334×.
- **Dense fields** — one query 0.488× → 0.385× → 0.516× and batch 0.408× → 0.415× → 0.677×.
- **Native state** — one query 0.372× → 0.304× → 0.456× and batch 0.304× → 0.328× → 0.554×.

The batched ratio changes direction for charge and energy and rises at each dimension for dense output. From 2D to 6D the product solver width grew 6,750× and training data grew 24,883×. Rebuilding each frozen tensor model took 1.302 → 2.828 → 22.38 seconds. The product solver narrows the batched dense-output gap in the highest dimension. The first two dense intervals overlap. There is no demonstrated growth in a product solver speed advantage for either output.

## Original accuracy ladder

12 held-out cases, each on nine output grids, passed the 1% perturbation target. The largest errors over the full ladder were 0.2755% for Landau, 0.16071% for Two-stream, 0.35212% for Cold beams.
These are final accuracy results for 4 fresh cases per family on 9 grids from 32 to 160 points per axis. These original parameter boxes are narrow. The grids reuse the same coefficients for each case. The cold beams cover only a short transient.

At side 160, the updated search gives these within-job comparisons. Each method meets the common threshold. The solver may be less accurate than the bank. A ratio above unity favors the bank.

| Family | Bank ms | Bank worst | Cheapest eligible | Solver ms | Solver worst | Ratio and interval |
|---|---|---|---|---|---|---|
| Landau | 68.28 | 0.27494% | Lin4_0_160_48 | 25.14 | 0.30178% | 0.368× [0.363, 0.369] |
| Two-stream | 73.18 | 0.16071% | Real_10_32_88 | 38.26 | 0.92863% | 0.523× [0.518, 0.53] |
| Cold beams | 69.3 | 0.23937% | Delta_56_108_8 | 156.1 | 0.93851% | 2.25× [2.23, 2.26] |

At side 160, cold beams gave 2.253× [2.233, 2.260] at 1% and 3.629× [3.611, 3.635] matching the bank’s median and worst errors. Solve took 42.7 ms for the solver versus 7.3 ms for the bank. Output took 110.9 versus 61.8 ms. At side 144, within-job threshold ratios differed by GPU and search panel, 3.03× on NVIDIA A100 80GB PCIe and 2.68× on NVIDIA H200. These panels cannot isolate a hardware effect. The refined intervals give the min–max across all four-case resamples conditional on the rejection screen. Landau favors the linearized solver. The three leading two-stream methods are effectively tied.

On additive waves, a one-pair grid with the same extension beat the bank in 9 of 9 comparisons. On oblique waves, the initial bank missed in 6 dimensions with 1.6631% worst error. The separate replication reached 0.39882% worst in 2 dimensions, 0.72371% worst in 4 dimensions, 0.48786% worst in 6 dimensions. The linearized solver was fastest in 9 of 9 panels. The oblique family reduces to linear waves and cannot test the proposed dimension law.


**[Earlier narrow nonlinear study](#coupled-nonlinear-counterstreams)**

For the 12 fresh nonlinear counterstream cases, each at 3 output sizes, worst errors were 0.85961% with tensor quadrature and 0.86369% with Sobol sampling. At 32 points per axis, moving through 2 → 4 → 6 dimensions, the cheapest qualifying grid solver took 1.17× → 1.92× → 24.1× the tensor bank time for the final state and 1.16× → 1.67× → 1.43× for dense output. The minimum final share in new nonzero modes was 6.09%. Even the most accurate linearized configuration had at least 41.897% worst-case error.
The narrow family cannot establish a dimension advantage. A lookup table beats the bank and dispatch dominates the lower-dimensional measurements.


Peak errors across the main ladder use the departure from equilibrium as the denominator. The longer-horizon challenge below uses a separate target relative to the full distribution.

| Family | Largest case median | Worst single case | Misses |
|---|---|---|---|
| Landau | 0.27208% | 0.2755% | 0 |
| Two-stream | 0.15921% | 0.16071% | 0 |
| Cold beams | 0.33248% | 0.35212% | 0 |

## What caused the meeting errors?

The 64-step march alone explains the meeting scores of 4.8921% and 3.3278%. The sampled metric used 2 selected times and 16 nodes per axis, all on the training lattice. Interpolation leaves those scores unchanged. At 512 steps the off-lattice reconstruction matters on the full grid. Interpolation reduces Landau’s median from 0.81276% to 0.26562%. With interpolation, quadrature sides 64, 96 and 128 give 0.56564%, 0.26562% and 0.16995% respectively. The old timings at different errors cannot establish a speedup at a common target.

Open diagnostic cases only. Sample uses times [8, 16] and full uses [4, 8, 12, 16] at 144 points per axis. Each error below is a median of case peaks.

| Run | Steps | Width | Rule | Train side | Decode | Landau sample | Landau full | Stream sample | Stream full |
|---|---|---|---|---|---|---|---|---|---|
| original | 64 | 40 | 96 | 64 | direct | 4.8921% | 5.822% | 3.3278% | 4.978% |
| direct128 | 128 | 40 | 96 | 64 | direct | 1.2634% | 1.689% | 0.88761% | 1.3326% |
| direct256 | 256 | 40 | 96 | 64 | direct | 0.37883% | 0.89761% | 0.25915% | 0.45993% |
| direct512 | 512 | 40 | 96 | 64 | direct | 0.21484% | 0.81276% | 0.15281% | 0.31419% |
| interp64 | 64 | 40 | 96 | 64 | interpolate | 4.8921% | 5.7703% | 3.3278% | 4.9567% |
| deploy | 512 | 40 | 96 | 64 | interpolate | 0.21484% | 0.26562% | 0.15281% | 0.15365% |
| width16 | 512 | 16 | 96 | 64 | interpolate | 0.24203% | 0.24082% | 0.11441% | 0.13968% |
| width32 | 512 | 32 | 96 | 64 | interpolate | 0.23925% | 0.25295% | 0.23691% | 0.23621% |
| rule64 | 512 | 40 | 64 | 64 | interpolate | 0.58238% | 0.56564% | 0.22803% | 0.21982% |
| rule128 | 512 | 40 | 128 | 64 | interpolate | 0.13964% | 0.16995% | 0.14558% | 0.14323% |
| train96 | 512 | 40 | 96 | 96 | interpolate | 0.27025% | 0.23201% | 0.095219% | 0.10908% |

The resolution control kept the old test set. Minimum column coverage fell to 92.936% on Landau. This limits what that retraining comparison can isolate. Neither retrained bank was used for qualification.

![Worst error on each output grid](figures/accuracy.png)

## Fresh cases and complete queries

Each case uses the largest $\|f-f_{\rm ref}\|_2/\|f_{\rm ref}-F\|_2$ at the requested times. Full uses $\|f_{\rm ref}\|_2$ instead. Field measures the largest absolute difference in electric energy divided by the largest sampled reference energy including initialization.
Full and field columns show case maxima. The reference is a refined numerical solution. Sampled agreement on coarse grids does not imply that a grid resolves the cold beams. Timings are medians across repetitions and then cases in milliseconds. Stage medians need not add to the median total. Compare clocks only within each family and job.

### Landau

Width 40, 512 coefficient steps, 451,584 offline quadrature nodes, 2,772 tests. Each query returns 4 complete distributions through $T=16.0$. Job 8490452.

| Side | Median | Worst | Full | Field | Misses | Slow | Encode ms | Solve ms | Decode ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.26473% | 0.26818% | 0.00040668% | 0.028375% | 0 | 0 | 0.1367 | 44.377 | 0.23374 | 44.785 |
| 48 | 0.26858% | 0.2755% | 0.00041362% | 0.02911% | 0 | 0 | 0.13645 | 44.373 | 0.42363 | 44.956 |
| 64 | 0.26416% | 0.26872% | 0.00040514% | 0.02911% | 0 | 0 | 0.13377 | 44.105 | 0.84006 | 45.132 |
| 80 | 0.27208% | 0.27494% | 0.00041936% | 0.02911% | 0 | 0 | 0.14128 | 44.292 | 1.7283 | 46.188 |
| 96 | 0.27208% | 0.27494% | 0.00041936% | 0.02911% | 0 | 0 | 0.13651 | 44.48 | 3.3053 | 47.929 |
| 112 | 0.27208% | 0.27494% | 0.00041936% | 0.02911% | 0 | 0 | 0.1436 | 44.512 | 5.9248 | 50.574 |
| 128 | 0.27208% | 0.27494% | 0.00041936% | 0.02911% | 0 | 0 | 0.13683 | 44.445 | 9.9211 | 54.503 |
| 144 | 0.27208% | 0.27494% | 0.00041936% | 0.02911% | 0 | 0 | 0.14072 | 44.39 | 15.806 | 60.348 |
| 160 | 0.27208% | 0.27494% | 0.00041936% | 0.02911% | 0 | 0 | 0.137 | 44.482 | 24.173 | 68.789 |


### Two-stream

Width 40, 512 coefficient steps, 451,584 offline quadrature nodes, 2,416 tests. Each query returns 4 complete distributions through $T=16.0$. Job 8490453.

| Side | Median | Worst | Full | Field | Misses | Slow | Encode ms | Solve ms | Decode ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.15916% | 0.16067% | 0.0048639% | 0.38449% | 0 | 0 | 0.15185 | 49.116 | 0.25909 | 49.527 |
| 48 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15574 | 49.098 | 0.44984 | 49.704 |
| 64 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15222 | 49.219 | 0.86493 | 50.248 |
| 80 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15463 | 48.887 | 1.754 | 50.825 |
| 96 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15087 | 48.992 | 3.3294 | 52.464 |
| 112 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15321 | 48.984 | 5.9548 | 55.287 |
| 128 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15261 | 49.326 | 9.9663 | 59.446 |
| 144 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.16222 | 49.276 | 15.844 | 65.345 |
| 160 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15584 | 49.089 | 24.221 | 73.484 |


### Cold beams

Width 16, 48 coefficient steps, 1,358,954,496 offline quadrature nodes, 1,168 tests. Each query returns 8 complete distributions through $T=0.3$. Job 8490454.

| Side | Median | Worst | Full | Field | Misses | Slow | Encode ms | Solve ms | Decode ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.33248% | 0.35212% | 0.020032% | 0.012129% | 0 | 0 | 0.1156 | 7.1808 | 0.34936 | 7.6321 |
| 48 | 0.24298% | 0.25619% | 0.02661% | 0.0014299% | 0 | 0 | 0.11221 | 7.0531 | 0.81877 | 7.96 |
| 64 | 0.20495% | 0.21592% | 0.03168% | 0.0034378% | 0 | 0 | 0.11918 | 7.1593 | 1.8675 | 9.1379 |
| 80 | 0.21887% | 0.23034% | 0.03619% | 0.0034609% | 0 | 0 | 0.11541 | 7.121 | 4.0443 | 11.283 |
| 96 | 0.22651% | 0.23825% | 0.037709% | 0.0034609% | 0 | 0 | 0.11855 | 6.956 | 7.8412 | 14.948 |
| 112 | 0.22757% | 0.23933% | 0.037894% | 0.0034609% | 0 | 0 | 0.11398 | 7.252 | 14.312 | 21.683 |
| 128 | 0.22761% | 0.23937% | 0.037901% | 0.0034609% | 0 | 0 | 0.12388 | 7.1697 | 24.603 | 31.927 |
| 144 | 0.22761% | 0.23937% | 0.037901% | 0.0034609% | 0 | 0 | 0.11461 | 7.2432 | 39.464 | 46.831 |
| 160 | 0.22761% | 0.23937% | 0.037901% | 0.0034609% | 0 | 0 | 0.12127 | 7.1558 | 60.916 | 68.235 |

Costs exclude training, assembling weak integrals and compiling the code. Encode uses the input amplitude. Decode includes interpolation and full field reconstruction. Each invocation supplies both its error and timing.
## Physics checks

Rates are medians per unit simulation time. Landau uses a damped cosine. Two-stream uses a late-window exponential. Both are finite-time fits, so agreement with the nonlinear reference and agreement with the asymptotic linear dispersion root are separate tests. Cold beams use a short-window density slope and a linear initial-value prediction. There is no saturation claim.

| Family | Bank rate | Reference rate | Linear prediction | Fine gap | Time estimate |
|---|---|---|---|---|---|
| Landau | -0.151354 | -0.15132 | -0.148988 | 2.8346e-05% | 0.0028482% |
| Two-stream | 0.313648 | 0.313715 | 0.27917 | 8.0573e-07% | 0.0050081% |
| Cold beams | -0.515391 | -0.515491 | -0.515488 | 0.030878% | 0.0012846% |

The two-stream fit is window-dependent and has not reached a clean asymptotic exponential regime. Its growth rate tracks the nonlinear reference more closely than the linear prediction. The cold-beam density rate alone does not establish distribution accuracy. A linearized slope can agree while the distribution differs.
The reference itself gives median log-amplitude slopes of 0.2455 over $[8,16.0]$, 0.31371 over $[10,16.0]$, 0.22903 over $[12,16.0]$, against a linear root of 0.27917. These post-data windows show the sensitivity of the two-stream fit.
Fine gap compares a finer grid against the reference interpolant. Time estimate is the step-halving difference divided by three under second-order convergence. The checks do not bound continuum error.

## Separate field checks for space and time

Real applies a conservative finite difference stencil directly to each position and velocity line. It translates whole cells by permutation and applies the centered Lax–Wendroff polynomial to the remaining fraction, at most half a cell. Its only FFT in the evolution is for Poisson. FD8 applies exact exponentials of an eighth-order stencil through FFTs, with costs similar to spectral splitting. Spatial order uses smooth periodic fields transported in both directions at Courant number 0.4. Time order uses nonlinear Landau fields on a fixed 32 by 64 grid per pair against 1024 steps of the same method. The spatial test isolates advection and does not measure the full plasma solver’s spatial error.

| Solver | Refined | Sequence | Median field errors | Orders |
|---|---|---|---|---|
| Real | mesh | 16, 32, 64, 128 | 0.78586%, 0.004099%, 1.719e-05%, 6.8349e-08% | 7.5829, 7.8976, 7.9744 |
| Real | steps | 8, 16, 32, 64 | 0.74008%, 0.18303%, 0.045603%, 0.01136% | 2.0156, 2.0049, 2.0052 |
| FD8 | mesh | 16, 32, 64, 128 | 1.0077%, 0.0052286%, 2.1923e-05%, 8.7165e-08% | 7.5904, 7.8978, 7.9745 |
| FD8 | steps | 8, 16, 32, 64 | 0.74008%, 0.18303%, 0.045603%, 0.01136% | 2.0156, 2.0049, 2.0052 |


## Re-timed solvers on identical grids and step counts

Each method must stay within 1% on every case. All grid solvers receive exactly the same candidate triples. The linearized solvers share a velocity and step menu. Real uses a local stencil. FD8 uses FFTs. Transfer includes interpolation even when the source is finer than requested. The intervals resample cases in pairs 2,000 times with seed 20261211, repeating the search. The winning time is a minimum over the listed trials. The interval excludes uncertainty from repeated benchmarking on other machines.

The [full updated menu](COMMON-MENU.md) includes every error, stage split, native and coarse match, smallest eligible coarse grid and rejected bootstrap draw count. Each ratio uses a single job. Each plot uses a single allocation.

For each measured query the archive now includes raw reference and output values on a common sub-lattice at every time. The [raw replay](revise.py) uses only those values, bank weights and coefficients for its sample checks. Full-grid checks additionally use the job’s block sums and reference projections.

### Landau on the common menu


| Side | Job | GPU | Bank worst | Bank ms | Cheapest | Solver worst | Solver ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|
| 32 | 8491547 | NVIDIA A100 80GB PCIe | 0.26818% | 47.193 | Lin4_0_32_48 | 0.30178% | 1.9201 | 0.0407× [0.0366, 0.0418] |
| 48 | 8491547 | NVIDIA A100 80GB PCIe | 0.2755% | 45.605 | Lin4_0_48_48 | 0.30178% | 2.1861 | 0.0479× [0.0468, 0.0508] |
| 64 | 8491547 | NVIDIA A100 80GB PCIe | 0.26872% | 47.225 | Lin4_0_64_48 | 0.30178% | 3.0745 | 0.0651× [0.0638, 0.0687] |
| 80 | 8491547 | NVIDIA A100 80GB PCIe | 0.27494% | 49.255 | Lin4_0_80_48 | 0.30178% | 4.9321 | 0.1× [0.0987, 0.103] |
| 96 | 8491547 | NVIDIA A100 80GB PCIe | 0.27494% | 53.134 | Lin4_0_48_48 | 0.30178% | 8.3792 | 0.158× [0.156, 0.158] |
| 112 | 8491547 | NVIDIA A100 80GB PCIe | 0.27494% | 57.827 | Lin4_0_64_48 | 0.30178% | 14.192 | 0.245× [0.245, 0.247] |
| 128 | 8491547 | NVIDIA A100 80GB PCIe | 0.27494% | 67.44 | Lin4_0_48_48 | 0.30178% | 22.821 | 0.338× [0.337, 0.339] |
| 144 | 8491542 | NVIDIA H200 | 0.27494% | 60.113 | Lin4_0_144_48 | 0.30178% | 17.071 | 0.284× [0.282, 0.284] |
| 160 | 8491542 | NVIDIA H200 | 0.27494% | 68.284 | Lin4_0_160_48 | 0.30178% | 25.135 | 0.368× [0.363, 0.369] |


| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Real |
|---|---|---|---|---|---|---|
| 32 | 0.199× [0.188, 0.208] | 0.215× [0.207, 0.225] | 0.195× [0.186, 0.199] | 0.044× [0.0394, 0.0456] | 0.0407× [0.0366, 0.0418] | 0.222× [0.205, 0.229] |
| 48 | 0.272× [0.267, 0.276] | 0.262× [0.256, 0.271] | 0.264× [0.259, 0.27] | 0.0508× [0.0501, 0.0532] | 0.0479× [0.0468, 0.0508] | 0.264× [0.261, 0.266] |
| 64 | 0.294× [0.29, 0.3] | 0.289× [0.281, 0.297] | 0.291× [0.284, 0.294] | 0.0677× [0.0659, 0.0717] | 0.0651× [0.0638, 0.0687] | 0.288× [0.286, 0.301] |
| 80 | 0.354× [0.349, 0.362] | 0.353× [0.344, 0.36] | 0.35× [0.345, 0.355] | 0.102× [0.1, 0.105] | 0.1× [0.0987, 0.103] | 0.355× [0.348, 0.363] |
| 96 | 0.423× [0.42, 0.423] | 0.416× [0.414, 0.429] | 0.42× [0.417, 0.426] | 0.159× [0.158, 0.163] | 0.158× [0.156, 0.158] | 0.423× [0.418, 0.435] |
| 112 | 0.518× [0.514, 0.521] | 0.517× [0.511, 0.522] | 0.517× [0.51, 0.521] | 0.25× [0.248, 0.251] | 0.245× [0.245, 0.247] | 0.519× [0.515, 0.522] |
| 128 | 0.607× [0.602, 0.609] | 0.599× [0.595, 0.601] | 0.596× [0.594, 0.598] | 0.34× [0.337, 0.341] | 0.338× [0.337, 0.339] | 0.603× [0.601, 0.604] |
| 144 | 0.514× [0.513, 0.514] | 0.496× [0.494, 0.497] | 0.495× [0.491, 0.496] | 0.285× [0.282, 0.286] | 0.284× [0.284, 0.284] | 0.499× [0.497, 0.5] |
| 160 | 0.596× [0.591, 0.597] | 0.583× [0.58, 0.584] | 0.582× [0.578, 0.584] | 0.37× [0.365, 0.37] | 0.368× [0.363, 0.369] | 0.585× [0.582, 0.585] |


![Stage times and eligible solver times with worst errors](figures/rL0.png)


![Stage times and eligible solver times with worst errors](figures/rL1.png)

The linearized solver was fastest at sides 32, 48, 64, 80, 96, 112, 128, 144, 160.

### Two-stream on the common menu


| Side | Job | GPU | Bank worst | Bank ms | Cheapest | Solver worst | Solver ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|
| 32 | 8491546 | NVIDIA A100 80GB PCIe | 0.16067% | 51.774 | Real_6_40_72 | 0.82185% | 10.962 | 0.212× [0.206, 0.221] |
| 48 | 8491546 | NVIDIA A100 80GB PCIe | 0.16071% | 50.61 | Real_6_40_72 | 0.8219% | 11.47 | 0.227× [0.223, 0.239] |
| 64 | 8491546 | NVIDIA A100 80GB PCIe | 0.16071% | 51.882 | Real_6_40_72 | 0.8219% | 13.062 | 0.252× [0.242, 0.258] |
| 80 | 8491546 | NVIDIA A100 80GB PCIe | 0.16071% | 54.285 | Real_6_40_72 | 0.8219% | 16.09 | 0.296× [0.293, 0.308] |
| 96 | 8491546 | NVIDIA A100 80GB PCIe | 0.16071% | 57.748 | Real_6_40_72 | 0.8219% | 20.867 | 0.361× [0.355, 0.372] |
| 112 | 8491546 | NVIDIA A100 80GB PCIe | 0.16071% | 63.53 | Real_6_40_72 | 0.8219% | 28.468 | 0.448× [0.431, 0.456] |
| 128 | 8491546 | NVIDIA A100 80GB PCIe | 0.16071% | 72.605 | Real_6_40_72 | 0.8219% | 39.335 | 0.542× [0.532, 0.55] |
| 144 | 8491541 | NVIDIA H200 | 0.16071% | 64.768 | Real_10_32_88 | 0.92863% | 29.164 | 0.45× [0.44, 0.458] |
| 160 | 8491541 | NVIDIA H200 | 0.16071% | 73.184 | Real_10_32_88 | 0.92863% | 38.258 | 0.523× [0.518, 0.53] |


| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Real |
|---|---|---|---|---|---|---|
| 32 | 0.273× [0.224, 0.277] | 0.224× [0.219, 0.231] | 0.268× [0.22, 0.272] | — | — | 0.212× [0.206, 0.221] |
| 48 | 0.293× [0.248, 0.298] | 0.242× [0.237, 0.245] | 0.288× [0.245, 0.293] | — | — | 0.227× [0.223, 0.239] |
| 64 | 0.314× [0.264, 0.319] | 0.265× [0.261, 0.272] | 0.305× [0.26, 0.309] | — | — | 0.252× [0.242, 0.258] |
| 80 | 0.349× [0.319, 0.353] | 0.313× [0.309, 0.317] | 0.342× [0.313, 0.348] | — | — | 0.296× [0.293, 0.308] |
| 96 | 0.4× [0.379, 0.407] | 0.379× [0.372, 0.389] | 0.395× [0.373, 0.402] | — | — | 0.361× [0.355, 0.372] |
| 112 | 0.481× [0.444, 0.483] | 0.458× [0.435, 0.469] | 0.47× [0.445, 0.478] | — | — | 0.448× [0.431, 0.456] |
| 128 | 0.558× [0.548, 0.562] | 0.547× [0.543, 0.552] | 0.547× [0.542, 0.552] | — | — | 0.542× [0.532, 0.55] |
| 144 | 0.458× [0.451, 0.464] | 0.456× [0.445, 0.465] | 0.455× [0.446, 0.462] | — | — | 0.45× [0.44, 0.458] |
| 160 | 0.535× [0.53, 0.541] | 0.528× [0.524, 0.534] | 0.529× [0.524, 0.535] | — | — | 0.523× [0.518, 0.53] |


![Stage times and eligible solver times with worst errors](figures/rT0.png)


![Stage times and eligible solver times with worst errors](figures/rT1.png)

The linearized solver never won this menu.
The old two-stream FFT and FFT-stencil ranking cannot establish a stencil advantage. The two methods previously received different sources.
At side 160 the old job gave 38.9 ms for FD8_10_32_88 versus 41.1 ms for FFT_6_40_88. Here are the new times within a single job at the former stencil winner’s grid and step count. Treat Real, FFT and FD8 as tied. They share the same output transfer, about 28.7 ms each. Velocity side 32 is the menu edge. Smaller velocity grids remain untested.

| Run | Median | Worst | Total ms |
|---|---|---|---|
| FFT_10_32_88 | 0.76157% | 0.831% | 38.689 |
| Delta_10_32_88 | 0.76157% | 0.831% | 39.119 |
| FD8_10_32_88 | 0.85207% | 0.92258% | 38.642 |
| Real_10_32_88 | 0.85807% | 0.92863% | 38.258 |


### Cold beams on the common menu


| Side | Job | GPU | Bank worst | Bank ms | Cheapest | Solver worst | Solver ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|
| 32 | 8491544 | NVIDIA A100 80GB PCIe | 0.35212% | 8.35 | FFT_64_120_8 | 0.66822% | 177.67 | 21.3× [21, 21.6] |
| 48 | 8491544 | NVIDIA A100 80GB PCIe | 0.25619% | 9.466 | Delta_56_108_8 | 0.89774% | 117.16 | 12.4× [11.9, 12.6] |
| 64 | 8491544 | NVIDIA A100 80GB PCIe | 0.21592% | 12.049 | Delta_56_108_8 | 0.75913% | 123.33 | 10.2× [10.1, 10.5] |
| 80 | 8491544 | NVIDIA A100 80GB PCIe | 0.23034% | 17.27 | Delta_56_108_8 | 0.88721% | 146.14 | 8.46× [8.44, 8.51] |
| 96 | 8491544 | NVIDIA A100 80GB PCIe | 0.23825% | 27.184 | Delta_56_104_8 | 0.98947% | 164.08 | 6.04× [4.36, 6.08] |
| 112 | 8491545 | NVIDIA A100 80GB PCIe | 0.23933% | 43.636 | FFT_56_112_8 | 0.88205% | 172.84 | 3.96× [3.94, 3.97] |
| 128 | 8491545 | NVIDIA A100 80GB PCIe | 0.23937% | 67.942 | Delta_56_108_8 | 0.93852% | 237.01 | 3.49× [3.49, 3.49] |
| 144 | 8491543 | NVIDIA H200 | 0.23937% | 47.462 | Delta_56_108_8 | 0.93851% | 127.24 | 2.68× [2.67, 2.69] |
| 160 | 8491622 | NVIDIA H200 | 0.23937% | 69.086 | Delta_56_108_8 | 0.93851% | 155.25 | 2.25× [2.24, 2.26] |


| Side | Delta | FD8 | FFT | Real |
|---|---|---|---|---|
| 32 | 21.4× [21.1, 21.7] | 113× [112, 115] | 21.3× [21, 21.6] | 113× [112, 115] |
| 48 | 12.4× [11.9, 12.6] | 102× [64.9, 103] | 15.3× [14.8, 15.5] | 51.1× [49.4, 51.8] |
| 64 | 10.2× [10.1, 10.5] | 52.3× [51.5, 54] | 12.6× [12.4, 13] | 41× [40.3, 42.4] |
| 80 | 8.46× [8.44, 8.51] | 39.3× [39.1, 39.7] | 10.3× [10.2, 10.4] | 19× [19, 19.2] |
| 96 | 6.04× [4.36, 6.08] | 24.1× [23.9, 24.2] | 7.3× [7.26, 7.35] | 19× [18.9, 19.2] |
| 112 | 3.97× [3.96, 3.98] | 17.4× [17.4, 17.5] | 3.96× [3.94, 3.97] | 13.9× [13.9, 14] |
| 128 | 3.49× [3.49, 3.49] | 12× [11.9, 12] | 4.05× [4.04, 4.06] | 9.72× [9.71, 9.73] |
| 144 | 2.68× [2.67, 2.69] | 7.38× [7.36, 7.39] | 3.08× [2.77, 3.08] | 7.07× [7.05, 7.08] |
| 160 | 2.25× [2.24, 2.26] | 6.21× [6.21, 6.22] | 2.55× [2.32, 2.56] | 6.01× [6, 6.03] |


![Stage times and eligible solver times with worst errors](figures/rN0.png)


![Stage times and eligible solver times with worst errors](figures/rN1.png)


![Stage times and eligible solver times with worst errors](figures/rN2.png)


![Stage times and eligible solver times with worst errors](figures/rN3b.png)

Cold beams at two tolerances. The shared threshold allows up to 1% for each method. The stricter search also requires the solver to match or improve both the bank median and its worst error. Both limits and the winner are recomputed in each paired bootstrap draw. Errors show median / worst. Times give encode / solve / output / total in ms. Output includes interpolation for transferred solutions and reconstruction for the bank.

| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.33248% / 0.35212% | 0.2498 / 7.476 / 0.6315 / 8.35 | FFT_64_120_8 | 0.64603% / 0.66822% | 7.13 / 159.1 / 11.36 / 177.7 | 21.3× [21, 21.6] | Delta_80_120_8 | 0.28448% / 0.29262% | 11.53 / 255 / 15.46 / 282 | 33.8× [33.4, 34.3] |
| 48 | 0.24298% / 0.25619% | 0.2325 / 7.57 / 1.648 / 9.466 | Delta_56_108_8 | 0.8721% / 0.89774% | 4.657 / 99.03 / 13.47 / 117.2 | 12.4× [11.9, 12.6] | Delta_80_120_8 | 0.14735% / 0.15227% | 11.6 / 254.9 / 22.42 / 288.9 | 30.5× [29.4, 31] |
| 64 | 0.20495% / 0.21592% | 0.2391 / 7.517 / 4.252 / 12.05 | Delta_56_108_8 | 0.73892% / 0.75913% | 4.702 / 99.02 / 19.61 / 123.3 | 10.2× [10.1, 10.5] | Delta_80_120_8 | 0.14918% / 0.15161% | 11.55 / 255.1 / 30.21 / 297 | 24.6× [24.2, 25.5] |
| 80 | 0.21887% / 0.23034% | 0.224 / 7.529 / 9.484 / 17.27 | Delta_56_108_8 | 0.85503% / 0.88721% | 4.741 / 98.95 / 42.41 / 146.1 | 8.46× [8.44, 8.51] | Delta_80_120_8 | 0.12866% / 0.12905% | 11.44 / 255.2 / 34.49 / 301.1 | 17.4× [17.4, 17.6] |
| 96 | 0.22651% / 0.23825% | 0.25 / 7.622 / 19.32 / 27.18 | Delta_56_104_8 | 0.95484% / 0.98947% | 4.328 / 101.2 / 58.63 / 164.1 | 6.04× [4.36, 6.08] | Delta_80_120_8 | 0.12501% / 0.12659% | 11.5 / 255.4 / 85.95 / 353.1 | 13× [12.9, 13.1] |
| 112 | 0.22757% / 0.23933% | 0.2333 / 7.447 / 35.94 / 43.64 | FFT_56_112_8 | 0.84286% / 0.88205% | 5.083 / 111 / 56.69 / 172.8 | 3.96× [3.94, 3.97] | Delta_80_112_8 | 0.14782% / 0.15182% | 10.17 / 231.7 / 71.55 / 313.5 | 7.18× [7.17, 7.2] |
| 128 | 0.22761% / 0.23937% | 0.2107 / 7.457 / 60.3 / 67.94 | Delta_56_108_8 | 0.90195% / 0.93852% | 4.871 / 103.2 / 129 / 237 | 3.49× [3.49, 3.49] | FFT_80_128_8 | 0.071046% / 0.074082% | 13.28 / 296.6 / 110.7 / 420.7 | 6.19× [6.19, 6.2] |
| 144 | 0.22761% / 0.23937% | 0.1155 / 7.025 / 40.31 / 47.46 | Delta_56_108_8 | 0.90194% / 0.93851% | 2.468 / 42.67 / 82.07 / 127.2 | 2.68× [2.67, 2.69] | Delta_80_120_8 | 0.12181% / 0.12346% | 5.627 / 115 / 98.04 / 218.7 | 4.61× [4.6, 4.61] |
| 160 | 0.22761% / 0.23937% | 0.1045 / 7.165 / 61.8 / 69.09 | Delta_56_108_8 | 0.90194% / 0.93851% | 2.377 / 42.29 / 110.4 / 155.2 | 2.25× [2.24, 2.26] | Delta_80_120_8 | 0.12181% / 0.12346% | 5.549 / 114.4 / 130.6 / 250.5 | 3.63× [3.62, 3.63] |


#### Where the cold-beam search stops

Each column shows the nearest smaller value tested with the other two coordinates and method fixed. If that point passes, the next failing point below it is also shown where available. Errors are case maxima except for entries labeled screen, which already failed on the first case. Short marches include timed linear interpolation to the required frames. Eligibility for the stricter match also depends on the median.

| Side | Match | Winner | Smaller position | Smaller velocity | Fewer steps |
|---|---|---|---|---|---|
| 32 | Threshold | FFT_64_120_8 | — | — | 4 · 1.1512% · fails |
| 32 | Strict | Delta_80_120_8 | 64 · 0.6378% · fails | 112 · 0.58861% · fails | — |
| 48 | Threshold | Delta_56_108_8 | — | 104 · 1.0381% · fails | — |
| 48 | Strict | Delta_80_120_8 | 64 · 0.71061% · fails | 112 · 0.34212% · fails | — |
| 64 | Threshold | Delta_56_108_8 | — | 104 · 0.93856% · passes / 96 · 1.7612% · fails | — |
| 64 | Strict | Delta_80_120_8 | 64 · 0.30594% · fails | 112 · 0.31495% · fails | — |
| 80 | Threshold | Delta_56_108_8 | — | 104 · 1.0207% · fails | — |
| 80 | Strict | Delta_80_120_8 | 64 · 0.76259% · fails | 112 · 0.28058% · fails | — |
| 96 | Threshold | Delta_56_104_8 | — | 96 · 1.0729% · fails | 4 · 1.4293% · fails |
| 96 | Strict | Delta_80_120_8 | 64 · 0.82561% · fails | 112 · 0.26178% · fails | — |
| 112 | Threshold | FFT_56_112_8 | 52 · 2.4831% · fails | 108 · 1.7611% · fails | 4 · 1.4109% · fails |
| 112 | Strict | Delta_80_112_8 | 72 · 0.81025% · fails | — | — |
| 128 | Threshold | Delta_56_108_8 | — | 104 · 1.0614% · fails | — |
| 128 | Strict | FFT_80_128_8 | 64 · 0.82747% · fails | 120 · 0.39472% · fails | 4 · 1.4068% · fails |
| 144 | Threshold | Delta_56_108_8 | — | 104 · 1.0613% · fails | — |
| 144 | Strict | Delta_80_120_8 | 64 · 0.83331% · fails | 112 · 0.26603% · fails | — |
| 160 | Threshold | Delta_56_108_8 | — | 104 · 1.0613% · fails | — |
| 160 | Strict | Delta_80_120_8 | 64 · 0.83331% · fails | 112 · 0.26603% · fails | — |


### Cold beams after the finer search

The refined cold-beam menu adds a Cartesian search after inspecting the first common-grid cases. All methods see the same sources. Any candidate above 1% on the first case is already ineligible. The refinement omits those clocks and preserves their raw scores. This cannot change eligibility on the complete cohort. Its intervals condition on that screen. Every surviving candidate and the bank are timed again together.
The displayed winning intervals for both tolerances equal the min–max over all 256 ordered resamples of the 4 cases. They describe case variation only.

| Side | Job | GPU | Candidates | Screen failures | Timed |
|---|---|---|---|---|---|
| 32 | 8492068 | NVIDIA A100 80GB PCIe | 477 | 445 | 32 |
| 48 | 8492068 | NVIDIA A100 80GB PCIe | 477 | 412 | 65 |
| 64 | 8492068 | NVIDIA A100 80GB PCIe | 477 | 414 | 63 |
| 80 | 8492083 | NVIDIA A100 80GB PCIe | 477 | 410 | 67 |
| 96 | 8492083 | NVIDIA A100 80GB PCIe | 477 | 410 | 67 |
| 112 | 8492083 | NVIDIA A100 80GB PCIe | 477 | 405 | 72 |
| 128 | 8492067 | NVIDIA A100 80GB PCIe | 477 | 414 | 63 |
| 144 | 8492067 | NVIDIA A100 80GB PCIe | 477 | 404 | 73 |
| 160 | 8491840 | NVIDIA H200 | 477 | 404 | 73 |

Cold beams at two tolerances. The shared threshold allows up to 1% for each method. The stricter search also requires the solver to match or improve both the bank median and its worst error. Both limits and the winner are recomputed in each paired bootstrap draw. Errors show median / worst. Times give encode / solve / output / total in ms. Output includes interpolation for transferred solutions and reconstruction for the bank.

| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.33248% / 0.35212% | 0.1932 / 7.357 / 0.6361 / 8.123 | Delta_64_112_8 | 0.7917% / 0.80727% | 6.498 / 146.1 / 9.843 / 162.6 | 20× [19.6, 20.2] | Delta_80_120_8 | 0.28448% / 0.29262% | 11.7 / 262.6 / 15.83 / 290.1 | 35.7× [35, 36.1] |
| 48 | 0.24298% / 0.25619% | 0.2053 / 7.372 / 1.649 / 9.226 | Delta_56_108_8 | 0.8721% / 0.89774% | 4.762 / 103.2 / 13.1 / 121.1 | 13.1× [13.1, 13.2] | Delta_80_120_8 | 0.14735% / 0.15227% | 11.66 / 262.4 / 22.14 / 296.1 | 32.1× [32, 32.3] |
| 64 | 0.20495% / 0.21592% | 0.2102 / 7.31 / 4.208 / 11.7 | Delta_56_108_8 | 0.73892% / 0.75913% | 4.773 / 103.3 / 19.14 / 127.2 | 10.9× [10.8, 11] | Delta_80_120_8 | 0.14918% / 0.15161% | 11.63 / 262.5 / 29.88 / 304 | 26× [25.8, 26.3] |
| 80 | 0.21887% / 0.23034% | 0.2586 / 7.35 / 9.666 / 17.27 | Delta_56_108_8 | 0.85503% / 0.88721% | 4.802 / 103.3 / 40.81 / 149 | 8.62× [8.52, 8.66] | Delta_80_120_8 | 0.12866% / 0.12905% | 11.87 / 263.2 / 34.01 / 309.2 | 17.9× [17.7, 18] |
| 96 | 0.22651% / 0.23825% | 0.2375 / 7.473 / 19.59 / 27.29 | Delta_56_104_8 | 0.95484% / 0.98947% | 4.503 / 105.1 / 57.25 / 166.8 | 6.11× [6.09, 6.19] | Delta_80_120_8 | 0.12501% / 0.12659% | 11.82 / 263.2 / 84.39 / 359.6 | 13.2× [13.1, 13.4] |
| 112 | 0.22757% / 0.23933% | 0.2448 / 7.463 / 36.07 / 43.72 | FFT_56_112_8 | 0.84286% / 0.88205% | 5.113 / 110.9 / 56.6 / 172.6 | 3.95× [3.9, 3.96] | Delta_80_112_8 | 0.14782% / 0.15182% | 10.11 / 231.9 / 71.44 / 313.5 | 7.17× [7.09, 7.18] |
| 128 | 0.22761% / 0.23937% | 0.1696 / 7.476 / 60.03 / 67.73 | Delta_56_108_8 | 0.90195% / 0.93852% | 4.701 / 103.2 / 128.2 / 236 | 3.49× [3.47, 3.49] | FFT_80_128_8 | 0.071046% / 0.074082% | 13.08 / 296.5 / 110.2 / 419.8 | 6.2× [6.18, 6.22] |
| 144 | 0.22761% / 0.23937% | 0.1877 / 7.51 / 100.6 / 108.3 | Delta_56_108_8 | 0.90194% / 0.93851% | 4.651 / 103.1 / 220.2 / 327.9 | 3.03× [3, 3.05] | Delta_80_116_8 | 0.17441% / 0.17552% | 10.94 / 270.5 / 262.7 / 544.1 | 5.03× [4.98, 5.05] |
| 160 | 0.22761% / 0.23937% | 0.1315 / 7.32 / 61.84 / 69.3 | Delta_56_108_8 | 0.90194% / 0.93851% | 2.514 / 42.7 / 110.9 / 156.1 | 2.25× [2.23, 2.26] | Delta_80_116_8 | 0.17441% / 0.17552% | 5.449 / 117.7 / 128.5 / 251.5 | 3.63× [3.61, 3.63] |


| Side | Delta | FD8 | FFT | Real |
|---|---|---|---|---|
| 32 | 20× [19.6, 20.2] | 120× [117, 121] | 22.6× [22.2, 22.8] | 116× [114, 118] |
| 48 | 13.1× [13.1, 13.2] | 107× [107, 108] | 15.9× [15.8, 16] | 52.3× [52, 52.7] |
| 64 | 10.9× [10.8, 11] | 55× [54.5, 55.7] | 13.2× [13.1, 13.3] | 42.1× [41.7, 42.7] |
| 80 | 8.62× [8.52, 8.66] | 40.1× [39.6, 40.2] | 10.4× [10.3, 10.4] | 19.3× [19, 19.3] |
| 96 | 6.11× [6.09, 6.19] | 24.5× [24.3, 24.8] | 7.35× [7.3, 7.46] | 18.9× [18.8, 19.2] |
| 112 | 3.96× [3.91, 3.97] | 17.4× [17.2, 17.4] | 3.95× [3.9, 3.96] | 13.9× [13.8, 14] |
| 128 | 3.49× [3.47, 3.49] | 12× [11.9, 12] | 3.53× [3.52, 3.54] | 9.72× [9.67, 9.79] |
| 144 | 3.03× [3, 3.05] | 7.45× [7.37, 7.48] | 3.44× [3.13, 3.46] | 6.05× [5.99, 6.08] |
| 160 | 2.25× [2.23, 2.26] | 6.22× [6.19, 6.24] | 2.55× [2.31, 2.56] | 5.98× [5.98, 5.99] |


#### Where the cold-beam search stops

Each column shows the nearest smaller value tested with the other two coordinates and method fixed. If that point passes, the next failing point below it is also shown where available. Errors are case maxima except for entries labeled screen, which already failed on the first case. Short marches include timed linear interpolation to the required frames. Eligibility for the stricter match also depends on the median.

| Side | Match | Winner | Smaller position | Smaller velocity | Fewer steps |
|---|---|---|---|---|---|
| 32 | Threshold | Delta_64_112_8 | 60 · 1.272% · screen | 108 · 1.013% · screen | 4 · 1.1048% · screen |
| 32 | Strict | Delta_80_120_8 | 76 · 0.54654% · fails | 116 · 0.39897% · fails | 4 · 1.1003% · screen |
| 48 | Threshold | Delta_56_108_8 | 52 · 4.3537% · screen | 104 · 1.0381% · screen | 4 · 1.3105% · screen |
| 48 | Strict | Delta_80_120_8 | 76 · 0.32655% · fails | 116 · 0.22005% · passes / 112 · 0.34212% · fails | 4 · 1.302% · screen |
| 64 | Threshold | Delta_56_108_8 | 52 · 2.9563% · screen | 104 · 0.93856% · passes / 96 · 1.7591% · screen | 4 · 1.4302% · screen |
| 64 | Strict | Delta_80_120_8 | 76 · 0.27729% · fails | 116 · 0.21259% · fails | 4 · 1.4161% · screen |
| 80 | Threshold | Delta_56_108_8 | 52 · 2.5647% · screen | 104 · 1.0174% · screen | 4 · 1.4189% · screen |
| 80 | Strict | Delta_80_120_8 | 76 · 0.33219% · fails | 116 · 0.18667% · passes / 112 · 0.28058% · fails | 4 · 1.4095% · screen |
| 96 | Threshold | Delta_56_104_8 | 52 · 2.5254% · screen | 96 · 1.0673% · screen | 4 · 1.423% · screen |
| 96 | Strict | Delta_80_120_8 | 76 · 0.34908% · fails | 116 · 0.1774% · passes / 112 · 0.26178% · fails | 4 · 1.4021% · screen |
| 112 | Threshold | FFT_56_112_8 | 52 · 2.4799% · screen | 108 · 1.6197% · screen | 4 · 1.4049% · screen |
| 112 | Strict | Delta_80_112_8 | 76 · 0.36192% · fails | 108 · 0.29592% · fails | 4 · 1.401% · screen |
| 128 | Threshold | Delta_56_108_8 | 52 · 2.5003% · screen | 104 · 1.057% · screen | 4 · 1.4142% · screen |
| 128 | Strict | FFT_80_128_8 | 76 · 0.33691% · fails | 120 · 0.39472% · fails | 4 · 1.4008% · screen |
| 144 | Threshold | Delta_56_108_8 | 52 · 2.5003% · screen | 104 · 1.057% · screen | 4 · 1.4141% · screen |
| 144 | Strict | Delta_80_116_8 | 76 · 0.37259% · fails | 112 · 0.26603% · fails | 4 · 1.4028% · screen |
| 160 | Threshold | Delta_56_108_8 | 52 · 2.5003% · screen | 104 · 1.057% · screen | 4 · 1.4141% · screen |
| 160 | Strict | Delta_80_116_8 | 76 · 0.37259% · fails | 112 · 0.26603% · fails | 4 · 1.4028% · screen |

Of 18 refined selections across both matching rules, 18 have a failing smaller candidate in every coordinate with the other two fixed. Only 14 of 18 have a failing nearest smaller neighbor on every axis. The optimum over all possible grids and integrators is unknown.

![Refined menu stage times and errors](figures/uN0.png)


![Refined menu stage times and errors](figures/uN1.png)


![Refined menu stage times and errors](figures/uN2.png)


![Refined menu stage times and errors](figures/uN3.png)

The raw checks rescore a fixed sub-lattice without any reference projections. Sparse samples can miss errors elsewhere. The full grid remains the qualification metric.

| Run | Sides | Worst raw sample error | Rejected swaps | Rejected shifts |
|---|---|---|---|---|
| rL0 | 7 | 0.25672% | 28 | 28 |
| rL1 | 2 | 0.25672% | 8 | 8 |
| rN0 | 5 | 0.46166% | 20 | 20 |
| rN1 | 2 | 0.46166% | 8 | 8 |
| rN2 | 1 | 0.46166% | 4 | 4 |
| rN3b | 1 | 0.46166% | 4 | 4 |
| rT0 | 7 | 0.16312% | 28 | 28 |
| rT1 | 2 | 0.16312% | 8 | 8 |
| uN0 | 3 | 0.46166% | 12 | 12 |
| uN1 | 3 | 0.46166% | 12 | 12 |
| uN2 | 2 | 0.46166% | 8 | 8 |
| uN3 | 1 | 0.46166% | 4 | 4 |


The [historical tables](HISTORY.md) preserve the earlier unequal menus and the original additive-wave study. They are superseded by the new comparisons.

### How matching and output size change the old cold-beam comparison

Cold beams at two tolerances. The shared threshold allows up to 1% for each method. The stricter search also requires the solver to match or improve both the bank median and its worst error. Both limits and the winner are recomputed in each paired bootstrap draw. Errors show median / worst. Times give encode / solve / output / total in ms. Output includes interpolation for transferred solutions and reconstruction for the bank.

| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.33248% / 0.35212% | 0.1025 / 7.069 / 0.3148 / 7.487 | FFT_64_120_8 | 0.64603% / 0.66822% | 3.629 / 72.03 / 4.476 / 80.09 | 10.7× [10.7, 10.9] | FFT_80_128_8 | 0.18662% / 0.20151% | 6.208 / 129.1 / 7.003 / 142.3 | 19× [18.9, 19.3] |
| 48 | 0.24298% / 0.25619% | 0.1088 / 7.081 / 0.7851 / 7.976 | Delta_56_112_8 | 0.77532% / 0.80501% | 2.458 / 46.15 / 5.247 / 53.83 | 6.75× [6.71, 6.87] | FFT_80_128_8 | 0.11793% / 0.12344% | 6.206 / 129.2 / 9.345 / 144.6 | 18.1× [18, 18.5] |
| 64 | 0.20495% / 0.21592% | 0.1022 / 7.101 / 1.828 / 9.026 | Delta_56_112_8 | 0.64441% / 0.66784% | 2.419 / 46.12 / 7.57 / 56.1 | 6.22× [6.15, 6.26] | FFT_80_128_8 | 0.085783% / 0.09038% | 6.128 / 129.1 / 12.25 / 147.5 | 16.3× [16.2, 16.5] |
| 80 | 0.21887% / 0.23034% | 0.1035 / 7.049 / 3.993 / 11.11 | Delta_56_112_8 | 0.78859% / 0.82333% | 2.47 / 46.13 / 15.16 / 63.73 | 5.74× [5.7, 5.8] | FFT_80_128_8 | 0.10771% / 0.11316% | 6.208 / 129.1 / 12.6 / 147.8 | 13.3× [13.2, 13.5] |
| 96 | 0.22651% / 0.23825% | 0.1052 / 7.103 / 7.834 / 15.06 | Delta_56_112_8 | 0.83675% / 0.87552% | 2.461 / 46.15 / 22.24 / 70.85 | 4.7× [4.62, 4.74] | FFT_80_128_8 | 0.10669% / 0.11206% | 6.203 / 129.1 / 30.13 / 165.4 | 11× [10.8, 11.1] |
| 112 | 0.22757% / 0.23933% | 0.1023 / 7.12 / 14.26 / 21.44 | FFT_56_112_8 | 0.84286% / 0.88205% | 2.45 / 46.07 / 25.24 / 73.73 | 3.44× [3.42, 3.44] | FFT_80_128_8 | 0.109% / 0.11449% | 6.217 / 129.1 / 41.72 / 177 | 8.26× [8.22, 8.26] |
| 128 | 0.22761% / 0.23937% | 0.1083 / 7.087 / 24.42 / 31.61 | Delta_56_112_8 | 0.8443% / 0.88339% | 2.456 / 46.13 / 46.67 / 95.32 | 3.02× [2.99, 3.03] | FFT_80_128_8 | 0.071046% / 0.074082% | 6.194 / 129.1 / 45.71 / 181 | 5.73× [5.68, 5.75] |
| 144 | 0.22761% / 0.23937% | 0.1066 / 7.06 / 39.54 / 46.71 | Delta_56_112_8 | 0.84429% / 0.88338% | 2.455 / 46.16 / 82.96 / 131.6 | 2.82× [2.78, 2.84] | FFT_80_128_8 | 0.10897% / 0.11447% | 6.205 / 129.2 / 101.7 / 237.1 | 5.08× [5.03, 5.1] |
| 160 | 0.22761% / 0.23937% | 0.1003 / 7.055 / 60.58 / 67.73 | Delta_56_112_8 | 0.84429% / 0.88338% | 2.45 / 46.15 / 111 / 159.9 | 2.36× [2.34, 2.37] | FFT_80_128_8 | 0.10639% / 0.11175% | 6.218 / 129.2 / 133.7 / 269.1 | 3.97× [3.95, 3.99] |

The earlier [large-grid study](../vlasov4d-large/REPORT.md) reported 7.38× at 112 position and 128 velocity points per axis. It required the solver to match the bank’s 0.22103% median and 0.23245% worst error. Here the original equal-side menu at 112 gave 8.26× [8.22, 8.26] under that stricter rule. The output shapes, cohorts and candidate lists differ. Much of the gap at small sides disappears as the cost of writing the fields grows. The old threshold winner sat at the cheap edge of the search.
In that single historical allocation the threshold ratio was 10.7× at 32, 3.44× at 112, 2.36× at 160. At side 160, the solver spent 46.15 ms marching and 111 ms interpolating. The bank spent 7.055 ms marching and 60.58 ms decoding. The updated panels use separate allocations and must not be compared by absolute elapsed time across jobs.

## Dimension study with oblique waves

For $p$ position and $p$ velocity directions, the initial perturbation is $F\sum_j a_j\cos(q_j\cdot z+\phi_j)$. The first wave vector has all entries equal to one. Each subsequent vector reverses one distinct component. The waves have different phases and amplitudes. Every wave involves all coordinates. Each has the same physical wave number within a case.
The fully nonlinear reference includes interactions through $T=3.0$. Each bank learns from its dimension’s own fields. A neural network supplies velocity features. A singular value decomposition orders combinations of those features across the driven position modes. The model omits secondary harmonics. This is a short, small-amplitude regime where linearization is competitive. The number of waves also increases with dimension.
The weak equations integrate position analytically. The velocity nodes form a shifted tensor grid used offline. Moment counts include separate sine and cosine tests. The online solve advances a coefficient vector using preassembled matrices. The output still writes the full grid.

| Dimensions | Waves | Width | Rule side | Nodes | Moments | Development worst | Scored | Rejected |
|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 10 | 14 | 14 | 28 | 0.39579% | 54 | 0 |
| 4 | 2 | 20 | 12 | 144 | 576 | 0.72612% | 121 | 0 |
| 6 | 3 | 28 | 12 | 1728 | 10368 | 0.85732% | 173 | 0 |


| Dimensions | Cases | Snapshots | Full values | MB | Projected values | Codes | Generate s | Fit s | Search s |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 16 | 272 | 39,168 | 0.3133 | 13,056 | 6,528 | 2.007 | 6.509 | 2.494 |
| 4 | 16 | 272 | 5,640,192 | 45.12 | 626,688 | 156,672 | 2.324 | 0.8182 | 3.457 |
| 6 | 16 | 272 | 812,187,648 | 6498 | 22,560,768 | 2,820,096 | 8.339 | 1.591 | 7.599 |


Job 8491591 on NVIDIA A100-PCIE-40GB generated training snapshots from side 6 in position and 24 in velocity with 128 steps. MB counts uncompressed double-precision values. Projected values retain the driven waves. Codes count the resulting feature coordinates. Timings are elapsed seconds, including compilation where needed. Later dimensions can reuse compiled feature fitting. Search covers assembly and scoring after the development references are ready.
The first passing width and then smallest passing rule were chosen on 4 development cases per dimension. The search considered even widths and rule sides [6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48]. It stopped at the first joint pass. The [archived sweep](checks/obfit.json) records every evaluated combination and the first pass at each output side. A rejected trial fails the numerical gate.
The first passing choice stayed fixed as output side increased from 12 to 24 in every dimension. The velocity node counts were 14, 144, 1,728. The rule is independent of output side here. The node count rose sharply with dimension under tensor quadrature. Sparse alternatives were not tested.

### Sealed oblique cases

Job 8491817 on NVIDIA A100 80GB PCIe returned 4 complete fields on each query. Both solver menus and bank choices were frozen before evaluation. Each reported solver cost is the cheapest passing measurement in the fixed menu on this cohort.
The linearized solver evolves each oblique amplitude on the entire velocity tensor. It does not use the Cartesian marginal extension. The bank and the linearized solver both exploit a restricted spectrum. This excludes a claim about arbitrary high-dimensional distributions.

| Dimensions | Fine gap | Time estimate | Bank worst | Gate |
|---|---|---|---|---|
| 2 | 0.0017391% | 0.0018103% | 0.40592% | pass |
| 4 | 0.00024177% | 0.0017736% | 0.73078% | pass |
| 6 | 0.00011873% | 0.0017608% | 1.6631% | miss |


| Dimensions | Side | Median | Worst | Encode ms | Solve ms | Decode ms | Total ms | Best solver | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 12 | 0.36815% | 0.40592% | 0.05808 | 1.388 | 0.1316 | 1.586 | Lin4_0_24_8 | 0.37897% | 0.9875 | 0.623× [0.473, 0.701] |
| 2 | 16 | 0.38723% | 0.39964% | 0.05925 | 1.425 | 0.1374 | 1.627 | Lin4_0_24_8 | 0.37727% | 1.022 | 0.628× [0.569, 0.684] |
| 2 | 24 | 0.38733% | 0.39996% | 0.07776 | 1.52 | 0.1417 | 1.739 | Lin4_0_24_8 | 0.37725% | 1.015 | 0.584× [0.556, 0.654] |
| 4 | 12 | 0.71352% | 0.72946% | 0.06063 | 1.494 | 0.1591 | 1.709 | Lin4_0_24_8 | 0.35865% | 1.082 | 0.633× [0.559, 0.666] |
| 4 | 16 | 0.71558% | 0.73078% | 0.05905 | 1.411 | 0.1595 | 1.645 | Lin4_0_24_8 | 0.35851% | 1.044 | 0.635× [0.601, 0.668] |
| 4 | 24 | 0.71556% | 0.73075% | 0.0563 | 1.438 | 0.165 | 1.669 | Lin4_0_24_8 | 0.3585% | 1.068 | 0.64× [0.581, 0.702] |
| 6 | 12 | 0.8276% | 1.6603% | 0.06049 | 1.49 | 0.4189 | 1.96 | Lin4_0_12_8 | 0.94326% | 1.264 | — |
| 6 | 16 | 0.82903% | 1.6631% | 0.06106 | 1.455 | 1.441 | 2.951 | Lin4_0_16_8 | 0.35781% | 2.389 | — |
| 6 | 24 | 0.82902% | 1.6631% | 0.06248 | 1.536 | 14.99 | 16.52 | Lin4_0_16_8 | 0.77029% | 15.95 | — |

At the largest output, the first diagnostic discards only undriven spatial harmonics. The second chooses the best coefficients in the trained space separately at every time, using the reference projections. Both are lower bounds on the measured bank error.

| Dimensions | Side | Omitted harmonics | Best in span | Measured worst |
|---|---|---|---|---|
| 2 | 24 | 0.12833% | 0.18433% | 0.39996% |
| 4 | 24 | 0.095497% | 0.24207% | 0.73075% |
| 6 | 24 | 0.10481% | 1.6415% | 1.6631% |

Lin4 was the fastest grid or linear comparator at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
At side 24 in 6 dimensions, even fitting every snapshot separately in the frozen space leaves 1.6415% error in the worst case. A more accurate time stepper alone cannot reach the target.
The bank failed qualification in 6 dimensions. Worst held-out error was 1.6631%. Solver times remain visible. There is no matched ratio on failed panels.
The bank never beat the fastest eligible comparator.
A linearized solver beat the bank at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24.
The figures align each point with its worst error below the axis. A dash means there was no qualifying solver. The bank is shown even when it misses. The time scale is logarithmic above a short linear interval at zero.
Each solver entry gives the cheapest passing time in milliseconds and its worst error.

| Dimensions | Side | FFT | Delta | FD8 | Real | Lin2 | Lin4 |
|---|---|---|---|---|---|---|---|
| 2 | 12 | 1.975 / 0.4624% | 1.947 / 0.47357% | 1.937 / 0.43238% | 1.558 / 0.44762% | 1.175 / 0.48229% | 0.9875 / 0.37897% |
| 2 | 16 | 1.824 / 0.46539% | 1.909 / 0.46579% | 2.006 / 0.46385% | 1.503 / 0.47882% | 1.175 / 0.48276% | 1.022 / 0.37727% |
| 2 | 24 | 1.907 / 0.46581% | 2.016 / 0.46581% | 1.95 / 0.46261% | 1.468 / 0.50569% | 1.167 / 0.48321% | 1.015 / 0.37725% |
| 4 | 12 | 2.815 / 0.99334% | 2.843 / 0.46342% | 3.042 / 0.3509% | 2.045 / 0.39507% | 1.187 / 0.46606% | 1.082 / 0.35865% |
| 4 | 16 | 2.885 / 0.46371% | 2.917 / 0.46432% | 3.011 / 0.35404% | 2.088 / 0.44621% | 1.112 / 0.46568% | 1.044 / 0.35851% |
| 4 | 24 | 3.027 / 0.45636% | 3.08 / 0.45636% | 2.993 / 0.35436% | 2.103 / 0.4458% | 1.231 / 0.46627% | 1.068 / 0.3585% |
| 6 | 12 | 4.354 / 0.94232% | 4.474 / 0.46305% | 24.13 / 0.34985% | 19.92 / 0.39369% | 1.516 / 0.46409% | 1.264 / 0.94326% |
| 6 | 16 | 6.885 / 0.46303% | 6.95 / 0.46344% | 28.74 / 0.35317% | 24.29 / 0.39418% | 2.488 / 0.46385% | 2.389 / 0.35781% |
| 6 | 24 | 46.46 / 0.45307% | 31.01 / 0.82078% | 46.45 / 0.35349% | 41.94 / 0.39438% | 16.12 / 0.82271% | 15.95 / 0.77029% |


![Time against dimension with case-maximum errors](figures/obtest-dimension.png)

![Time against side with case-maximum errors](figures/obtest-side.png)

**2 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Real |
|---|---|---|---|---|---|---|
| 12 | 1.23× [0.907, 1.27] | 1.22× [0.937, 1.32] | 1.25× [0.976, 1.32] | 0.741× [0.553, 0.847] | 0.623× [0.473, 0.701] | 0.982× [0.772, 1.01] |
| 16 | 1.17× [1, 1.25] | 1.23× [1.07, 1.28] | 1.12× [0.968, 1.22] | 0.722× [0.661, 0.745] | 0.628× [0.569, 0.684] | 0.924× [0.876, 1] |
| 24 | 1.16× [1.05, 1.36] | 1.12× [1, 1.26] | 1.1× [0.96, 1.26] | 0.671× [0.556, 0.774] | 0.584× [0.582, 0.654] | 0.844× [0.743, 0.995] |


**4 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Real |
|---|---|---|---|---|---|---|
| 12 | 1.66× [1.63, 1.7] | 1.78× [1.7, 1.88] | 1.65× [1.61, 1.69] | 0.694× [0.653, 0.737] | 0.633× [0.559, 0.666] | 1.2× [1.18, 1.27] |
| 16 | 1.77× [1.71, 1.85] | 1.83× [1.79, 1.95] | 1.75× [1.67, 1.8] | 0.676× [0.652, 0.706] | 0.635× [0.601, 0.699] | 1.27× [1.23, 1.36] |
| 24 | 1.85× [1.78, 1.93] | 1.79× [1.74, 1.83] | 1.81× [1.76, 1.89] | 0.738× [0.693, 0.79] | 0.64× [0.581, 0.702] | 1.26× [1.25, 1.28] |


**6 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Real |
|---|---|---|---|---|---|---|
| 12 | — | — | — | — | — | — |
| 16 | — | — | — | — | — | — |
| 24 | — | — | — | — | — | — |


| Dimensions | Solve | Decode | Bank total | FFT total | Real total | Lin2 total | Lin4 total |
|---|---|---|---|---|---|---|---|
| 2 | 0.133 | 0.105 | 0.135 | -0.0394 | -0.0836 | -0.0115 | 0.0367 |
| 4 | -0.0493 | 0.0541 | -0.0301 | 0.106 | 0.0388 | 0.0659 | -0.0129 |
| 6 | — | — | — | — | — | — | — |

Slopes fit log time against log output side over passing measurements at all sizes. The grid solver can switch source and step count. These slopes describe complete requests and cannot establish asymptotic complexity. A dash denotes incomplete coverage.

#### Does the solve scale like the number of output values?

The table holds the request side $N$ fixed within each row. Entries for native solvers give the solve stage in milliseconds, the step count and the worst error. Each uses the cheapest complete passing native query. The bank uses its frozen development choice.

| Dimensions | Side | Values per frame | Bank solve ms | Bank decode ms | Bank worst | Native FFT | Native Real |
|---|---|---|---|---|---|---|---|
| 2 | 12 | 144 | 1.3882 | 0.13163 | 0.40592% | — | — |
| 2 | 16 | 256 | 1.4249 | 0.13736 | 0.39964% | 1.3704 / 16 / 0.46539% | — |
| 2 | 24 | 576 | 1.52 | 0.14172 | 0.39996% | 1.48 / 16 / 0.46581% | 1.0436 / 16 / 0.50569% |
| 4 | 12 | 20,736 | 1.4945 | 0.15915 | 0.72946% | 2.429 / 16 / 0.99% | — |
| 4 | 16 | 65,536 | 1.4106 | 0.15952 | 0.73078% | 2.4949 / 16 / 0.45576% | — |
| 4 | 24 | 331,776 | 1.4376 | 0.16499 | 0.73075% | 3.3302 / 16 / 0.45636% | 3.3725 / 16 / 0.47302% |
| 6 | 12 | 2,985,984 | 1.4895 | 0.4189 | 1.6603% | 19.148 / 16 / 0.93742% | — |
| 6 | 16 | 16,777,216 | 1.4547 | 1.4409 | 1.6631% | 89.383 / 16 / 0.45266% | — |
| 6 | 24 | 191,102,976 | 1.5363 | 14.986 | 1.6631% | 986.06 / 16 / 0.45307% | 1820.8 / 16 / 0.46192% |

At 6 dimensions, going from side 12 to 24 multiplies the output size by 64. The bank solve changes from 1.49 to 1.536 ms, decode from 0.4189 to 14.99 ms, and total from 1.96 to 16.52 ms. These bank times miss the accuracy gate.
This reducible family cannot test the proposed $N$ versus $N^D$ cost law. At fixed physics and tolerance, output side, velocity quadrature and solver resolution are distinct choices. Returning dense fields alone requires $N^D$ values per frame. A solver can also evolve a smaller grid and transfer the answer. Neither reduced evolution nor those transfers imply a dimension-independent total cost.

### Post-data replication with a larger development cohort

The first oblique study had only 4 development cases per dimension. After seeing a held-out miss, we kept all original results and registered a separate search on 64 fresh development cases per dimension. It uses the same training data, networks, ordered basis and candidate menus. The original test cases stay outside selection. The new test uses independent seeds. This replication was motivated by the earlier failure.

| Dimensions | Width | Rule side | Nodes | Development worst | Scored | Reference s | Search s |
|---|---|---|---|---|---|---|---|
| 2 | 10 | 14 | 14 | 0.44856% | 54 | 6.482 | 8.085 |
| 4 | 20 | 12 | 144 | 0.73161% | 121 | 10.6 | 17.24 |
| 6 | 30 | 12 | 1728 | 0.50508% | 186 | 37.41 | 63.25 |

In 2 dimensions the first passes by side, written as side → width / nodes, were 12 → 10 / 14, 16 → 10 / 14, 24 → 10 / 14.
In 4 dimensions the first passes by side, written as side → width / nodes, were 12 → 20 / 144, 16 → 20 / 144, 24 → 20 / 144.
In 6 dimensions the first passes by side, written as side → width / nodes, were 12 → 30 / 1,728, 16 → 30 / 1,728, 24 → 30 / 1,728.

### Fresh oblique cases after the larger development search

Job 8492340 on NVIDIA A100 80GB PCIe returned 4 complete fields on each query. Both solver menus and bank choices were frozen before evaluation. Each reported solver cost is the cheapest passing measurement in the fixed menu on this cohort.
The linearized solver evolves each oblique amplitude on the entire velocity tensor. It does not use the Cartesian marginal extension. The bank and the linearized solver both exploit a restricted spectrum. This excludes a claim about arbitrary high-dimensional distributions.

| Dimensions | Fine gap | Time estimate | Bank worst | Gate |
|---|---|---|---|---|
| 2 | 0.001501% | 0.0018108% | 0.39882% | pass |
| 4 | 0.00023559% | 0.0017998% | 0.72371% | pass |
| 6 | 0.00011389% | 0.0017939% | 0.48786% | pass |


| Dimensions | Side | Median | Worst | Encode ms | Solve ms | Decode ms | Total ms | Best solver | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 12 | 0.3704% | 0.38409% | 0.08881 | 1.695 | 0.1653 | 1.955 | Lin4_0_24_8 | 0.38254% | 1.265 | 0.647× [0.616, 0.715] |
| 2 | 16 | 0.3815% | 0.39857% | 0.08847 | 1.634 | 0.1683 | 1.89 | Lin4_0_16_8 | 0.38149% | 1.166 | 0.617× [0.426, 0.657] |
| 2 | 24 | 0.38155% | 0.39882% | 0.0884 | 1.657 | 0.1585 | 1.904 | Lin4_0_24_8 | 0.38041% | 1.186 | 0.623× [0.579, 0.66] |
| 4 | 12 | 0.709% | 0.72137% | 0.09127 | 1.625 | 0.2009 | 1.923 | Lin4_0_24_8 | 0.36992% | 1.338 | 0.696× [0.621, 0.722] |
| 4 | 16 | 0.71079% | 0.72371% | 0.08955 | 1.683 | 0.1744 | 1.962 | Lin4_0_16_8 | 0.37067% | 1.295 | 0.66× [0.632, 0.713] |
| 4 | 24 | 0.71077% | 0.7237% | 0.0936 | 1.659 | 0.1913 | 1.942 | Lin4_0_24_8 | 0.36956% | 1.306 | 0.673× [0.643, 0.687] |
| 6 | 12 | 0.45642% | 0.48694% | 0.08459 | 1.531 | 0.43 | 2.048 | Lin4_0_24_8 | 0.36105% | 1.45 | 0.708× [0.639, 0.733] |
| 6 | 16 | 0.45731% | 0.48786% | 0.08732 | 1.653 | 1.497 | 3.24 | Lin4_0_16_8 | 0.362% | 2.556 | 0.789× [0.739, 0.861] |
| 6 | 24 | 0.4573% | 0.48786% | 0.08632 | 1.554 | 15.49 | 17.15 | Lin4_0_16_8 | 0.77085% | 16.64 | 0.97× [0.963, 0.972] |

At the largest output, the first diagnostic discards only undriven spatial harmonics. The second chooses the best coefficients in the trained space separately at every time, using the reference projections. Both are lower bounds on the measured bank error.

| Dimensions | Side | Omitted harmonics | Best in span | Measured worst |
|---|---|---|---|---|
| 2 | 24 | 0.13703% | 0.15248% | 0.39882% |
| 4 | 24 | 0.11216% | 0.16247% | 0.7237% |
| 6 | 24 | 0.095645% | 0.2487% | 0.48786% |

Lin4 was the fastest grid or linear comparator at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
The bank never beat the fastest eligible comparator.
A linearized solver beat the bank at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
The figures align each point with its worst error below the axis. A dash means there was no qualifying solver. The bank is shown even when it misses. The time scale is logarithmic above a short linear interval at zero.
Each solver entry gives the cheapest passing time in milliseconds and its worst error.

| Dimensions | Side | FFT | Delta | FD8 | Real | Lin2 | Lin4 |
|---|---|---|---|---|---|---|---|
| 2 | 12 | 2.238 / 0.46254% | 2.213 / 0.46662% | 2.188 / 0.35428% | 1.825 / 0.39911% | 1.338 / 0.48514% | 1.265 / 0.38254% |
| 2 | 16 | 2.05 / 0.46553% | 2.163 / 0.46616% | 2.183 / 0.46397% | 1.737 / 0.40019% | 1.29 / 0.48528% | 1.166 / 0.38149% |
| 2 | 24 | 2.097 / 0.46594% | 2.262 / 0.46595% | 2.173 / 0.50583% | 1.762 / 0.50583% | 1.229 / 0.48573% | 1.186 / 0.38041% |
| 4 | 12 | 3.231 / 0.46248% | 3.194 / 0.47333% | 3.242 / 0.35285% | 2.222 / 0.39778% | 1.387 / 0.47649% | 1.338 / 0.36992% |
| 4 | 16 | 3.187 / 0.47322% | 3.115 / 0.47383% | 3.235 / 0.35598% | 2.317 / 0.3984% | 1.37 / 0.47654% | 1.295 / 0.37067% |
| 4 | 24 | 3.27 / 0.46312% | 3.378 / 0.46312% | 3.287 / 0.35631% | 2.275 / 0.39862% | 1.421 / 0.47654% | 1.306 / 0.36956% |
| 6 | 12 | 4.404 / 0.95666% | 4.651 / 0.46863% | 24.97 / 0.35216% | 19.91 / 0.39709% | 1.627 / 0.95702% | 1.45 / 0.36105% |
| 6 | 16 | 7.151 / 0.46866% | 7.145 / 0.46906% | 29.83 / 0.35547% | 24.8 / 0.39757% | 2.629 / 0.46966% | 2.556 / 0.362% |
| 6 | 24 | 47.9 / 0.46158% | 32.2 / 0.82163% | 47.83 / 0.35579% | 42.95 / 0.39778% | 16.75 / 0.82315% | 16.64 / 0.77085% |


![Time against dimension with case-maximum errors](figures/moretest-dimension.png)

![Time against side with case-maximum errors](figures/moretest-side.png)

**2 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Real |
|---|---|---|---|---|---|---|
| 12 | 1.13× [1.07, 1.16] | 1.12× [1.08, 1.16] | 1.14× [1.1, 1.28] | 0.684× [0.657, 0.715] | 0.647× [0.616, 0.728] | 0.934× [0.884, 1.04] |
| 16 | 1.14× [1.06, 1.18] | 1.16× [1.01, 1.21] | 1.08× [0.91, 1.13] | 0.683× [0.525, 0.708] | 0.617× [0.426, 0.657] | 0.919× [0.773, 1.01] |
| 24 | 1.19× [1.07, 1.2] | 1.14× [1.08, 1.16] | 1.1× [0.977, 1.16] | 0.645× [0.587, 0.766] | 0.623× [0.579, 0.66] | 0.926× [0.819, 0.937] |


**4 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Real |
|---|---|---|---|---|---|---|
| 12 | 1.66× [1.58, 1.68] | 1.69× [1.58, 1.73] | 1.68× [1.47, 1.71] | 0.721× [0.685, 0.775] | 0.696× [0.621, 0.722] | 1.16× [1.12, 1.21] |
| 16 | 1.59× [1.56, 1.7] | 1.65× [1.61, 1.75] | 1.62× [1.55, 1.71] | 0.698× [0.632, 0.746] | 0.66× [0.633, 0.713] | 1.18× [1.12, 1.29] |
| 24 | 1.74× [1.72, 1.77] | 1.69× [1.42, 1.75] | 1.68× [1.45, 1.73] | 0.732× [0.722, 0.774] | 0.673× [0.643, 0.687] | 1.17× [1.12, 1.2] |


**6 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Real |
|---|---|---|---|---|---|---|
| 12 | 2.27× [2.15, 2.59] | 12.2× [11.6, 13.8] | 2.15× [1.99, 2.46] | 0.795× [0.729, 0.92] | 0.708× [0.639, 0.733] | 9.72× [9.38, 10.9] |
| 16 | 2.21× [2.1, 2.37] | 9.21× [9.12, 9.91] | 2.21× [2.18, 2.43] | 0.811× [0.793, 0.861] | 0.789× [0.739, 0.905] | 7.65× [7.6, 8.34] |
| 24 | 1.88× [1.86, 1.89] | 2.79× [2.75, 2.81] | 2.79× [2.76, 2.81] | 0.977× [0.966, 0.985] | 0.97× [0.963, 0.974] | 2.5× [2.46, 2.52] |


| Dimensions | Solve | Decode | Bank total | FFT total | Real total | Lin2 total | Lin4 total |
|---|---|---|---|---|---|---|---|
| 2 | -0.0286 | -0.066 | -0.0346 | -0.0843 | -0.0448 | -0.122 | -0.0832 |
| 4 | 0.0256 | -0.0516 | 0.0112 | 0.0204 | 0.0292 | 0.0392 | -0.0312 |
| 6 | 0.0101 | 5.21 | 3.13 | 3.53 | 1.13 | 3.44 | 3.59 |

Slopes fit log time against log output side over passing measurements at all sizes. The grid solver can switch source and step count. These slopes describe complete requests and cannot establish asymptotic complexity. A dash denotes incomplete coverage.

#### Does the solve scale like the number of output values?

The table holds the request side $N$ fixed within each row. Entries for native solvers give the solve stage in milliseconds, the step count and the worst error. Each uses the cheapest complete passing native query. The bank uses its frozen development choice.

| Dimensions | Side | Values per frame | Bank solve ms | Bank decode ms | Bank worst | Native FFT | Native Real |
|---|---|---|---|---|---|---|---|
| 2 | 12 | 144 | 1.6953 | 0.16528 | 0.38409% | — | — |
| 2 | 16 | 256 | 1.6342 | 0.16828 | 0.39857% | 1.4036 / 16 / 0.46553% | — |
| 2 | 24 | 576 | 1.657 | 0.15852 | 0.39882% | 1.5199 / 16 / 0.46594% | 1.0975 / 16 / 0.50583% |
| 4 | 12 | 20,736 | 1.6251 | 0.20093 | 0.72137% | 4.3545 / 32 / 0.93947% | — |
| 4 | 16 | 65,536 | 1.6827 | 0.17438 | 0.72371% | 2.5133 / 16 / 0.46252% | — |
| 4 | 24 | 331,776 | 1.659 | 0.19126 | 0.7237% | 3.3677 / 16 / 0.46312% | 3.42 / 16 / 0.4799% |
| 6 | 12 | 2,985,984 | 1.5308 | 0.43003 | 0.48694% | 19.778 / 16 / 0.95314% | — |
| 6 | 16 | 16,777,216 | 1.6528 | 1.4972 | 0.48786% | 91.979 / 16 / 0.46119% | — |
| 6 | 24 | 191,102,976 | 1.5538 | 15.485 | 0.48786% | 1001 / 16 / 0.46158% | 1808.3 / 16 / 0.47059% |

At 6 dimensions, going from side 12 to 24 multiplies the output size by 64. The bank solve changes from 1.531 to 1.554 ms, decode from 0.43 to 15.49 ms, and total from 2.048 to 17.15 ms.

#### What the oblique replication measures

This linear-regime family cannot test the dimension hypothesis. Each wave’s velocity dependence after factoring out the Maxwellian reduces to $q\cdot v$. The independent verifier reported unexplained variance 3e-13 and at most 0.14% outside the driven modes. The bank march has no quadratic term. The driven waves do not close a quadratic triad.

- Against the cheapest nonlinear grid solver, the median time ratios across sides are 0.93× and 1.17× in the first two dimensions tested. They range from 1.9× to 2.2× in the last. The bank solve stays near 1.63 ms. Some solvers pass on only 4–6 position points per axis. At side 24 in 6 dimensions the cheapest nonlinear solver is Delta at 1.88×.
- The linearized solver was fastest in all 9 panels. Its advantage over the bank was 0.585–0.724 ms in the lower dimensions and 3% at side 24 in 6 dimensions.
- The offline tensor rules used $14^1, 12^2, 12^3$ velocity nodes. That count grows exponentially with the number of velocity directions. It stayed fixed when the output grid changed.

| Dimensions | Side | Fastest nonlinear grid | Worst | Grid / bank |
|---|---|---|---|---|
| 2 | 12 | Real_6_24_16 | 0.39911% | 0.934× |
| 2 | 16 | Real_6_24_16 | 0.40019% | 0.919× |
| 2 | 24 | Real_24_24_16 | 0.50583% | 0.926× |
| 4 | 12 | Real_6_24_16 | 0.39778% | 1.16× |
| 4 | 16 | Real_6_24_16 | 0.3984% | 1.18× |
| 4 | 24 | Real_6_24_16 | 0.39862% | 1.17× |
| 6 | 12 | FFT_4_12_16 | 0.95666% | 2.15× |
| 6 | 16 | Delta_4_16_16 | 0.46906% | 2.21× |
| 6 | 24 | Delta_4_16_16 | 0.82163% | 1.88× |

This reducible family cannot test the proposed $N$ versus $N^D$ cost law. At fixed physics and tolerance, output side, velocity quadrature and solver resolution are distinct choices. Returning dense fields alone requires $N^D$ values per frame. A solver can also evolve a smaller grid and transfer the answer. Neither reduced evolution nor those transfers imply a dimension-independent total cost.

### Additive waves with a one-pair grid baseline

Job 8491831 on NVIDIA A100 80GB PCIe returned 4 complete fields on each query. Both solver menus and bank choices were frozen before evaluation. Each reported solver cost is the cheapest passing measurement in the fixed menu on this cohort.
Marg solves a nonlinear spectral grid in one position and one velocity coordinate. It then expands that solution with the same analytic product and sum as the bank. The measured time includes this expansion. The dimension advantage here belongs to separability. The test reuses the original separable cases.

| Dimensions | Fine gap | Time estimate | Bank worst | Gate |
|---|---|---|---|---|
| 2 | 0.15268% | 0.0028131% | 0.11404% | pass |
| 4 | 0.15268% | 0.0028131% | 0.12259% | pass |
| 6 | 0.15268% | 0.0028131% | 0.13469% | pass |


| Dimensions | Side | Median | Worst | Encode ms | Solve ms | Decode ms | Total ms | Best solver | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 12 | 0.099062% | 0.11353% | 0.1965 | 42.88 | 0.2561 | 43.39 | Lin2_0_48_64 | 0.71435% | 1.938 | 0.0447× [0.0408, 0.046] |
| 2 | 16 | 0.085324% | 0.088943% | 0.1895 | 43.1 | 0.2229 | 43.48 | Lin2_0_48_64 | 0.7492% | 1.916 | 0.0441× [0.0427, 0.0451] |
| 2 | 24 | 0.10447% | 0.11404% | 0.1877 | 42.77 | 0.2724 | 43.26 | Lin2_0_48_64 | 0.75638% | 1.981 | 0.0458× [0.0424, 0.0469] |
| 4 | 12 | 0.11277% | 0.1215% | 0.1953 | 41.42 | 0.22 | 41.89 | Lin2_0_48_64 | 0.71912% | 1.95 | 0.0466× [0.0459, 0.051] |
| 4 | 16 | 0.099681% | 0.10635% | 0.2048 | 41.25 | 0.289 | 41.7 | Lin2_0_48_64 | 0.75237% | 1.966 | 0.0471× [0.046, 0.0534] |
| 4 | 24 | 0.1176% | 0.12259% | 0.1783 | 42.92 | 0.2589 | 43.42 | Lin2_0_64_64 | 0.75953% | 1.997 | 0.046× [0.0434, 0.0471] |
| 6 | 12 | 0.1263% | 0.13005% | 0.2111 | 43.28 | 0.3873 | 43.82 | Lin2_0_64_64 | 0.72387% | 2.127 | 0.0485× [0.047, 0.0501] |
| 6 | 16 | 0.11124% | 0.12296% | 0.2074 | 43.62 | 0.8759 | 44.74 | Lin2_0_48_64 | 0.75553% | 2.854 | 0.0638× [0.0614, 0.0648] |
| 6 | 24 | 0.12932% | 0.13469% | 0.1925 | 43.41 | 10.41 | 54.06 | Lin2_0_48_64 | 0.76268% | 12.26 | 0.227× [0.214, 0.228] |

Lin2 was the fastest grid or linear comparator at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
The bank never beat the fastest eligible comparator.
A linearized solver beat the bank at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
The figures align each point with its worst error below the axis. A dash means there was no qualifying solver. The bank is shown even when it misses. The time scale is logarithmic above a short linear interval at zero.
Each solver entry gives the cheapest passing time in milliseconds and its worst error.

| Dimensions | Side | FFT | Delta | FD8 | Real | Lin2 | Lin4 | Marg |
|---|---|---|---|---|---|---|---|---|
| 2 | 12 | 5.061 / 0.68861% | 5.193 / 0.68861% | 5.12 / 0.67801% | 5.413 / 0.68013% | 1.938 / 0.71435% | 2.135 / 0.2054% | 5.073 / 0.69629% |
| 2 | 16 | 5.091 / 0.72088% | 5.085 / 0.72088% | 5.098 / 0.71167% | 5.324 / 0.71385% | 1.916 / 0.7492% | 2.03 / 0.21445% | 5.139 / 0.72088% |
| 2 | 24 | 5.079 / 0.73659% | 5.134 / 0.72639% | 5.069 / 0.71771% | 5.271 / 0.71986% | 1.981 / 0.75638% | 2.076 / 0.2217% | 5.122 / 0.73659% |
| 4 | 12 | 9.46 / 0.69629% | 9.736 / 0.69629% | 12.47 / 0.67801% | 14.68 / 0.68013% | 1.95 / 0.71912% | 2.143 / 0.22236% | 5.054 / 0.69233% |
| 4 | 16 | 9.52 / 0.73781% | 9.68 / 0.73781% | 12.45 / 0.71167% | 14.56 / 0.71385% | 1.966 / 0.75237% | 2.11 / 0.22667% | 5.123 / 0.72389% |
| 4 | 24 | 9.75 / 0.73659% | 9.793 / 0.73659% | 12.56 / 0.71771% | 14.86 / 0.71986% | 1.997 / 0.75953% | 2.145 / 0.23222% | 5.136 / 0.72931% |
| 6 | 12 | 179.8 / 0.69629% | 180.2 / 0.69629% | 2130 / 0.67801% | 3258 / 0.68014% | 2.127 / 0.72387% | 2.274 / 0.23812% | 5.29 / 0.69602% |
| 6 | 16 | 198.7 / 0.73781% | 198.8 / 0.73781% | 2158 / 0.71167% | 3298 / 0.71385% | 2.854 / 0.75553% | 2.897 / 0.24045% | 5.989 / 0.72687% |
| 6 | 24 | 299 / 0.73659% | 300.7 / 0.73659% | 2269 / 0.71771% | 3412 / 0.71986% | 12.26 / 0.76268% | 12.47 / 0.24229% | 14.05 / 0.74234% |


| Dimensions | Side | Marginal source | Worst | Marginal ms | Marginal / bank |
|---|---|---|---|---|---|
| 2 | 12 | Marg_4_48_64 | 0.69629% | 5.073 | 0.117× [0.116, 0.118] |
| 2 | 16 | Marg_10_48_64 | 0.72088% | 5.139 | 0.118× [0.113, 0.12] |
| 2 | 24 | Marg_4_48_64 | 0.73659% | 5.122 | 0.118× [0.106, 0.119] |
| 4 | 12 | Marg_10_48_64 | 0.69233% | 5.054 | 0.121× [0.12, 0.123] |
| 4 | 16 | Marg_10_48_64 | 0.72389% | 5.123 | 0.123× [0.117, 0.123] |
| 4 | 24 | Marg_6_48_64 | 0.72931% | 5.136 | 0.118× [0.109, 0.119] |
| 6 | 12 | Marg_10_48_64 | 0.69602% | 5.29 | 0.121× [0.119, 0.122] |
| 6 | 16 | Marg_10_48_64 | 0.72687% | 5.989 | 0.134× [0.129, 0.138] |
| 6 | 24 | Marg_4_48_64 | 0.74234% | 14.05 | 0.26× [0.243, 0.261] |

The one-pair nonlinear grid beat the bank in 9 of 9 panels at the shared target.

![Time against dimension with case-maximum errors](figures/sym-dimension.png)

![Time against side with case-maximum errors](figures/sym-side.png)

**2 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Marg | Real |
|---|---|---|---|---|---|---|---|
| 12 | 0.12× [0.112, 0.12] | 0.118× [0.114, 0.119] | 0.117× [0.114, 0.117] | 0.0447× [0.0408, 0.046] | 0.0492× [0.0472, 0.0514] | 0.117× [0.116, 0.118] | 0.125× [0.121, 0.128] |
| 16 | 0.117× [0.113, 0.118] | 0.117× [0.106, 0.12] | 0.117× [0.107, 0.117] | 0.0441× [0.0427, 0.0451] | 0.0467× [0.0453, 0.0472] | 0.118× [0.113, 0.12] | 0.122× [0.12, 0.124] |
| 24 | 0.119× [0.109, 0.119] | 0.117× [0.116, 0.118] | 0.117× [0.108, 0.119] | 0.0458× [0.0424, 0.0469] | 0.048× [0.047, 0.049] | 0.118× [0.106, 0.119] | 0.122× [0.118, 0.122] |


**4 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Marg | Real |
|---|---|---|---|---|---|---|---|
| 12 | 0.232× [0.228, 0.237] | 0.298× [0.294, 0.305] | 0.226× [0.225, 0.228] | 0.0466× [0.0459, 0.0511] | 0.0511× [0.0496, 0.0513] | 0.121× [0.12, 0.123] | 0.35× [0.349, 0.353] |
| 16 | 0.232× [0.221, 0.232] | 0.298× [0.28, 0.299] | 0.228× [0.22, 0.229] | 0.0471× [0.046, 0.0534] | 0.0506× [0.0488, 0.0542] | 0.123× [0.117, 0.123] | 0.349× [0.335, 0.351] |
| 24 | 0.226× [0.205, 0.227] | 0.289× [0.269, 0.291] | 0.225× [0.211, 0.226] | 0.046× [0.0434, 0.0471] | 0.0494× [0.048, 0.0531] | 0.118× [0.109, 0.119] | 0.342× [0.323, 0.346] |


**6 dimensions**

| Side | Delta | FD8 | FFT | Lin2 | Lin4 | Marg | Real |
|---|---|---|---|---|---|---|---|
| 12 | 4.11× [3.84, 4.13] | 48.6× [45.3, 48.9] | 4.1× [3.84, 4.12] | 0.0485× [0.047, 0.0501] | 0.0519× [0.05, 0.0558] | 0.121× [0.119, 0.122] | 74.3× [69.6, 74.8] |
| 16 | 4.44× [4.21, 4.7] | 48.2× [45.5, 51] | 4.44× [4.19, 4.7] | 0.0638× [0.0614, 0.0648] | 0.0648× [0.0636, 0.0657] | 0.134× [0.129, 0.138] | 73.7× [69.6, 77.7] |
| 24 | 5.56× [5.21, 5.58] | 42× [39.3, 42.2] | 5.53× [5.18, 5.55] | 0.227× [0.214, 0.228] | 0.231× [0.221, 0.231] | 0.26× [0.243, 0.261] | 63.1× [59.1, 63.4] |


| Dimensions | Solve | Decode | Bank total | FFT total | Real total | Lin2 total | Lin4 total |
|---|---|---|---|---|---|---|---|
| 2 | -0.00492 | 0.116 | -0.00476 | 0.00442 | -0.0374 | 0.0351 | -0.0339 |
| 4 | 0.0545 | 0.201 | 0.0547 | 0.0446 | 0.0206 | 0.0344 | 0.00443 |
| 6 | 0.00329 | 4.84 | 0.314 | 0.752 | 0.0676 | 2.6 | 2.53 |

Slopes fit log time against log output side over passing measurements at all sizes. The grid solver can switch source and step count. These slopes describe complete requests and cannot establish asymptotic complexity. A dash denotes incomplete coverage.

[Development sweep and complete dimension timings, including native and transferred matches](COUPLED-MENU.md)

## Coupled nonlinear counterstreams

The initial distribution has two warm beams along each velocity axis. The modulation contains each coordinate wave, a doubled first wave and sums of adjacent waves. The wave amplitudes $A_q$, phases and time horizon follow the same rule in each dimension. Adding directions spreads the fixed amplitude over more modes. Each test varies only amplitude and wave number. This is a narrow transient, with no claim about late saturation.

$$ F(v)=\prod_i H(v_i),\qquad f(0,x,v)=F(v)\left[1+a\,\Re\sum_q A_q e^{i q\cdot x}\right]. $$

The amplitude range is [0.862, 0.899], the wave number range is [0.353, 0.37] and the horizon is 1.2. The doubled wave has a different magnitude. Adjacent sums point across coordinates. The electric field acts on the evolving perturbation in the bank as well as the grid solvers. We retain the full quadratic term. Each dimension gets its own position and velocity factors, trained on fields from that dimension.

$$ \dot c = (K L + J/K)c + H_{\rm quad}(c,c)/K . $$

Here $c$ denotes the time-dependent coefficients, $K$ the wave number, $L$ streaming and $J$ the field force on the equilibrium. Tests integrate the equation against smooth learned products. All integration is offline. The forward solve evaluates the stored linear and quadratic coefficients.

### What had to grow


| Dimensions | Factor ranks x, v | Offline s ≈ | Train sides x, v | Training values | GB f64 | Stored codes | Data s | Fit s | Search s | Widths tensor / Sobol | Tensor sites | Sobol visits | Field sites |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 32 × 20 | 33 | 32 × 40 | 92,160 | 0.00073728 | 46,080 | 1.669 | 9.633 | 21.73 | 6 / 6 | 576 | 65,536 | 32 |
| 4 | 96 × 128 | 49 | 20 × 32 | 29,491,200 | 0.23593 | 884,736 | 2.238 | 10.03 | 36.55 | 6 / 6 | 65,536 | 65,536 | 1,024 |
| 6 | 192 × 128 | 149 | 16 × 24 | 4,076,863,488 | 32.615 | 1,769,472 | 15.5 | 37.03 | 96.56 | 8 / 8 | 16,777,216 | 1,048,576 | 32,768 |

The independent verifier fitted an affine lookup in amplitude and wave number to 8 development cases. It performs no time integration. On the same sealed cases its worst errors were 0.080% → 0.085% → 0.771%, versus 0.757% → 0.768% → 0.860% for the bank at side 32. The table matches or beats the solver throughout. We withdraw the inference about algorithmic scaling from this family.

Approximate offline seconds include data, fitting and search. The verifier estimated payback in the highest dimension at about 15,500 native-state queries, or 46,000 counting all three fits. These are approximate cross-hardware estimates, excluding dense outputs. There is no payback established against the lookup.

GPU dispatch dominates the roughly 0.43 ms bank solve and lower-dimensional grid calls. The independent CPU JIT march took 0.061 ms. The lower-dimensional ratios are overhead measurements. The output sides are replicate allocations for solve-only because the side never enters the march at fixed source settings. The menu includes each native mesh. The highest-dimensional result is about 20–25× on this menu, about 18× with a 6-step comparator, float32 untested. The latter estimate uses the verifier’s final-only error of 0.865%. The native states differ and no common downstream quantity was timed. Nonlinearity weakens with dimension as the initial amplitude is spread over more waves. The lowest worst linear errors fall through 76% → 53% → 42%. The [verifier’s supplied values](narrow_verifier.json) are external evidence, separate from the runs replayed here.

Each fit used 8 cases and 72 full fields. Data counts the original scalar values before compression. Data and fit times measure generation and learning in separate A100 jobs per dimension. Search seconds include assembling and testing the candidate equations, excluding development reference generation. These are individual training costs. We make no speed comparison across those allocations.
At each architecture, choose the smallest passing even width and then the smallest passing rule at that width on 8 development cases. The tensor rule integrates all position and velocity axes by products. Sobol visits count repeated draws, with importance weighting in velocity. The Sobol cap is 4,194,304 visits at every dimension. The auxiliary field and velocity tables still have 32 points per axis. Sparse sampling of the integrals does not remove the exponential support tables, training fields or dense output.

The first 6D model failed on development. Its minimum projection error at width 24 was 1.1949%, and its best tensor rollout gave 1.1951%. Spatial compression discarded 0.0027666% of normalized training energy versus 0.00015662% in subsequent velocity compression. Increasing spatial directions from 96 to 192 at fixed velocity rank 128 brought the selected tensor rollout to 0.83128% at width 8. The larger alternative with velocity rank 192 also passed development with width 6 and 262,144 Sobol visits. The preregistered rule kept the smaller passing factor space. The width and site choices are conditional on this architecture.

The development sweep and each measured solver setting are in the [nonlinear menu](WARM-MENU.md).

On the H200 the largest common even side was 32. The four-frame protocol budgeted 128.14 GB after reserving workspace. XLA estimated 122.48 GB at side 32 and 176.01 GB at 34. All native planning arms ran at 32 on open cases. Streaming individual frames could change this limit.

### How much energy moves into new modes?

Use the sum of squared perturbations over all positions and velocities. At final time subtract the energy at both signs of every driven spatial wavevector and the spatial mean. Divide the remainder by the total perturbation energy. The gate is 5% in every case. Mixed tracks the sum of the first and last driven waves. The spatial mean is a separate nonlinear response. The linearized solver evolves the full velocity profile for each driven mode. It cannot generate the new frequencies.


| Dimensions | Reference x, v | Fine x, v | Space gap | Time estimate | New nonzero modes | Mean | Mixed | Best linear worst |
|---|---|---|---|---|---|---|---|---|
| 2 | 32 × 40 | 40 × 48 | 0.0058301% | 0.0056584% | 8.0423%–8.3811% | 14.505%–15.039% | 5.4389%–5.6006% | 76.446% |
| 4 | 20 × 32 | 24 × 40 | 0.014395% | 0.0054383% | 7.3368%–8.0121% | 8.5427%–9.3571% | 1.2272%–1.3173% | 53.072% |
| 6 | 16 × 24 | 20 × 32 | 0.018358% | 0.0051518% | 6.09%–6.6515% | 5.4004%–5.9276% | 0.29171%–0.3156% | 41.903% |

The table uses the side-32 allocation. All allocations regenerate the same references. The space gap compares the reference with a finer solve. The time estimate uses the difference at half the step count divided by three. All checks were below 0.25% in space and 0.1% in time. The target is relative to the registered numerical reference. The uncertainty in that reference matters near the threshold.

### Final state and dense output

Each panel pairs 4 fresh cases with all methods on one H200 at fixed requested side. Sides reuse the cases. Choose the lowest median time subject to every case meeting 1% at each of the 4 positive times. Final-state error must also pass. Each method gets the same applicable source grids and step counts [4, 8, 16]. The grid winner can differ across the two services. Output sides smaller than a source still count the transfer. All matches are within the measured menu. The raw clocks in different allocations are unsuitable for direct comparison. The target is a common ceiling. The achieved errors differ.

Final state includes initialization and evolution. It stops before any reconstruction. That invocation is decoded outside the timer to check accuracy. The dense service initializes and advances again, delivering all fields. The bank uses cached basis factors on the requested grid. Grid methods use cached transfer matrices. These are synchronized warm device timings. Init, Step and Decode or Transfer split the dense service in milliseconds. Separate stage medians can differ slightly in sum from the total median.

The primary ratio divides grid time by the tensor bank time. Brackets give paired case-bootstrap percentile intervals with reselection, 2,000 draws and seed 20261211. These small samples do not capture hardware variability. The [full menu](WARM-MENU.md) includes both rules, all source and step choices, native and coarse matches, missed draws, full-distribution errors and outliers.


| Side | Dimensions | Bank | Median | Worst | Final ms | Init | Step | Decode | Dense ms | Final ratio | Dense ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 2 | Sparse | 0.56845% | 0.68171% | 0.4529 | 0.1059 | 0.36 | 0.1134 | 0.5759 | 1.09× [1.06, 1.14] | 1.2× [1.19, 1.27] |
| 16 | 2 | Tensor | 0.70592% | 0.76174% | 0.4429 | 0.09911 | 0.3603 | 0.1145 | 0.5773 | 1.12× [1.08, 1.13] | 1.2× [1.16, 1.3] |
| 16 | 4 | Sparse | 0.71048% | 0.72666% | 0.4781 | 0.1139 | 0.3791 | 0.1453 | 0.6515 | 1.83× [1.68, 1.93] | 1.64× [1.47, 1.67] |
| 16 | 4 | Tensor | 0.68321% | 0.76716% | 0.4401 | 0.103 | 0.368 | 0.1349 | 0.6091 | 1.99× [1.91, 2.03] | 1.76× [1.69, 1.82] |
| 16 | 6 | Sparse | 0.81029% | 0.86303% | 0.4671 | 0.1193 | 0.3788 | 0.9862 | 1.483 | 24.9× [24.1, 25.5] | 11.2× [11.1, 11.3] |
| 16 | 6 | Tensor | 0.80664% | 0.85905% | 0.4815 | 0.1141 | 0.3812 | 0.9846 | 1.495 | 24.2× [15.3, 25.2] | 11.1× [10.7, 11.5] |
| 24 | 2 | Sparse | 0.57312% | 0.6839% | 0.4373 | 0.1038 | 0.3616 | 0.1187 | 0.5988 | 1.23× [1.14, 1.29] | 1.25× [1.18, 1.34] |
| 24 | 2 | Tensor | 0.70661% | 0.75799% | 0.4596 | 0.1121 | 0.3625 | 0.1214 | 0.5975 | 1.17× [1.05, 1.23] | 1.25× [1.1, 1.31] |
| 24 | 4 | Sparse | 0.7108% | 0.72707% | 0.482 | 0.1174 | 0.387 | 0.1465 | 0.6522 | 1.83× [1.68, 1.92] | 1.7× [1.54, 1.93] |
| 24 | 4 | Tensor | 0.68343% | 0.76779% | 0.4842 | 0.1151 | 0.3618 | 0.1423 | 0.615 | 1.82× [1.62, 1.88] | 1.8× [1.67, 1.83] |
| 24 | 6 | Sparse | 0.81103% | 0.86369% | 0.5555 | 0.1249 | 0.402 | 9.507 | 10.05 | 20.9× [19.3, 23.9] | 2.87× [2.86, 2.88] |
| 24 | 6 | Tensor | 0.80732% | 0.85961% | 0.5146 | 0.1296 | 0.4145 | 9.512 | 10.06 | 22.6× [19.8, 23.9] | 2.87× [2.84, 2.89] |
| 32 | 2 | Sparse | 0.57222% | 0.68394% | 0.4514 | 0.1085 | 0.3577 | 0.1122 | 0.5733 | 1.12× [1.08, 1.14] | 1.14× [1.08, 1.2] |
| 32 | 2 | Tensor | 0.70603% | 0.75685% | 0.4319 | 0.1077 | 0.3438 | 0.1122 | 0.5618 | 1.17× [1.1, 1.17] | 1.16× [1.16, 1.19] |
| 32 | 4 | Sparse | 0.7108% | 0.72707% | 0.4358 | 0.1154 | 0.3587 | 0.1703 | 0.6414 | 1.98× [1.95, 2.07] | 1.76× [1.71, 1.77] |
| 32 | 4 | Tensor | 0.68341% | 0.76779% | 0.4481 | 0.1114 | 0.3518 | 0.1749 | 0.6761 | 1.92× [1.49, 2] | 1.67× [1.41, 1.82] |
| 32 | 6 | Sparse | 0.81102% | 0.86368% | 0.5133 | 0.1217 | 0.3968 | 52.12 | 52.69 | 22.4× [21.6, 23] | 1.44× [1.43, 1.44] |
| 32 | 6 | Tensor | 0.80731% | 0.8596% | 0.4773 | 0.114 | 0.3897 | 52.08 | 52.98 | 24.1× [20.3, 24.6] | 1.428× [1.426, 1.43] |


| Side | Dimensions | Final winner | Final ms | Worst | Dense winner | Dense ms | Worst | Init | Step | Transfer |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 2 | Real_32_40_8 | 0.4956 | 0.41417% | Real_32_40_8 | 0.6922 | 0.41417% | 0.1512 | 0.4405 | 0.1144 |
| 16 | 4 | Real_16_24_8 | 0.8769 | 0.94892% | Real_16_24_8 | 1.069 | 0.94892% | 0.1566 | 0.7877 | 0.1238 |
| 16 | 6 | FFT_10_20_8 | 11.64 | 0.81275% | FFT_10_20_8 | 16.66 | 0.81275% | 0.8092 | 13.06 | 2.788 |
| 24 | 2 | Real_40_48_8 | 0.5362 | 0.36076% | Real_40_48_8 | 0.7459 | 0.36076% | 0.1904 | 0.438 | 0.1285 |
| 24 | 4 | Real_16_24_8 | 0.8806 | 0.94971% | Real_16_24_8 | 1.108 | 0.94971% | 0.1784 | 0.8007 | 0.1481 |
| 24 | 6 | FFT_10_20_8 | 11.63 | 0.73776% | FFT_10_20_8 | 28.82 | 0.73776% | 0.8566 | 13.03 | 14.93 |
| 32 | 2 | Real_40_48_8 | 0.5035 | 0.36003% | Real_32_32_8 | 0.651 | 0.42718% | 0.1483 | 0.4962 | 0.009869 |
| 32 | 4 | Real_16_24_8 | 0.8611 | 0.94973% | Real_16_24_8 | 1.126 | 0.94973% | 0.1617 | 0.7927 | 0.1798 |
| 32 | 6 | FFT_10_20_8 | 11.5 | 0.73772% | FFT_10_20_8 | 75.66 | 0.73772% | 0.8144 | 12.91 | 61.9 |

Each key gives the method, position side, velocity side and number of steps. FFT is spectral Strang splitting, Delta evolves the perturbation with the equilibrium shift, and Real moves the distribution by a direct stencil. Rank projects the perturbation onto a separated position and velocity representation after each step. It uses rank capped at 48, with RankHi capped at 128 on the largest dimension. Both reconstruct before each update. Their costs include dense transport and recompression. An optimized dynamical low-rank solver remains untested.

#### 32 points per axis

![Paired times and worst errors at side 32](figures/warm-32.png)


| Dimensions | Solver | Final choice | ms | Worst | Final ratio | Dense choice | ms | Worst | Dense ratio |
|---|---|---|---|---|---|---|---|---|---|
| 2 | Delta | Delta_20_24_8 | 0.7179 | 0.78361% | 1.66× [1.57, 1.73] | Delta_20_24_8 | 0.9716 | 0.78361% | 1.73× [1.68, 1.74] |
| 2 | FFT | FFT_20_24_8 | 0.7027 | 0.7836% | 1.63× [1.52, 1.71] | FFT_32_32_8 | 0.8702 | 0.35822% | 1.55× [1.48, 1.57] |
| 2 | Lin | miss | — | 76.446% | — | miss | — | 76.446% | — |
| 2 | Rank | Rank_20_24_8 | 2.568 | 0.7836% | 5.95× [5.67, 6.35] | Rank_20_24_8 | 2.763 | 0.7836% | 4.92× [4.82, 5.01] |
| 2 | Real | Real_40_48_8 | 0.5035 | 0.36003% | 1.17× [1.1, 1.17] | Real_32_32_8 | 0.651 | 0.42718% | 1.16× [1.16, 1.19] |
| 4 | Delta | Delta_16_24_8 | 1.135 | 0.35056% | 2.53× [1.94, 2.64] | Delta_12_24_8 | 1.499 | 0.96021% | 2.22× [1.87, 2.42] |
| 4 | FFT | FFT_12_24_8 | 1.113 | 0.9602% | 2.48× [1.9, 2.6] | FFT_12_20_8 | 1.473 | 0.99238% | 2.18× [1.91, 2.34] |
| 4 | Lin | miss | — | 53.072% | — | miss | — | 53.072% | — |
| 4 | Rank | Rank_20_24_16 | 12.67 | 0.99739% | 28.3× [19.5, 28.9] | Rank_20_24_16 | 13.06 | 0.99739% | 19.3× [14.8, 20.5] |
| 4 | Real | Real_16_24_8 | 0.8611 | 0.94973% | 1.92× [1.49, 2] | Real_16_24_8 | 1.126 | 0.94973% | 1.67× [1.41, 1.82] |
| 6 | Delta | Delta_10_20_8 | 11.58 | 0.73776% | 24.3× [20.5, 24.8] | Delta_10_20_8 | 75.73 | 0.73776% | 1.429× [1.427, 1.431] |
| 6 | FFT | FFT_10_20_8 | 11.5 | 0.73772% | 24.1× [20.3, 24.6] | FFT_10_20_8 | 75.66 | 0.73772% | 1.428× [1.426, 1.43] |
| 6 | Lin | miss | — | 41.903% | — | miss | — | 41.903% | — |
| 6 | Rank | miss | — | 4.237% | — | miss | — | 4.237% | — |
| 6 | RankHi | RankHi_12_20_8 | 46.48 | 0.80922% | 97.4× [66.1, 99.8] | RankHi_12_20_8 | 112.8 | 0.80922% | 2.13× [1.91, 2.13] |
| 6 | Real | Real_12_24_8 | 38.03 | 0.95715% | 79.7× [67.3, 81.7] | Real_12_24_8 | 111.9 | 0.95715% | 2.11× [2.11, 2.12] |

For a miss, the error column gives the smallest observed worst error. There is no equal-accuracy ratio for that arm.

#### 24 points per axis

![Paired times and worst errors at side 24](figures/warm-24.png)


| Dimensions | Solver | Final choice | ms | Worst | Final ratio | Dense choice | ms | Worst | Dense ratio |
|---|---|---|---|---|---|---|---|---|---|
| 2 | Delta | Delta_24_24_8 | 0.7777 | 0.40425% | 1.69× [1.52, 1.8] | Delta_24_24_8 | 1.014 | 0.40425% | 1.7× [1.52, 1.73] |
| 2 | FFT | FFT_20_24_8 | 0.7502 | 0.74098% | 1.63× [1.44, 1.77] | FFT_24_24_8 | 0.8898 | 0.40423% | 1.49× [1.36, 1.57] |
| 2 | Lin | miss | — | 76.446% | — | miss | — | 76.446% | — |
| 2 | Rank | Rank_20_24_8 | 2.652 | 0.74098% | 5.77× [4.99, 6.34] | Rank_20_24_8 | 2.879 | 0.74098% | 4.82× [4.22, 5.04] |
| 2 | Real | Real_40_48_8 | 0.5362 | 0.36076% | 1.17× [1.05, 1.23] | Real_40_48_8 | 0.7459 | 0.36076% | 1.25× [1.1, 1.31] |
| 4 | Delta | Delta_12_24_8 | 1.197 | 0.96016% | 2.47× [2.22, 2.55] | Delta_12_24_8 | 1.522 | 0.96016% | 2.47× [1.98, 2.54] |
| 4 | FFT | FFT_12_24_8 | 1.164 | 0.96016% | 2.4× [2.12, 2.48] | FFT_12_24_8 | 1.447 | 0.96016% | 2.35× [1.89, 2.42] |
| 4 | Lin | miss | — | 53.072% | — | miss | — | 53.072% | — |
| 4 | Rank | Rank_20_24_16 | 12.76 | 0.99731% | 26.3× [21.6, 27.1] | Rank_20_24_16 | 13.08 | 0.99731% | 21.3× [15.8, 22.1] |
| 4 | Real | Real_16_24_8 | 0.8806 | 0.94971% | 1.82× [1.62, 1.88] | Real_16_24_8 | 1.108 | 0.94971% | 1.8× [1.67, 1.83] |
| 6 | Delta | Delta_10_20_8 | 11.67 | 0.7378% | 22.7× [20, 23.9] | Delta_10_20_8 | 28.89 | 0.7378% | 2.87× [2.84, 2.89] |
| 6 | FFT | FFT_10_20_8 | 11.63 | 0.73776% | 22.6× [19.8, 23.9] | FFT_10_20_8 | 28.82 | 0.73776% | 2.87× [2.84, 2.89] |
| 6 | Lin | miss | — | 41.903% | — | miss | — | 41.903% | — |
| 6 | Rank | miss | — | 4.237% | — | miss | — | 4.237% | — |
| 6 | RankHi | RankHi_12_20_8 | 46.67 | 0.80925% | 90.7× [63.3, 94.4] | RankHi_12_20_8 | 65.7 | 0.80925% | 6.53× [5.38, 6.57] |
| 6 | Real | Real_12_24_8 | 38.1 | 0.95717% | 74× [64.8, 77.9] | Real_12_24_8 | 51.43 | 0.95717% | 5.11× [5.06, 5.14] |

For a miss, the error column gives the smallest observed worst error. There is no equal-accuracy ratio for that arm.

#### 16 points per axis

![Paired times and worst errors at side 16](figures/warm-16.png)


| Dimensions | Solver | Final choice | ms | Worst | Final ratio | Dense choice | ms | Worst | Dense ratio |
|---|---|---|---|---|---|---|---|---|---|
| 2 | Delta | Delta_20_24_8 | 0.7376 | 0.79142% | 1.67× [1.63, 1.69] | Delta_20_24_8 | 0.9829 | 0.79142% | 1.7× [1.62, 1.72] |
| 2 | FFT | FFT_20_24_8 | 0.7216 | 0.79146% | 1.63× [1.57, 1.64] | FFT_24_28_8 | 0.9368 | 0.40222% | 1.62× [1.54, 1.65] |
| 2 | Lin | miss | — | 76.423% | — | miss | — | 76.423% | — |
| 2 | Rank | Rank_20_24_8 | 2.547 | 0.79146% | 5.75× [5.63, 6.27] | Rank_20_24_8 | 2.768 | 0.79146% | 4.8× [4.72, 4.93] |
| 2 | Real | Real_32_40_8 | 0.4956 | 0.41417% | 1.12× [1.08, 1.13] | Real_32_40_8 | 0.6922 | 0.41417% | 1.2× [1.16, 1.3] |
| 4 | Delta | Delta_16_24_8 | 1.143 | 0.34863% | 2.6× [2.5, 2.68] | Delta_16_24_8 | 1.497 | 0.34863% | 2.46× [2.37, 2.93] |
| 4 | FFT | FFT_16_24_8 | 1.155 | 0.34874% | 2.63× [2.52, 2.71] | FFT_16_24_8 | 1.436 | 0.34874% | 2.36× [2.29, 2.4] |
| 4 | Lin | miss | — | 53.083% | — | miss | — | 53.083% | — |
| 4 | Rank | Rank_20_32_16 | 13.65 | 0.98062% | 31× [25, 31.9] | Rank_20_32_16 | 14.04 | 0.98062% | 23× [18.9, 23.5] |
| 4 | Real | Real_16_24_8 | 0.8769 | 0.94892% | 1.99× [1.91, 2.03] | Real_16_24_8 | 1.069 | 0.94892% | 1.76× [1.69, 1.82] |
| 6 | Delta | Delta_10_20_8 | 11.68 | 0.81275% | 24.3× [15.3, 25.2] | Delta_10_20_8 | 16.76 | 0.81275% | 11.2× [10.8, 11.6] |
| 6 | FFT | FFT_10_20_8 | 11.64 | 0.81275% | 24.2× [15.3, 25.3] | FFT_10_20_8 | 16.66 | 0.81275% | 11.1× [10.7, 11.5] |
| 6 | Lin | miss | — | 41.897% | — | miss | — | 41.897% | — |
| 6 | Rank | miss | — | 4.2245% | — | miss | — | 4.2245% | — |
| 6 | RankHi | RankHi_12_20_8 | 46.65 | 0.82225% | 96.9× [61.3, 101] | RankHi_12_20_8 | 53.52 | 0.82225% | 35.8× [34.3, 36.9] |
| 6 | Real | Real_12_24_8 | 38.26 | 0.96583% | 79.5× [50.3, 82.3] | Real_12_24_8 | 43.27 | 0.96583% | 28.9× [27.7, 29.8] |

For a miss, the error column gives the smallest observed worst error. There is no equal-accuracy ratio for that arm.

### Does the ratio grow?

The following sequences hold the output side fixed and increase phase-space dimension. Each solver is allowed to use its own cheapest passing mesh.

At side 16, final-state ratios were 1.12× → 1.99× → 24.2× and dense ratios were 1.2× → 1.76× → 11.1×.

At side 24, final-state ratios were 1.17× → 1.82× → 22.6× and dense ratios were 1.25× → 1.8× → 2.87×.

At side 32, final-state ratios were 1.17× → 1.92× → 24.1× and dense ratios were 1.16× → 1.67× → 1.43×.

At side 32 the primary tensor bank and the fastest qualifying grid took the following times in milliseconds. Errors for every entry appear in the paired tables above.

| Dimensions | Bank final | Bank decode | Bank dense | Grid final | Grid dense |
|---|---|---|---|---|---|
| 2 | 0.4319 | 0.1122 | 0.5618 | 0.5035 | 0.651 |
| 4 | 0.4481 | 0.1749 | 0.6761 | 0.8611 | 1.126 |
| 6 | 0.4773 | 52.08 | 52.98 | 11.5 | 75.66 |


#### How sensitive is the trend to case selection?

A second, descriptive check recomputed 840 ratio and interval records from raw repetitions using scalar medians. It enumerated 256 ordered resamples (35 distinct case multisets) in each panel. The table shows the entire observed range over those draws for the primary ratio. It can flag sensitivity to individual cases. It cannot predict how new parameters or GPU allocations would behave.


| Side | Service | 2D | 4D | 6D | Medians rise throughout | Ordered even at extremes |
|---|---|---|---|---|---|---|
| 16 | Final state | 1.08–1.13× | 1.91–2.03× | 15.3–25.2× | yes | yes |
| 16 | Four dense outputs | 1.16–1.3× | 1.69–1.82× | 10.7–11.5× | yes | yes |
| 24 | Final state | 1.05–1.27× | 1.62–1.88× | 19.8–23.9× | yes | yes |
| 24 | Four dense outputs | 1.1–1.33× | 1.67–1.83× | 2.84–2.89× | yes | yes |
| 32 | Final state | 1.1–1.18× | 1.49–2× | 20.3–24.6× | yes | yes |
| 32 | Four dense outputs | 1.16–1.19× | 1.41–1.82× | 1.43–1.43× | no | no |


With the shared 1% ceiling, the median grid-to-bank ratio rose at both dimension increases for the final state at every side and for dense output at sides 16, 24. At 32 points per axis in 6D, the bank spent 52.08 of 52.98 ms on decoding. The dense grid winner spent 61.9 of 75.66 ms transferring fields. A final-state comparison answers a different question from the cost to return every grid value.

At the largest side the dense median fell from 1.67× to 1.43× between the last two dimensions. Resampling ranges overlap. The final-state ratio in the largest dimension was 24.1× [20.3, 24.6], compared with 1.428× [1.426, 1.43] for dense output. The grid evolved 8,000,000 source values to deliver 1,073,741,824 values per field. Spectral and Delta times were effectively tied there. The lower-dimensional final-state differences are fractions of a millisecond and include dispatch overhead.

Selected widths were 6 → 6 → 8. Offline integration used 576 → 65,536 → 16,777,216 tensor sites or 65,536 → 65,536 → 1,048,576 Sobol visits. Training used 92,160 → 29,491,200 → 4,076,863,488 scalar values. These timings cannot support a dimension claim or establish linear sample growth. Each rule was chosen once per dimension and reused at every output side. No sample count versus output resolution was fitted. The auxiliary tables and full training grids still grow by products. A native grid and a dense output each contain $n^d$ entries, but the winning grid may evolve many fewer entries. These short runs with fixed phases cannot determine an asymptotic law.

Each sealed job passed the reference and coupling gates. The replay rebuilt the nonlinear coefficient trajectory with NumPy, reconstructed raw samples, rescored the full fields using saved reference projections and norm blocks, checked the separate final-state invocations and rejected time shifts and case swaps. Grid transfer checks use a second sample of the timed source state produced on the job. The replay does not recompute the reference solution. Large archives have SHA256 entries and lossless XZ copies. The reproduction script verifies those copies and restores missing originals before checking the runs.

## A wider family over a plasma period

**Historical comparison only.** Every ratio in this earlier study uses the product-basis Galerkin solver at an untuned 64 RK4 steps in float64. The grids were tuned in float32 and float64 unless restricted to one precision. This solver advances a full position grid times a tensor product of per-axis learned velocity functions. It differs from the project’s small global bank. Both grid and product state counts can grow exponentially with dimension.
At equal batch size 2 in 6D, grid time divided by product time was 0.320× [0.320, 0.325] for charge and energy, 0.590× [0.590, 0.594] for dense output and 0.507× [0.506, 0.511] for native state. The dense winners had 512 → 57,600 → 7,077,888 cells versus 256 → 20,736 → 1,728,000 product unknowns. The 6D maximum-batch native grid passed at 0.99848%, only 0.001521 percentage points below the threshold. The reference space gap of 0.016454% exceeds that margin. Eligibility is sensitive to reference uncertainty. Only the measured product configuration was slower throughout. No tuned-model conclusion follows.


With 24 training and 24 development cases per dimension, the median peak error of the resolved linearization was 22.17% → 19.611% → 20.098% across 2 → 4 → 6 dimensions. The strongest of three tables by worst error missed by 40.729% → 58.964% → 80.685%. The simpler two-parameter results cannot be used as evidence for this family.

Run to 7.2 in units of inverse plasma frequency, or 1.15 plasma periods. Every case has 4 output times. Use wave numbers in [0.085, 0.135], beam speed in [0.56, 0.84] and thermal spread in [0.68, 0.84]. The force parameter spans [0.33, 0.49]. Wave magnitudes have independent multipliers in [0.6, 1.4] and phases span a full turn. Drive every coordinate direction, a doubled first wave and adjacent sums. The velocity distribution is a product of symmetric Gaussian mixtures.

$$f(0,x,v)=F(v)\left[1+\Re\sum_i c_i e^{i q_i\cdot x}\right],\qquad c_i=\frac{KA b_i e^{i\phi_i}}{\sqrt{\sum_j b_j^2/|q_j|^2}}.$$

The initial root mean square force is $A/\sqrt 2$ in every dimension. The base weight of the longer wavevectors is half the coordinate weight. product solver width, factor ranks and quadrature were fixed before drawing the test cases.

### Does a table suffice?

All memorisers see exactly the same training fields as the product solver. They predict departures from equilibrium and add back the exact background. Affine uses least squares. Kernel adds Gaussian interpolation of the residual. Quadratic uses a polynomial kernel. Features include both components of each complex wave amplitude, so a phase wrap cannot by itself defeat a table.


| Dimensions | Affine worst | Kernel worst | Quadratic worst | Linear median | Final new modes, median | Linear minimum | Space gap | Time estimate |
|---|---|---|---|---|---|---|---|---|
| 2 | 51.378% | 48.513% | 40.729% | 22.17% | 0.45132% | 16.533% | 0.035992% | 0.0075427% |
| 4 | 91.837% | 83.306% | 58.964% | 19.611% | 0.95756% | 15.683% | 0.033983% | 0.0074398% |
| 6 | 140.66% | 135.22% | 80.685% | 20.098% | 1.3272% | 15.262% | 0.029512% | 0.0074808% |

The development gates required each table to miss by more than 3%. The ratio of largest to smallest median linearization error was 1.130, below the prespecified 1.5. This makes nonlinearity comparable by the linearization error alone. New-mode energy is much lower than in the earlier narrow test. Data starvation limits all three tables. A small training cohort sparsely covers independent phases and varying beam parameters. This failure does not establish that the family requires time integration at higher training budgets.

### What the product solver learned

Each dimension has a separate ordered set of velocity functions. The first is constant. The others are principal components of the training perturbations, pooling only axes of that dimension. Products of those functions form the velocity basis. Spatial coefficients live on a full periodic table. The electric field acts on the evolving distribution. Offline quadrature estimates the projected operators. The number of evolving unknowns includes every position and velocity coefficient.

$$\partial_t c=-K\sum_i V_i\partial_{x_i} c+\sum_i E_i D_i(c+c_F).$$

Here $V_i$ and $D_i$ are velocity multiplication and derivative matrices. The equilibrium coefficients are $c_F$. Evolution uses classical fourth-order Runge–Kutta. Charge follows from the constant component.


| Dimensions | x side | m per axis | Position rank | Velocity rank | Width | Tensor sites | Sobol visits | Tensor dev worst | Sobol dev worst |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 16 | 16 | 16 | 16 | 256 | 24 | 64 | 0.68633% | 0.58113% |
| 4 | 12 | 12 | 144 | 144 | 20,736 | 400 | 64 | 0.71831% | 0.91014% |
| 6 | 10 | 12 | 1,000 | 1,728 | 1,728,000 | 8,000 | 64 | 0.91512% | 0.9755% |


| Dimensions | Training sides | Cases | Values | Data s | Fit s | Validation s | Search s | Total s | All searches s |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 24 × 40 | 24 | 92,160 | 1.333 | 0.4343 | 10.47 | 39.39 | 51.63 | 196 |
| 4 | 16 × 32 | 24 | 25,165,824 | 1.814 | 1.132 | 12.14 | 43.06 | 58.15 | 217 |
| 6 | 12 × 24 | 24 | 2,293,235,712 | 20.03 | 1.584 | 249.3 | 52.13 | 323 | 747 |

The reported width is $(xm)^p$ for $p$ space–velocity pairs. The search used increasing width at the training integration order, then checked reduced quadratures at those ranks. This is a conditional minimum on the stated menu. Tensor sites count the equivalent velocity product rule. Its one-dimensional integrals are factored. Sobol visits integrate their marginals using the same sequence, with the lowest count at the search boundary. Neither rule eliminates the online spatial grid. No linear node-count law follows from these observations.
Validation includes generating development references, testing the linearization and fitting and checking the tables. Total covers the final expanded search. The last column sums the allocated seconds of the original Hermite, first empirical and final empirical searches. These offline records are from separate H200 allocations.


| Dimensions | Hermite job | Largest width | Observed miss | First POD width | First dev worst | Expanded POD width |
|---|---|---|---|---|---|---|
| 2 | 8493963 | 576 | 1.5853% | 168 | 0.72939% | 256 |
| 4 | 8493964 | 81,920 | 2.8657% | 14,400 | 0.94256% | 20,736 |
| 6 | 8493965 | 8,388,608 | 1.0813% | 1,404,928 | 0.99135% | 1,728,000 |


All initial Hermite marches missed. The reported miss is a lower bound on the maximum because the search stopped each trial at its first failure. On the initial 8 development cases the empirical basis passed. We increased development to 24 before test because one result was close to the ceiling. That changed all the selected widths. This is an architecture change on open data. The same training cases are used throughout. The empirical basis keeps a full product of the selected factors. Its width counts everything marched online and differs from the narrow study’s count of global basis functions.

### Independent test and grid search

The test cases were sealed until the product solver was frozen. Their median linearization errors were 23.438% → 17.699% → 19.348%. The grid search made 1,883 accuracy checks. It retained 240 source and step combinations across services and precisions, including 90 odd counts.


| Dimensions | Cases | Linear minimum | Linear median | New modes at end, median | Reference sides | Fine sides | Space gap | Time estimate |
|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 21.422% | 23.438% | 0.4472% | 24 × 40 | 32 × 48 | 0.0026032% | 0.0075094% |
| 4 | 4 | 16.585% | 17.699% | 0.81847% | 16 × 32 | 20 × 40 | 0.0052957% | 0.0073193% |
| 6 | 4 | 14.283% | 19.348% | 1.2374% | 16 × 28 | 20 × 32 | 0.016454% | 0.0071465% |

New modes give the share of the squared distribution departure outside the initial spatial frequencies and the mean. The nonlinearity test here uses the linearization error. The space gap compares interpolated reference fields with finer fields. The time estimate divides the change under step doubling by the fourth-order Richardson divisor. Neither is a rigorous reference error bound.


| Dimensions | Runs | Settings checked | Retained | Odd counts | At a lower edge |
|---|---|---|---|---|---|
| 2 | wScan1 | 442 | 60 | 30 | 0 |
| 4 | wScan2 | 649 | 80 | 20 | 0 |
| 6 | wScan13, wScan23, wScan33, wScan43 | 792 | 100 | 40 | 0 |

Each nonlinear solver and precision started from the same source ladder. At the first passing grid and at the requested grid when it passed, we decreased position and velocity sides separately. We kept every reachable passing grid. A smaller neighbor must either fail at the screening step count or itself enter the timing menu. We then bisected integer step counts to a pass and adjacent miss. An edge marks a retained grid or step count at the bottom of a ladder. The archive includes early rejections. A pass for charge encountered while screening a larger dense source does not extend the charge ladder beyond its own first passing rung.

This search assumes approximately monotone accuracy and cost. It can miss cancellation at untested step counts or a faster grid beyond the first passing rung. Test cases also select among comparator settings, which favors those solvers. No product solver setting changed after development.

### What does each timed call return?

All 864 timed settings used NVIDIA H200 job 8494166. Each dimension has 4 independent held-out cases. The step counts, float precision and source sizes can differ by output. Every eligible setting meets 1% on every test case for that service. Ratios divide the fastest passing grid time by product solver time. Above unity favors the product solver.

- **Native state** stops after initialization and evolution to the final time. Score the final distribution after a separate, untimed reconstruction. States differ across methods.
- **Charge and energy** returns the charge departure from neutrality at 16 points per position axis plus spatial mean electric-field energy at each of 4 times. Normalize the peak absolute discrepancy of each by its peak reference norm and take the worse ratio.
- **Dense fields** returns the distribution at 16 points per phase-space axis at each of the same times. Use peak relative perturbation error.

$$e_f=\max_t\frac{\|f(t)-f_{\rm ref}(t)\|_2}{\|f_{\rm ref}(t)-F\|_2},\qquad e_{\rm common}=\max_{u\in\{\rho,\mathcal E\}}\frac{\max_t\|u(t)-u_{\rm ref}(t)\|_2}{\max_t\|u_{\rm ref}(t)\|_2}.$$

These are separate calls. The differences between times do not estimate an isolated reconstruction stage. A grid may qualify for charge while missing the phase-space target. Both sides start with parameters on device. Outputs stay on device. Include interpolation, exclude compilation and static setup. Table methods can use precomputed training charges.

Each single-case time is a median over three synchronized repetitions, followed by the median across cases. A batch cycles the same 4 inputs under one compiled call, with five timed repetitions. The reported throughput divides elapsed time by batch size. A fixed memory rule limits larger sources. A batch of two uses both disjoint pairs, with the median across their medians. Repetition adds no independent test cases.

The intervals use 2,000 paired bootstrap draws with seed 20261211 and percentile endpoints at 2.5% and 97.5%. They repeat the selection over timed candidates. Single-query intervals resample cases. Batch intervals resample timing repetitions at fixed case mix. They describe measurement variation only. Neither captures hardware changes or unseen parameter populations.

The [full menu](WIDE-MENU.md) includes each setting’s error, outliers, batch size, charge and energy errors, precision and step count. It gives intervals and growth for each solver, including the Sobol comparison. FFT and Delta are second-order Strang splittings. FFT4 and Delta4 compose them at fourth order. Rank4 truncates a full fourth-order grid after each step, so it still pays for grid operations. Real transports by a real-space stencil. Lin is the driven-mode linearization.

The product solver keeps 64 Runge–Kutta steps and double precision. The grid solvers optimize both. In the tables a source lists position side × velocity side, then total steps for state or steps per output interval otherwise. The f prefix gives precision in bits. A setting close to the ceiling can be closer than the estimated reference discrepancy. Eligibility uses the recorded reference without a safety margin.

#### Charge and energy

![Charge and energy against dimension](figures/wide_common.png)


| Run | Dimensions | product solver batch | product solver ms | product solver worst | Grid / sides / steps | Grid batch | Grid ms | Grid worst | Grid / product solver |
|---|---|---|---|---|---|---|---|---|---|
| Paired batches | 6 | 2 | 52.72 | 0.30398% | FFT f32 / 8 × 20 / 12 | 2 | 16.9 | 0.95045% | 0.320× [0.320, 0.325] |
| One query | 2 | 1 | 3.57 | 0.27583% | Real f32 / 16 × 20 / 11 | 1 | 1.495 | 0.9917% | 0.419× [0.415, 0.420] |
| One query | 4 | 1 | 9.384 | 0.21344% | Real f32 / 12 × 20 / 11 | 1 | 2.864 | 0.98739% | 0.305× [0.301, 0.309] |
| One query | 6 | 1 | 60.68 | 0.30398% | FFT f32 / 8 × 20 / 12 | 1 | 18.23 | 0.9506% | 0.300× [0.300, 0.301] |
| Batch | 2 | 64 | 0.06708 | 0.27583% | Real f32 / 16 × 24 / 11 | 64 | 0.02437 | 0.98214% | 0.363× [0.361, 0.445] |
| Batch | 4 | 64 | 0.5165 | 0.21344% | FFT f32 / 8 × 20 / 12 | 64 | 0.1385 | 0.92886% | 0.268× [0.267, 0.270] |
| Batch | 6 | 64 | 41.94 | 0.30398% | FFT f32 / 8 × 20 / 12 | 64 | 14.02 | 0.95056% | 0.334× [0.332, 0.335] |

#### Dense fields

![Dense fields against dimension](figures/wide_dense.png)


| Run | Dimensions | product solver batch | product solver ms | product solver worst | Grid / sides / steps | Grid batch | Grid ms | Grid worst | Grid / product solver |
|---|---|---|---|---|---|---|---|---|---|
| Paired batches | 6 | 2 | 54.4 | 0.43638% | FFT f32 / 8 × 24 / 12 | 2 | 32.11 | 0.98152% | 0.590× [0.590, 0.594] |
| One query | 2 | 1 | 3.548 | 0.43138% | Real f32 / 16 × 32 / 12 | 1 | 1.731 | 0.89337% | 0.488× [0.480, 0.490] |
| One query | 4 | 1 | 9.334 | 0.38389% | Real f32 / 16 × 28 / 12 | 1 | 3.589 | 0.90203% | 0.385× [0.383, 0.386] |
| One query | 6 | 1 | 62.68 | 0.43638% | FFT f32 / 8 × 24 / 12 | 1 | 32.33 | 0.98149% | 0.516× [0.515, 0.517] |
| Batch | 2 | 64 | 0.06658 | 0.43138% | Real f64 / 16 × 32 / 12 | 64 | 0.02718 | 0.89236% | 0.408× [0.400, 0.486] |
| Batch | 4 | 64 | 0.5277 | 0.38389% | FFT f32 / 10 × 24 / 12 | 64 | 0.2191 | 0.88872% | 0.415× [0.415, 0.417] |
| Batch | 6 | 16 | 44.27 | 0.43638% | FFT f32 / 8 × 24 / 12 | 4 | 29.96 | 0.98147% | 0.677× [0.670, 0.683] |

#### Native state

![Native state against dimension](figures/wide_state.png)


| Run | Dimensions | product solver batch | product solver ms | product solver worst | Grid / sides / steps | Grid batch | Grid ms | Grid worst | Grid / product solver |
|---|---|---|---|---|---|---|---|---|---|
| Paired batches | 6 | 2 | 52.77 | 0.43279% | FFT f32 / 8 × 24 / 47 | 2 | 26.77 | 0.99846% | 0.507× [0.506, 0.511] |
| One query | 2 | 1 | 3.5 | 0.31655% | Real f32 / 16 × 32 / 40 | 1 | 1.301 | 0.98898% | 0.372× [0.370, 0.377] |
| One query | 4 | 1 | 9.303 | 0.38389% | Real f32 / 16 × 28 / 40 | 1 | 2.825 | 0.98042% | 0.304× [0.303, 0.304] |
| One query | 6 | 1 | 60.71 | 0.43279% | FFT f32 / 8 × 24 / 47 | 1 | 27.7 | 0.99845% | 0.456× [0.455, 0.456] |
| Batch | 2 | 64 | 0.06643 | 0.31655% | Real f32 / 16 × 32 / 40 | 64 | 0.02022 | 0.98898% | 0.304× [0.298, 0.455] |
| Batch | 4 | 64 | 0.5177 | 0.38389% | FFT f32 / 10 × 24 / 40 | 64 | 0.17 | 0.96504% | 0.328× [0.326, 0.330] |
| Batch | 6 | 64 | 41.53 | 0.43279% | FFT f32 / 8 × 24 / 47 | 32 | 23.02 | 0.99848% | 0.554× [0.551, 0.555] |

### Per-query times for every method

Each cell gives milliseconds and worst test error. The × symbol after the error marks a failure. For a failed method we show the setting with smallest worst error. For a passing method we show its cheapest passing setting. The grid selection considers both precisions. product solver times use double precision throughout.

#### One query

| Output | Method | 2D ms · worst | 4D ms · worst | 6D ms · worst |
|---|---|---|---|---|
| Native state | Tensor | 3.5 · 0.31655% | 9.303 · 0.38389% | 60.71 · 0.43279% |
| Native state | Sobol | 3.512 · 0.23253% | 9.31 · 0.3187% | 60.61 · 0.38709% |
| Native state | FFT | 2.276 · 0.98529% | 3.721 · 0.96536% | 27.7 · 0.99845% |
| Native state | FFT4 | 2.505 · 0.9486% | 4.311 · 0.85127% | 32.86 · 0.9741% |
| Native state | Delta | 2.326 · 0.98486% | 3.584 · 0.96306% | 27.94 · 0.99644% |
| Native state | Delta4 | 2.548 · 0.95629% | 4.388 · 0.86782% | 33.2 · 0.99605% |
| Native state | Real | 1.301 · 0.98898% | 2.825 · 0.98042% | 231.7 · 0.96111% |
| Native state | Rank4 | 5.159 · 0.94901% | 26.48 · 0.8483% | 90.07 · 0.97468% |
| Native state | Lin | 2.35 · 24.306% × | 2.377 · 20.547% × | 2.613 · 24.153% × |
| Native state | Affine | 0.07453 · 64.601% × | 0.08647 · 45.613% × | 0.6553 · 128.21% × |
| Native state | Kernel | 0.09139 · 47.3% × | 0.09327 · 38.03% × | 0.6446 · 120.92% × |
| Native state | Quadratic | 0.07322 · 40.113% × | 0.1008 · 35.105% × | 0.653 · 68.582% × |
| Charge and energy | Tensor | 3.57 · 0.27583% | 9.384 · 0.21344% | 60.68 · 0.30398% |
| Charge and energy | Sobol | 3.572 · 0.3382% | 9.378 · 0.45163% | 61.07 · 0.499% |
| Charge and energy | FFT | 2.582 · 0.98145% | 4.285 · 0.99991% | 18.23 · 0.9506% |
| Charge and energy | FFT4 | 2.861 · 0.9987% | 5.669 · 0.72331% | 26.13 · 0.71138% |
| Charge and energy | Delta | 2.606 · 0.98132% | 4.437 · 0.90804% | 18.38 · 0.99467% |
| Charge and energy | Delta4 | 2.947 · 0.99896% | 5.919 · 0.93717% | 30.49 · 0.99717% |
| Charge and energy | Real | 1.495 · 0.9917% | 2.864 · 0.98739% | 39.9 · 0.91648% |
| Charge and energy | Rank4 | 5.893 · 0.99886% | 22.37 · 0.72322% | 87.56 · 0.71269% |
| Charge and energy | Lin | 2.499 · 6.6107% × | 0.837 · 5.1935% × | 1.432 · 4.4977% × |
| Charge and energy | Affine | 0.08602 · 28.289% × | 0.1217 · 13.932% × | 0.14 · 18.096% × |
| Charge and energy | Kernel | 0.08658 · 29.054% × | 0.09759 · 11.76% × | 0.1776 · 18.008% × |
| Charge and energy | Quadratic | 0.08577 · 28.406% × | 0.09877 · 20.825% × | 0.1729 · 33.065% × |
| Dense fields | Tensor | 3.548 · 0.43138% | 9.334 · 0.38389% | 62.68 · 0.43638% |
| Dense fields | Sobol | 3.558 · 0.23253% | 9.319 · 0.3187% | 62.78 · 0.38709% |
| Dense fields | FFT | 2.777 · 0.89841% | 4.653 · 0.88867% | 32.33 · 0.98149% |
| Dense fields | FFT4 | 2.887 · 0.80631% | 4.938 · 0.79163% | 38.84 · 0.99983% |
| Dense fields | Delta | 2.826 · 0.8984% | 4.474 · 0.88845% | 32.6 · 0.98139% |
| Dense fields | Delta4 | 2.947 · 0.80657% | 5.069 · 0.79168% | 39.3 · 0.99959% |
| Dense fields | Real | 1.731 · 0.89337% | 3.589 · 0.90203% | 286 · 0.90168% |
| Dense fields | Rank4 | 5.915 · 0.80572% | 29.6 · 0.77252% | 118 · 0.83538% |
| Dense fields | Lin | 2.48 · 24.306% × | 2.487 · 20.547% × | 9.924 · 24.153% × |
| Dense fields | Affine | 0.1118 · 77.019% × | 0.1701 · 56.612% × | 5.985 · 147.05% × |
| Dense fields | Kernel | 0.1169 · 71.224% × | 0.1566 · 50.549% × | 5.989 · 141.14% × |
| Dense fields | Quadratic | 0.1105 · 53.632% × | 0.1723 · 41.195% × | 5.985 · 80.908% × |

#### Batch

| Output | Method | 2D ms · worst | 4D ms · worst | 6D ms · worst |
|---|---|---|---|---|
| Native state | Tensor | 0.06643 · 0.31655% | 0.5177 · 0.38389% | 41.53 · 0.43279% |
| Native state | Sobol | 0.06655 · 0.23253% | 0.5191 · 0.3187% | 41.51 · 0.38709% |
| Native state | FFT | 0.03542 · 0.98513% | 0.17 · 0.96504% | 23.02 · 0.99848% |
| Native state | FFT4 | 0.03875 · 0.9486% | 0.2194 · 0.8518% | 27.86 · 0.97406% |
| Native state | Delta | 0.03597 · 0.98495% | 0.172 · 0.96313% | 23.2 · 0.99645% |
| Native state | Delta4 | 0.03949 · 0.95631% | 0.2228 · 0.86787% | 28 · 0.99603% |
| Native state | Real | 0.02022 · 0.98898% | 0.3127 · 0.97731% | 218.8 · 0.9613% |
| Native state | Rank4 | 0.1012 · 0.9484% | 7.738 · 0.85131% | 95.91 · 0.97464% |
| Native state | Lin | 0.03658 · 24.306% × | 0.04343 · 20.547% × | 0.3056 · 24.153% × |
| Native state | Affine | 0.001009 · 64.601% × | 0.002178 · 45.613% × | 0.3037 · 128.21% × |
| Native state | Kernel | 0.001318 · 47.3% × | 0.00213 · 38.03% × | 0.3051 · 120.92% × |
| Native state | Quadratic | 0.0009044 · 40.113% × | 0.002642 · 35.105% × | 0.3032 · 68.582% × |
| Charge and energy | Tensor | 0.06708 · 0.27583% | 0.5165 · 0.21344% | 41.94 · 0.30398% |
| Charge and energy | Sobol | 0.06713 · 0.3382% | 0.5164 · 0.45163% | 41.87 · 0.499% |
| Charge and energy | FFT | 0.03984 · 0.98145% | 0.1385 · 0.92886% | 14.02 · 0.95056% |
| Charge and energy | FFT4 | 0.0447 · 0.9987% | 0.1931 · 0.72331% | 20.65 · 0.71124% |
| Charge and energy | Delta | 0.04044 · 0.98147% | 0.1407 · 0.95427% | 14.1 · 0.9947% |
| Charge and energy | Delta4 | 0.04572 · 0.99938% | 0.1952 · 0.93716% | 24.07 · 0.99709% |
| Charge and energy | Real | 0.02437 · 0.98214% | 0.1877 · 0.9035% | 34.94 · 0.91658% |
| Charge and energy | Rank4 | 0.1131 · 0.99865% | 3.986 · 0.72334% | 132.3 · 0.70759% |
| Charge and energy | Lin | 0.03801 · 6.6107% × | 0.01298 · 5.1935% × | 0.1936 · 4.4977% × |
| Charge and energy | Affine | 0.001273 · 28.289% × | 0.001507 · 13.932% × | 0.005867 · 18.096% × |
| Charge and energy | Kernel | 0.001287 · 29.054% × | 0.001444 · 11.76% × | 0.003667 · 18.008% × |
| Charge and energy | Quadratic | 0.001249 · 28.406% × | 0.001447 · 20.825% × | 0.006059 · 33.065% × |
| Dense fields | Tensor | 0.06658 · 0.43138% | 0.5277 · 0.38389% | 44.27 · 0.43638% |
| Dense fields | Sobol | 0.06674 · 0.23253% | 0.5278 · 0.3187% | 44.27 · 0.38709% |
| Dense fields | FFT | 0.04369 · 0.89863% | 0.2191 · 0.88872% | 29.96 · 0.98147% |
| Dense fields | FFT4 | 0.04467 · 0.80656% | 0.2618 · 0.79169% | 36.03 · 0.99987% |
| Dense fields | Delta | 0.04405 · 0.8984% | 0.2228 · 0.88837% | 30.15 · 0.9814% |
| Dense fields | Delta4 | 0.0462 · 0.80657% | 0.2637 · 0.79172% | 36.26 · 0.99959% |
| Dense fields | Real | 0.02718 · 0.89236% | 0.3847 · 0.95191% | 272.9 · 0.90186% |
| Dense fields | Rank4 | 0.1155 · 0.80553% | 8.629 · 0.79154% | 133.6 · 0.75576% |
| Dense fields | Lin | 0.0382 · 24.306% × | 0.06649 · 20.547% × | 8.727 · 24.153% × |
| Dense fields | Affine | 0.001997 · 77.019% × | 0.02182 · 56.612% × | 5.951 · 147.05% × |
| Dense fields | Kernel | 0.00213 · 71.224% × | 0.01527 · 50.549% × | 5.961 · 141.14% × |
| Dense fields | Quadratic | 0.001963 · 53.632% × | 0.01507 · 41.194% × | 5.949 · 80.908% × |

### Does precision change the conclusion?

Allowing single precision matters. If the grids also have to use double precision, the 6D batched ratio becomes 1.232× [1.220, 1.240] for dense output and 1.100× [1.094, 1.101] for state. The charge-and-energy ratio remains below unity at 0.668× [0.664, 0.669]. At equal batch size the double-only dense ratio is 1.050× [1.049, 1.054]. These are post hoc restrictions on the measured menu. The requested comparison permits both precisions wherever they pass.

The last columns give tensor-product solver payback queries against the double-only winner, using the two offline budgets defined below. A dash indicates no payback.

| Output | Run | Dimensions | Double grid / sides / steps | Batch | ms | Worst | Grid / Tensor | Rebuild | Search |
|---|---|---|---|---|---|---|---|---|---|
| Charge and energy | Paired batches | 6 | FFT f64 / 8 × 20 / 12 | 2 | 32.72 | 0.94975% | 0.621× [0.620, 0.624] | — | — |
| Charge and energy | One query | 2 | Real f64 / 16 × 24 / 11 | 1 | 1.58 | 0.98221% | 0.443× [0.442, 0.445] | — | — |
| Charge and energy | One query | 4 | Real f64 / 12 × 20 / 11 | 1 | 3.309 | 0.98654% | 0.353× [0.352, 0.354] | — | — |
| Charge and energy | One query | 6 | FFT f64 / 8 × 20 / 12 | 1 | 34.81 | 0.94975% | 0.574× [0.573, 0.574] | — | — |
| Charge and energy | Batch | 2 | Real f64 / 16 × 28 / 11 | 64 | 0.02862 | 0.9808% | 0.427× [0.418, 0.445] | — | — |
| Charge and energy | Batch | 4 | FFT f64 / 8 × 20 / 12 | 64 | 0.2146 | 0.92787% | 0.415× [0.415, 0.425] | — | — |
| Charge and energy | Batch | 6 | FFT f64 / 8 × 20 / 12 | 64 | 28.01 | 0.94975% | 0.668× [0.664, 0.669] | — | — |
| Dense fields | Paired batches | 6 | FFT f64 / 8 × 24 / 12 | 2 | 57.1 | 0.98158% | 1.050× [1.049, 1.054] | 8,300 | 119,799 |
| Dense fields | One query | 2 | Real f64 / 16 × 32 / 12 | 1 | 1.79 | 0.89236% | 0.505× [0.498, 0.517] | — | — |
| Dense fields | One query | 4 | Real f64 / 10 × 28 / 13 | 1 | 3.876 | 0.95016% | 0.415× [0.414, 0.419] | — | — |
| Dense fields | One query | 6 | FFT f64 / 8 × 24 / 12 | 1 | 61.43 | 0.98158% | 0.980× [0.978, 0.983] | — | — |
| Dense fields | Batch | 2 | Real f64 / 16 × 32 / 12 | 64 | 0.02718 | 0.89236% | 0.408× [0.400, 0.486] | — | — |
| Dense fields | Batch | 4 | FFT f64 / 10 × 24 / 12 | 64 | 0.4085 | 0.88848% | 0.774× [0.773, 0.776] | — | — |
| Dense fields | Batch | 6 | FFT f64 / 8 × 24 / 12 | 4 | 54.55 | 0.98158% | 1.232× [1.220, 1.240] | 2,177 | 31,422 |
| Native state | Paired batches | 6 | FFT f64 / 8 × 24 / 47 | 2 | 50.12 | 0.99859% | 0.950× [0.949, 0.953] | — | — |
| Native state | One query | 2 | Real f64 / 16 × 32 / 40 | 1 | 1.359 | 0.98756% | 0.388× [0.386, 0.391] | — | — |
| Native state | One query | 4 | Real f64 / 10 × 28 / 43 | 1 | 3.044 | 0.99865% | 0.327× [0.327, 0.329] | — | — |
| Native state | One query | 6 | FFT f64 / 8 × 24 / 47 | 1 | 54.85 | 0.99859% | 0.903× [0.902, 0.904] | — | — |
| Native state | Batch | 2 | Real f64 / 16 × 32 / 40 | 64 | 0.02112 | 0.98756% | 0.318× [0.313, 0.485] | — | — |
| Native state | Batch | 4 | FFT f64 / 10 × 24 / 40 | 64 | 0.318 | 0.96492% | 0.614× [0.613, 0.615] | — | — |
| Native state | Batch | 6 | FFT f64 / 8 × 24 / 47 | 32 | 45.7 | 0.99859% | 1.100× [1.094, 1.101] | 5,370 | 77,513 |

### What batching changes

The launch column times a single compiled addition to the input on the GPU. The CPU comparison is the same initialized product solver march under JIT on the host of the allocated GPU. The samples agree. Wall time includes synchronization. A change with batching can reflect fixed costs or more effective use of the device. It cannot isolate dispatch by itself.


| Dimensions | Rule | Final worst | Launch ms | CPU ms | GPU single ms | Batch | GPU ms per query | Single / batched |
|---|---|---|---|---|---|---|---|---|
| 2 | Tensor | 0.31655% | 0.05288 | 1.057 | 3.5 | 64 | 0.06643 | 52.7× |
| 2 | Sobol | 0.23253% | 0.05288 | 1.072 | 3.512 | 64 | 0.06655 | 52.8× |
| 4 | Tensor | 0.38389% | 0.0534 | 73.2 | 9.303 | 64 | 0.5177 | 18× |
| 4 | Sobol | 0.3187% | 0.0534 | 73.68 | 9.31 | 64 | 0.5191 | 17.9× |
| 6 | Tensor | 0.43279% | 0.05367 | 9586 | 60.71 | 64 | 41.53 | 1.46× |
| 6 | Sobol | 0.38709% | 0.05367 | 9623 | 60.61 | 64 | 41.51 | 1.46× |

From 2D through 6D, batching improved tensor state throughput by 52.7× → 18× → 1.46× and grid throughput by 64.3× → 16.6× → 1.2×. Treat 2D single queries as overhead-bound. The CPU product solver is faster there and batching removes most of the per-query cost. The 4D timings also depend strongly on amortizing fixed costs and using the GPU efficiently. The 6D march gains much less from batching and is dominated by work on large arrays. The launch measurement is a scale check. We do not subtract it from any time.

### Upfront cost and payback

We regenerated the training fields and refit the frozen basis in the timing job. The covariance agrees with the archived fit. Rebuild includes those operations and static operator assembly. These are elapsed seconds, including first-use compilation where incurred. Online timing uses the originally frozen basis.


| Dimensions | Data s | Fit s | Tensor assembly s | Tensor rebuild s | Sobol rebuild s |
|---|---|---|---|---|---|
| 2 | 0.8395 | 0.4608 | 0.001989 | 1.302 | 1.304 |
| 4 | 1.664 | 1.162 | 0.002091 | 2.828 | 2.83 |
| 6 | 20.61 | 1.763 | 0.002411 | 22.38 | 22.38 |

Payback assumes repeated queries of the same kind. Divide offline cost by the measured per-query saving and round up. A dash means no positive saving at equal error. Search charges the full expanded development exercise, including reference checks, in place of the rebuild. This is a budget estimate from a separate allocation. Neither estimate includes earlier discarded architectures or deployment overhead.

Neither product solver has a finite payback against the best eligible grid in any of the 21 primary and equal-batch comparisons. This applies only to the earlier untuned configuration. The double-only sensitivity above is a separate calculation.

### How much each quantity grew

The table follows the primary tensor configuration. Growth factors use the preceding eligible level or the lowest dimension as shown. The full menu also tabulates time growth separately by comparator.


| Quantity | 2D | 4D | 6D | 4D / 2D | 6D / 4D | 6D / 2D |
|---|---|---|---|---|---|---|
| Width | 256 | 20,736 | 1,728,000 | 81× | 83.3× | 6,750× |
| Position rank | 16 | 144 | 1,000 | 9× | 6.94× | 62.5× |
| Velocity rank | 16 | 144 | 1,728 | 9× | 12× | 108× |
| Tensor sites | 24 | 400 | 8,000 | 16.7× | 20× | 333× |
| Sobol visits | 64 | 64 | 64 | 1× | 1× | 1× |
| Training cases | 24 | 24 | 24 | 1× | 1× | 1× |
| Training values | 92,160 | 25,165,824 | 2,293,235,712 | 273× | 91.1× | 24,883× |
| Tensor rebuild s | 1.302 | 2.828 | 22.38 | 2.17× | 7.91× | 17.2× |
| Native state · One query · product solver ms | 3.5 | 9.303 | 60.71 | 2.66× | 6.53× | 17.3× |
| Native state · One query · grid ms | 1.301 | 2.825 | 27.7 | 2.17× | 9.81× | 21.3× |
| Native state · One query · ratio | 0.3716 | 0.3036 | 0.4562 | 0.817× | 1.5× | 1.23× |
| Native state · Batch · product solver ms | 0.06643 | 0.5177 | 41.53 | 7.79× | 80.2× | 625× |
| Native state · Batch · grid ms | 0.02022 | 0.17 | 23.02 | 8.41× | 135× | 1,138× |
| Native state · Batch · ratio | 0.3044 | 0.3284 | 0.5544 | 1.08× | 1.69× | 1.82× |
| Charge and energy · One query · product solver ms | 3.57 | 9.384 | 60.68 | 2.63× | 6.47× | 17× |
| Charge and energy · One query · grid ms | 1.495 | 2.864 | 18.23 | 1.92× | 6.37× | 12.2× |
| Charge and energy · One query · ratio | 0.4187 | 0.3052 | 0.3005 | 0.729× | 0.984× | 0.718× |
| Charge and energy · Batch · product solver ms | 0.06708 | 0.5165 | 41.94 | 7.7× | 81.2× | 625× |
| Charge and energy · Batch · grid ms | 0.02437 | 0.1385 | 14.02 | 5.68× | 101× | 575× |
| Charge and energy · Batch · ratio | 0.3633 | 0.2681 | 0.3342 | 0.738× | 1.25× | 0.92× |
| Dense fields · One query · product solver ms | 3.548 | 9.334 | 62.68 | 2.63× | 6.71× | 17.7× |
| Dense fields · One query · grid ms | 1.731 | 3.589 | 32.33 | 2.07× | 9.01× | 18.7× |
| Dense fields · One query · ratio | 0.488 | 0.3845 | 0.5159 | 0.788× | 1.34× | 1.06× |
| Dense fields · Batch · product solver ms | 0.06658 | 0.5277 | 44.27 | 7.93× | 83.9× | 665× |
| Dense fields · Batch · grid ms | 0.02718 | 0.2191 | 29.96 | 8.06× | 137× | 1,102× |
| Dense fields · Batch · ratio | 0.4083 | 0.4152 | 0.6768 | 1.02× | 1.63× | 1.66× |

### Why a smaller state did not guarantee a speedup


| Batched output | Dimensions | Product coefficients | Grid solver | Grid cells | Cells / coefficients |
|---|---|---|---|---|---|
| Charge and energy | 2 | 256 | Real | 384 | 1.5× |
| Charge and energy | 4 | 20,736 | FFT | 25,600 | 1.23× |
| Charge and energy | 6 | 1,728,000 | FFT | 4,096,000 | 2.37× |
| Dense fields | 2 | 256 | Real | 512 | 2× |
| Dense fields | 4 | 20,736 | FFT | 57,600 | 2.78× |
| Dense fields | 6 | 1,728,000 | FFT | 7,077,888 | 4.1× |

The product solver compresses velocity, yet still evolves a full spatial grid times a product velocity basis. It applies dense matrices along each axis at every Runge–Kutta stage. The winning grids use local stencils or Fourier shifts and can run in single precision. The degree of compression alone does not predict elapsed time. A small fixed Sobol budget works here because the projected operators use marginal integrals. It gives no evidence that a general coupled phase-space quadrature would scale the same way. The test rejects the three specific interpolation baselines. It cannot exclude a better surrogate. The results describe a fixed output size and a short test cohort. They leave scaling with resolution, alternative time integration for the product solver and late saturation open.

### Replay of the wider test

Timing job 8494166 rejected all 876 case swaps and 596 time shifts. The largest scaled replay gap was 4.85e-15. NumPy recomputed charge errors and field energy. SciPy and NumPy reconstructed product solver samples from the position slices and velocity factors. Fixed-subset errors use raw reference samples. Full distribution norms rely on the job’s saved block sums. A separate reduction of raw timing arrays and job errors reproduced 126 ratios and intervals across both product solver rules, the full grid menu and each precision separately. The first replay stopped when the energy check tried to scale a decoded JSON list. Converting it to a NumPy array fixed the reader. No scores or tolerances changed.


## Three reduced models on the same wide family

We retained the earlier family, four output times and all reference meshes. The same test inputs had already been measured in the preceding study. Their earlier results and the verifier’s estimates were known. All model fitting, rank selection and step bisection in this follow-up used training and development only. We froze the resulting settings and hashes before rerunning the test cohort. This is a controlled repeat on known cases.

### Representation and evolution

We regenerated the full training fields and measured the span on 24 development cases per dimension. With 24 runs and all 96 training snapshots the best possible global errors were 1.5994% → 19.223% → 29.681%. The fit uses the target-grid norm and permits independent coefficients at each output time. The diagnostic factor ranks test a different space. They combine any retained position mode with any retained joint velocity mode.


| Dimensions | Job tag | Inputs | Global span floor | Diagnostic ranks | Factor floor | Selected ranks | Unknowns | Selected floor | Worst rollout |
|---|---|---|---|---|---|---|---|---|---|
| 2 | xFit1 | 8 | 1.5994% | 16 × 16 | 1.825e-06% | 14 × 16 | 224 | 0.48221% | 0.82363% |
| 4 | xPlus2 | 12 | 19.223% | 64 × 64 | 0.32545% | 48 × 64 | 3,072 | 0.883% | 0.9851% |
| 6 | xLong3 | 16 | 29.681% | 128 × 256 | 0.47792% | 112 × 192 | 21,504 | 0.68951% | 0.90124% |

The first diagnostic factor space has enough directions to span the full requested 16 by 16 output. Its near-zero floor is numerical roundoff. These floors use target-grid samples with a free fit at every time. Different projection meshes and rank pairs need not reproduce the earlier verifier estimates. The six-dimensional training mesh here is 12 by 24 per pair.

Floors refer to the distribution at the requested side. Rollout also checks both observables at 64 total steps in double precision. We selected the smallest passing number of factor coefficients on the registered rank menu. We skipped ranks whose projection alone failed. The velocity basis contains the constant for charge conservation.

### How many global functions suffice?

For each training size the first two rollout columns describe the largest available rank. The next columns give the first tested rank meeting the projection target alone and the first passing all rollout targets. A dash means no pass. The complete rank curves are in the [development record](THREE-MENU.md).


| Dimensions | Runs | Snapshots | Rank cap | Floor at cap | Dense at cap | Common at cap | First floor pass | First rollout pass | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 24 | 96 | 96 | 1.5994% | 10.909% | 11.424% | — | — | 9.862 |
| 2 | 96 | 384 | 373 | 4.2147e-06% | 0.066035% | 0.068538% | 128 | 192 | 12.96 |
| 2 | 384 | 1,536 | 571 | 2.581e-06% | 0.0065104% | 0.0084922% | 128 | 160 | 19.31 |
| 4 | 24 | 96 | 96 | 19.223% | 224.98% | 603.47% | — | — | 15.13 |
| 4 | 96 | 384 | 384 | 4.17% | 127.46% | 198.17% | — | — | 19.2 |
| 4 | 384 | 1,536 | 1,536 | 0.67222% | 1.654% | 1.8205% | 1024 | — | 29.07 |
| 4 | 768 | 3,072 | 3,072 | 0.1984% | 0.43657% | 0.50949% | 1024 | 2048 | 41.99 |
| 4 | 1536 | 6,144 | 6,144 | 0.044441% | 0.11226% | 0.12272% | 768 | 2048 | 67.27 |
| 6 | 24 | 96 | 96 | 29.679% | 92.097% | 244.38% | — | — | 61.56 |
| 6 | 96 | 384 | 384 | 8.5341% | 707.6% | 6073.7% | — | — | 165.7 |
| 6 | 384 | 1,536 | 1,536 | 2.6465% | 30.415% | 37.123% | — | — | 585.2 |
| 6 | 768 | 3,072 | 3,072 | 1.0797% | 3.9166% | 6.5339% | — | — | 1148 |
| 6 | 1536 | 6,144 | 6,144 | 0.46609% | 1.9139% | 1.3343% | 2048 | — | 2288 |

The global POD surrogate orders phase-space POD functions in a fixed support learned from the initial training cohort. Each derivative evaluation expands the global vector in this larger space. Those costs are included even though the expanded entries are not independent dynamical unknowns. Increasing the training set refits the global functions within that support. Its floor can differ from the unrestricted training span. The factor and global methods project the full transport equation, retaining field coupling. Spatial differentiation and Poisson use periodic Fourier operators. The force on equilibrium uses integration by parts. The factor method advances a matrix of coefficients. The global method advances one vector, expanding it in the support and projecting the derivative at each stage.

$$h(x,v,t)=X(x)^{\mathsf T}A(t)V(v),\qquad A(t)=\sum_{i=1}^{R}c_i(t)C_i\quad\text{for the global POD surrogate}.$$

Here the departure from equilibrium is $h$, the learned position and velocity modes are $X$ and $V$, and the fixed matrices $C_i$ represent entire phase-space functions. A global update can still be expensive even for a short vector. The compact factor model evolves every entry of $A$ independently. The product method instead has a spatial grid and separate per-axis velocity modes.

### Development step choices

The final-state column counts total RK4 steps. The other columns count steps per output interval. Joint requires the full trajectories and both observables at the same step count. The last column checks the original 64 total steps before bisection. Each service uses its own integer bisection down to an adjacent miss. In both precisions we used the representation selected by the double-precision sweep.


| Dimensions | Model | Bits | Final | Common | Dense | Joint | Original worst |
|---|---|---|---|---|---|---|---|
| 2 | Product | 32 | 14 | 4 | 4 | 4 | 0.68633% |
| 2 | Product | 64 | 14 | 4 | 4 | 4 | 0.68633% |
| 2 | Factor_14_16 | 32 | 14 | 4 | 4 | 4 | 0.82363% |
| 2 | Factor_14_16 | 64 | 14 | 4 | 4 | 4 | 0.82363% |
| 2 | Global_96_192 | 32 | 14 | 4 | 4 | 4 | 0.60137% |
| 2 | Global_96_192 | 64 | 14 | 4 | 4 | 4 | 0.60139% |
| 2 | Global_384_160 | 32 | 16 | 4 | 4 | 4 | 0.87805% |
| 2 | Global_384_160 | 64 | 16 | 4 | 4 | 4 | 0.87803% |
| 4 | Product | 32 | 13 | 4 | 4 | 4 | 0.7183% |
| 4 | Product | 64 | 13 | 4 | 4 | 4 | 0.71831% |
| 4 | Factor_48_64 | 32 | 18 | 4 | 5 | 5 | 0.9851% |
| 4 | Factor_48_64 | 64 | 18 | 4 | 5 | 5 | 0.9851% |
| 4 | Global_768_2048 | 32 | 13 | 4 | 4 | 4 | 0.85734% |
| 4 | Global_768_2048 | 64 | 13 | 4 | 4 | 4 | 0.85734% |
| 4 | Global_1536_2048 | 32 | 13 | 4 | 4 | 4 | 0.85684% |
| 4 | Global_1536_2048 | 64 | 13 | 4 | 4 | 4 | 0.85683% |
| 6 | Product | 32 | 13 | 4 | 4 | 4 | 0.91515% |
| 6 | Product | 64 | 13 | 4 | 4 | 4 | 0.91512% |
| 6 | Factor_112_192 | 32 | 14 | 4 | 4 | 4 | 0.90124% |
| 6 | Factor_112_192 | 64 | 14 | 4 | 4 | 4 | 0.90124% |

### Paired benchmark

All 932 settings come from the same allocation. The primary batch is 2, matching every solver and dimension under the earlier memory rule. We use both disjoint pairs. We also measure one input per call everywhere and batches of 64 where all candidates fit. Batches repeat the same test inputs. The tables show medians per query, worst errors, and the number of unknowns evolved. Grid unknowns count cells. The smaller global vector still incurs expansion and projection costs.

Final state includes initialization and evolution, with reconstruction for scoring outside the clock. Common returns charge relative to neutrality and mean electric energy at every output. Dense returns all phase-space fields. The error is the worst normalized perturbation error for distribution outputs. For common output it is the larger peak discrepancy in charge or energy divided by the respective peak reference norm. W4 and W5 define the identical reference and service grids. Each measured configuration must pass all cases for its service.

The grid menu reuses the prior bracketed sources and step counts, including float32 and float64. Each reduced model uses frozen development counts. The fastest passing precision is selected per method and service. The global row also selects among passing training budgets. This finite search on the reused cases favors selection among many candidates. Ratios use 2,000 paired bootstrap draws with seed 20261211. Single calls resample cases. Batches resample timing repetitions, holding the mix fixed. Intervals span the central 95% and repeat selection among measured settings. They do not predict the error on a fresh population.

Settings list method, two sizes, precision in bits and steps. For a grid use position and velocity side. For Product use position side and velocity rank per axis. For Factor use position and joint velocity rank. For Global use rank and training runs. Counts cover the full march for state and one interval for other outputs. The pair and single winners can differ. The [complete menu](THREE-MENU.md) records both and all failed settings.

### 2 dimensions

![Per-query cost at equal batch size](figures/three_2d.png)


| Output | Method | Runs | Unknowns | Pair setting | Worst | Pair ms | Grid / method | Single ms | Single worst |
|---|---|---|---|---|---|---|---|---|---|
| Final state | Product | 24 | 256 | Product_16_16_32_14 | 0.57644% | 0.5355 | 1.186× [1.173, 1.562] | 1.182 | 0.57644% |
| Final state | Factor | 24 | 224 | Factor_14_16_32_14 | 0.47259% | 0.4389 | 1.447× [1.427, 1.933] | 0.6541 | 0.47254% |
| Final state | Global | 96 | 192 | Global_192_96_64_14 | 0.45127% | 0.7915 | 0.802× [0.787, 1.092] | 1.012 | 0.45123% |
| Final state | Grid | 0 | 512 | Real_16_32_32_40 | 0.98898% | 0.6349 | 1.000× [1.000, 1.000] | 1.27 | 0.98898% |
| Charge + energy | Product | 24 | 256 | Product_16_16_32_4 | 0.63841% | 0.6434 | 1.235× [1.177, 1.239] | 1.401 | 0.63848% |
| Charge + energy | Factor | 24 | 224 | Factor_14_16_64_4 | 0.47788% | 0.541 | 1.469× [1.441, 1.481] | 0.8358 | 0.47772% |
| Charge + energy | Global | 96 | 192 | Global_192_96_64_4 | 0.45075% | 0.9415 | 0.844× [0.839, 0.850] | 1.221 | 0.3692% |
| Charge + energy | Grid | 0 | 384 | Real_16_24_64_11 | 0.98221% | 0.7949 | 1.000× [1.000, 1.000] | 1.483 | 0.98015% |
| Dense distribution | Product | 24 | 256 | Product_16_16_32_4 | 0.55177% | 0.6387 | 1.329× [1.320, 1.671] | 1.397 | 0.55184% |
| Dense distribution | Factor | 24 | 224 | Factor_14_16_64_4 | 0.34701% | 0.5265 | 1.612× [1.594, 2.068] | 0.801 | 0.34697% |
| Dense distribution | Global | 384 | 160 | Global_160_384_32_4 | 0.37579% | 0.9285 | 0.914× [0.906, 1.178] | 1.198 | 0.29539% |
| Dense distribution | Grid | 0 | 512 | Real_16_32_32_12 | 0.89337% | 0.8487 | 1.000× [1.000, 1.000] | 1.701 | 0.89337% |

### 4 dimensions

![Per-query cost at equal batch size](figures/three_4d.png)


| Output | Method | Runs | Unknowns | Pair setting | Worst | Pair ms | Grid / method | Single ms | Single worst |
|---|---|---|---|---|---|---|---|---|---|
| Final state | Product | 24 | 20,736 | Product_12_12_32_13 | 0.66559% | 1.132 | 1.402× [1.254, 1.403] | 2.182 | 0.66557% |
| Final state | Factor | 24 | 3,072 | Factor_48_64_32_18 | 0.3335% | 1.076 | 1.475× [1.467, 1.476] | 1.721 | 0.33356% |
| Final state | Global | 1536 | 2,048 | Global_2048_1536_32_13 | 0.62091% | 4.076 | 0.389× [0.383, 0.390] | 6.221 | 0.62993% |
| Final state | Grid | 0 | 78,400 | Real_10_28_32_44 | 0.97731% | 1.587 | 1.000× [1.000, 1.000] | 2.829 | 0.98042% |
| Charge + energy | Product | 24 | 20,736 | Product_12_12_32_4 | 0.52674% | 1.429 | 1.109× [1.093, 1.115] | 2.748 | 0.5267% |
| Charge + energy | Factor | 24 | 3,072 | Factor_48_64_32_4 | 0.43499% | 1.021 | 1.551× [1.516, 1.669] | 1.655 | 0.4351% |
| Charge + energy | Global | 1536 | 2,048 | Global_2048_1536_32_4 | 0.4357% | 5.08 | 0.312× [0.307, 0.338] | 7.793 | 0.47829% |
| Charge + energy | Grid | 0 | 57,600 | Real_12_20_32_11 | 0.98764% | 1.584 | 1.000× [1.000, 1.000] | 2.907 | 0.98739% |
| Dense distribution | Product | 24 | 20,736 | Product_12_12_32_4 | 0.42925% | 1.412 | 1.387× [1.253, 1.394] | 2.719 | 0.42924% |
| Dense distribution | Factor | 24 | 3,072 | Factor_48_64_64_5 | 0.3111% | 1.231 | 1.592× [1.572, 1.607] | 1.971 | 0.3111% |
| Dense distribution | Global | 1536 | 2,048 | Global_2048_1536_32_4 | 0.49447% | 5.066 | 0.387× [0.378, 0.387] | 7.757 | 0.49095% |
| Dense distribution | Grid | 0 | 78,400 | Real_10_28_32_13 | 0.95191% | 1.959 | 1.000× [1.000, 1.000] | 3.601 | 0.90203% |

### 6 dimensions

![Per-query cost at equal batch size](figures/three_6d.png)


| Output | Method | Runs | Unknowns | Pair setting | Worst | Pair ms | Grid / method | Single ms | Single worst |
|---|---|---|---|---|---|---|---|---|---|
| Final state | Product | 24 | 1,728,000 | Product_10_12_32_13 | 0.81019% | 8.222 | 3.291× [3.277, 3.305] | 9.977 | 0.81015% |
| Final state | Factor | 24 | 21,504 | Factor_112_192_32_14 | 0.89132% | 2.779 | 9.736× [9.187, 9.750] | 3.533 | 0.89135% |
| Final state | Global | 1536 | 6,144 | Joint miss | — | — | — | — | — |
| Final state | Grid | 0 | 7,077,888 | FFT_8_24_32_47 | 0.99846% | 27.06 | 1.000× [1.000, 1.000] | 27.98 | 0.99845% |
| Charge + energy | Product | 24 | 1,728,000 | Product_10_12_32_4 | 0.52543% | 10.22 | 1.669× [1.656, 1.671] | 12.42 | 0.5254% |
| Charge + energy | Factor | 24 | 21,504 | Factor_112_192_32_4 | 0.44727% | 3.286 | 5.193× [4.958, 5.248] | 4.215 | 0.44722% |
| Charge + energy | Global | 1536 | 6,144 | Joint miss | — | — | — | — | — |
| Charge + energy | Grid | 0 | 4,096,000 | FFT_8_20_32_12 | 0.95045% | 17.07 | 1.000× [1.000, 1.000] | 18.49 | 0.9506% |
| Dense distribution | Product | 24 | 1,728,000 | Product_10_12_32_4 | 0.5439% | 11.11 | 2.909× [2.904, 2.923] | 13.39 | 0.54387% |
| Dense distribution | Factor | 24 | 21,504 | Factor_112_192_32_4 | 0.81954% | 3.949 | 8.188× [7.816, 8.211] | 4.97 | 0.81956% |
| Dense distribution | Global | 1536 | 6,144 | Joint miss | — | — | — | — | — |
| Dense distribution | Grid | 0 | 7,077,888 | FFT_8_24_32_12 | 0.98152% | 32.33 | 1.000× [1.000, 1.000] | 32.62 | 0.98149% |

### Larger equal batches

Every solver fits the larger batch in the first two dimensions tested. The largest six-dimensional source limits the common batch under the memory rule. Each batch repeats the same cases.

| Dimensions | Output | Method | Unknowns | ms per query | Worst | Grid / method |
|---|---|---|---|---|---|---|
| 2 | Final state | Product | 256 | 0.01839 | 0.57644% | 1.091× [1.085, 1.383] |
| 2 | Final state | Factor | 224 | 0.01559 | 0.47262% | 1.288× [1.273, 1.695] |
| 2 | Final state | Global | 192 | 0.02831 | 0.45127% | 0.709× [0.695, 0.952] |
| 2 | Final state | Grid | 512 | 0.02007 | 0.98898% | 1.000× [1.000, 1.000] |
| 2 | Charge + energy | Product | 256 | 0.02232 | 0.63841% | 1.097× [1.081, 1.136] |
| 2 | Charge + energy | Factor | 224 | 0.01884 | 0.47788% | 1.299× [1.285, 1.409] |
| 2 | Charge + energy | Global | 192 | 0.03365 | 0.45075% | 0.727× [0.717, 0.819] |
| 2 | Charge + energy | Grid | 384 | 0.02448 | 0.98214% | 1.000× [1.000, 1.000] |
| 2 | Dense distribution | Product | 256 | 0.02209 | 0.55177% | 1.223× [1.208, 1.240] |
| 2 | Dense distribution | Factor | 224 | 0.01858 | 0.34701% | 1.453× [1.447, 1.832] |
| 2 | Dense distribution | Global | 160 | 0.03307 | 0.37567% | 0.817× [0.812, 1.043] |
| 2 | Dense distribution | Grid | 512 | 0.02701 | 0.89236% | 1.000× [1.000, 1.000] |
| 4 | Final state | Product | 20,736 | 0.08703 | 0.66559% | 1.990× [1.971, 1.995] |
| 4 | Final state | Factor | 3,072 | 0.08284 | 0.3335% | 2.090× [2.043, 2.091] |
| 4 | Final state | Global | 2,048 | 0.3817 | 0.62091% | 0.454× [0.452, 0.454] |
| 4 | Final state | Grid | 57,600 | 0.1731 | 0.96504% | 1.000× [1.000, 1.000] |
| 4 | Charge + energy | Product | 20,736 | 0.1078 | 0.52674% | 1.326× [1.322, 1.329] |
| 4 | Charge + energy | Factor | 3,072 | 0.07636 | 0.43507% | 1.872× [1.843, 1.888] |
| 4 | Charge + energy | Global | 2,048 | 0.4783 | 0.43573% | 0.299× [0.296, 0.300] |
| 4 | Charge + energy | Grid | 25,600 | 0.1429 | 0.92886% | 1.000× [1.000, 1.000] |
| 4 | Dense distribution | Product | 20,736 | 0.1125 | 0.42925% | 1.990× [1.973, 1.993] |
| 4 | Dense distribution | Factor | 3,072 | 0.09571 | 0.31106% | 2.339× [2.315, 2.370] |
| 4 | Dense distribution | Global | 2,048 | 0.4795 | 0.49448% | 0.467× [0.465, 0.469] |
| 4 | Dense distribution | Grid | 57,600 | 0.2238 | 0.88872% | 1.000× [1.000, 1.000] |

### What grows with dimension

Each sequence goes from lowest to highest dimension. Equal pairs determine the selected settings. Setup is the measured cost of data generation and fitting, including operator construction and first-use compilation where incurred. Global setup includes the initial joint support plus the indicated training prefix and final global fit. It excludes discarded smaller global fits. Setup times are budgets from the development jobs. Grid methods need no training. We exclude static solver setup and JIT compilation from online clocks on both sides.


| Output | Method | Unknowns | ms per query | Training runs | Setup s |
|---|---|---|---|---|---|
| Final state | Product | 256 → 20,736 → 1,728,000 | 0.5355 → 1.132 → 8.222 | 24 → 24 → 24 | 1.335 → 2.282 → 41.14 |
| Final state | Factor | 224 → 3,072 → 21,504 | 0.4389 → 1.076 → 2.779 | 24 → 24 → 24 | 7.541 → 12.46 → 58.61 |
| Final state | Global | 192 → 2,048 → — | 0.7915 → 4.076 → — | 96 → 1,536 → — | 12.96 → 67.27 → — |
| Final state | Grid | 512 → 78,400 → 7,077,888 | 0.6349 → 1.587 → 27.06 | 0 → 0 → 0 | No training |
| Charge + energy | Product | 256 → 20,736 → 1,728,000 | 0.6434 → 1.429 → 10.22 | 24 → 24 → 24 | 1.335 → 2.282 → 41.14 |
| Charge + energy | Factor | 224 → 3,072 → 21,504 | 0.541 → 1.021 → 3.286 | 24 → 24 → 24 | 7.541 → 12.46 → 58.61 |
| Charge + energy | Global | 192 → 2,048 → — | 0.9415 → 5.08 → — | 96 → 1,536 → — | 12.96 → 67.27 → — |
| Charge + energy | Grid | 384 → 57,600 → 4,096,000 | 0.7949 → 1.584 → 17.07 | 0 → 0 → 0 | No training |
| Dense distribution | Product | 256 → 20,736 → 1,728,000 | 0.6387 → 1.412 → 11.11 | 24 → 24 → 24 | 1.335 → 2.282 → 41.14 |
| Dense distribution | Factor | 224 → 3,072 → 21,504 | 0.5265 → 1.231 → 3.949 | 24 → 24 → 24 | 7.541 → 12.46 → 58.61 |
| Dense distribution | Global | 160 → 2,048 → — | 0.9285 → 5.066 → — | 384 → 1,536 → — | 19.31 → 67.27 → — |
| Dense distribution | Grid | 512 → 78,400 → 7,077,888 | 0.8487 → 1.959 → 32.33 | 0 → 0 → 0 | No training |

### Checks on the interpretation

At 6D the global POD surrogate with 1,536 training runs and 6,144 modes projects to 0.46609%. Its actual trajectory reaches 1.9139% dense error and 1.3343% common error. The best available coefficients can represent the snapshots. That does not guarantee accurate dynamics. At rank 384, the smaller cohort already showed instability with 707.6% dense error. Every stage pays for the full factor derivative and two matrix-vector products with a 6,144 × 61,440 matrix. The independent verifier reports final errors 0.9195% → 0.9186% → 0.9431% for 64 → 32 → 16 steps and little precision sensitivity. These final-frame checks argue against time step or roundoff as the explanation for the trajectory miss. They cannot identify a unique closure error. No larger global POD surrogate was tested.

Two clean development allocations agreed on the product solver’s joint threshold in 6D. With 16 total steps the worst error was 0.97457%. At 12 steps one case already missed at 1.1486%. We therefore used the measured thresholds in place of extrapolating an earlier CPU estimate. The original timing conclusion was specific to its fixed double-precision step count.

In single queries the lowest-dimensional global POD surrogate does beat the grid for state, common and dense outputs, by 1.255× → 1.214× → 1.420×. In pairs the corresponding ratios fall to 0.802× → 0.844× → 0.914×. Its dense pair interval includes equality. These short calls are sensitive to GPU overhead. The fastest method can change with the batch size. The single-query and batch ratios use separate timed invocations.

Development devices in dimensional order were NVIDIA H200 → NVIDIA H200 → NVIDIA A100 80GB PCIe. Offline seconds are job-specific. The separate NVIDIA H200 six-dimensional replication needed 36.53 s for the factor setup and 21.64 s for Product. Only the common timing allocation enters speed ratios.


| Dimensions | Position side | Velocity side | Field sites | Velocity sites | Factor unknowns | Original training values |
|---|---|---|---|---|---|---|
| 2 | 24 | 40 | 24 | 40 | 224 | 92,160 |
| 4 | 16 | 32 | 256 | 1,024 | 3,072 | 25,165,824 |
| 6 | 12 | 24 | 1,728 | 13,824 | 21,504 | 2,293,235,712 |


| Dimensions | Position support | Velocity support | Expanded entries | Largest global training cohort | Training values at cap |
|---|---|---|---|---|---|
| 2 | 24 | 40 | 960 | 384 | 1,474,560 |
| 4 | 112 | 160 | 17,920 | 1,536 | 1,610,612,736 |
| 6 | 192 | 320 | 61,440 | 1,536 | 146,767,085,568 |

The field sites enter the nonlinear update. Velocity sites enter the initial projection and the fixed operators. Training values count the uncompressed fields. They explain why timing gains in this family do not imply dimension-independent sampling.

### How close is the grid to the threshold?

This sensitivity check adds the estimated time error and spatial refinement gap to the grid error before reselection. It is a diagnostic for borderline passes. Those estimates are neither guaranteed bounds nor direct estimates for charge. The primary ratios use the registered reference without a margin.


| Dimensions | Output | Grid worst | Space gap | Time estimate | Buffered winner | Worst | ms |
|---|---|---|---|---|---|---|---|
| 2 | Final state | 0.98898% | 0.0026032% | 0.0075094% | Real_16_32_32_40 | 0.98898% | 0.6349 |
| 2 | Dense distribution | 0.89337% | 0.0026032% | 0.0075094% | Real_16_32_32_12 | 0.89337% | 0.8487 |
| 4 | Final state | 0.97731% | 0.0052957% | 0.0073193% | Real_10_28_32_44 | 0.97731% | 1.587 |
| 4 | Dense distribution | 0.95191% | 0.0052957% | 0.0073193% | Real_10_28_32_13 | 0.95191% | 1.959 |
| 6 | Final state | 0.99846% | 0.016454% | 0.0071465% | FFT4_8_24_32_19 | 0.97406% | 32.34 |
| 6 | Dense distribution | 0.98152% | 0.016454% | 0.0071465% | FFT_10_24_32_12 | 0.84415% | 56.69 |

### Verification

NumPy reproduced all scored configurations and rejected 944 case swaps and 654 shifted trajectories. The largest scaled replay difference was 3.43e-16. Replay checked the earlier reference samples, velocity reconstructions at position zero from saved coefficients, sampled errors, full charge and energy, and the complete timed menu. Full phase-space norms reuse GPU block reductions. Float32 sample reconstruction and energy have separate rounding tolerances. These checks do not regenerate a full independent reference. A separate reduction from raw repetition arrays reproduced 138 ratios and intervals across the timed studies.

### Additional global models for final state alone

After the main timing run we identified additional ranks passing the final frame alone on development. They failed the joint requirement. We froze their settings separately before timing them against the same final-state grid menu in NVIDIA H200 job 8496146. The test cases have been reused again. Only the final frame is scored here. These ratios use new within-job clocks. They cannot replace the full-output comparison.


| Dimensions | Batch | Global_rank_runs_bits_steps | Dev final | Test final | Global ms | Grid setting | Test final | Grid ms | Grid / global |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | Global_160_96_32_17 | 0.97764% | 0.38739% | 1.192 | Real_16_32_32_40 | 0.98898% | 1.278 | 1.072× [1.060, 1.079] |
| 2 | 2 | Global_160_96_32_17 | 0.97764% | 0.38747% | 0.9491 | Real_16_32_32_40 | 0.98898% | 0.6289 | 0.663× [0.663, 0.911] |
| 2 | 64 | Global_160_96_64_17 | 0.97765% | 0.38747% | 0.03242 | Real_16_32_32_40 | 0.98898% | 0.02026 | 0.625× [0.611, 0.868] |
| 4 | 1 | Global_1536_1536_32_14 | 0.99575% | 0.57358% | 5.501 | Real_16_28_32_40 | 0.98042% | 2.845 | 0.517× [0.516, 0.519] |
| 4 | 2 | Global_1536_1536_32_14 | 0.99575% | 0.57352% | 4.101 | Real_10_28_32_44 | 0.97731% | 1.588 | 0.387× [0.387, 0.394] |
| 4 | 64 | Global_1536_1536_32_14 | 0.99575% | 0.57355% | 0.3657 | FFT_10_24_32_40 | 0.96504% | 0.1712 | 0.468× [0.467, 0.471] |
| 6 | 1 | Global_6144_1536_32_15 | 0.96888% | 0.87652% | 50.35 | FFT_8_24_32_47 | 0.99845% | 27.83 | 0.553× [0.552, 0.553] |
| 6 | 2 | Global_6144_1536_32_15 | 0.96888% | 0.87647% | 31.18 | FFT_8_24_32_47 | 0.99846% | 26.84 | 0.861× [0.859, 0.866] |

In 6D the final-only bank with 6,144 modes from 1,536 runs had 0.87647% worst final error at batch two. It took 31.18 ms per query, with grid / global 0.861× [0.859, 0.866]. Replay rejected all 262 swaps and 12 reference time shifts. Its largest scaled discrepancy was 2.22e-16. The fastest grid scored 0.99846%, inside the reference uncertainty margin. Under the diagnostic buffer the fastest remaining grid scores 0.97406% and takes 32.11 ms. That gives grid / global 1.030×. The ranking for this exception is sensitive to the reference. Neither result establishes a pass for all output times.


## What happens over a longer cold-beam transient?

The extended bank met the 1% full-distribution target through $T=0.9$. The worst full-distribution errors were 0.71914% with the original bank and 0.34569% after retraining. The latter corresponds to 1.135% of the perturbation at its worst.

The original bank was trained through $T=0.3$. A new network saw the same training parameters through $T=0.9$. The largest training reconstruction error at full training width was 1.1423% of the perturbation. Both evaluations used width 16. This test measures accuracy only. It does not establish nonlinear saturation or speed.

Reference checks relative to the full distribution gave a fine-grid gap of 0.0044745% and estimated time error of 0.00033447%. Relative to the perturbation these are 0.014692% and 0.0012757%.

Each window includes all earlier times. Best in span fits each reference frame directly with the bank. It measures the representation limit without any time stepping.

| Training | End time | Full median | Full worst | Best in span worst, full | Ripple median | Ripple worst | Full misses |
|---|---|---|---|---|---|---|---|
| frozen | 0.3 | 0.032047% | 0.041255% | 0.041233% | 0.21433% | 0.25416% | 0 |
| frozen | 0.6 | 0.18037% | 0.23501% | 0.23468% | 0.73824% | 0.88402% | 0 |
| frozen | 0.9 | 0.59494% | 0.71914% | 0.69981% | 2.1333% | 2.3613% | 0 |
| extended | 0.3 | 0.037351% | 0.048035% | 0.047961% | 0.2498% | 0.29593% | 0 |
| extended | 0.6 | 0.13785% | 0.18221% | 0.18175% | 0.56391% | 0.68539% | 0 |
| extended | 0.9 | 0.26355% | 0.34569% | 0.34433% | 0.94336% | 1.135% | 0 |

The harder perturbation criterion would fail. Even fitting every answer separately gives 1.1306% worst error relative to the perturbation. Increasing only the number of time steps cannot fix that representation limit.

## Evidence and provenance

The [design](DESIGN.md) fixes the parameter boxes, training seeds, grids and timing rules. Each linked archive records the complete configuration, cases, GPU, precision, source hash, outputs and logs. The original replay recomputes neural outputs and Fourier moments but reuses job-computed projections of the reference and block sums. It does not regenerate the reference. The last columns count rejected real-data corruptions. Every attempted corruption must be detected.

| Run | Job | GPU | Seconds | Commit | Replay gap | Swaps | Shifts |
|---|---|---|---|---|---|---|---|
| [aL](runs/aL/output/result.json) | 8490452 | NVIDIA H200 | 122 | a17ca2453eaa | 3.7e-15 | 36 | 36 |
| [aN](runs/aN/output/result.json) | 8490454 | NVIDIA H200 | 181 | a17ca2453eaa | 1.6e-14 | 36 | 36 |
| [aT](runs/aT/output/result.json) | 8490453 | NVIDIA H200 | 124 | a17ca2453eaa | 4e-15 | 36 | 36 |
| [bL](runs/bL/output/result.json) | 8490480 | NVIDIA H200 | 2170 | 3d6996ad482a | 3.7e-15 | 1336 | 1336 |
| [bNr](runs/bNr/output/result.json) | 8490544 | NVIDIA H200 | 4486 | bccfc81cd525 | 1.6e-14 | 684 | 684 |
| [bT](runs/bT/output/result.json) | 8490481 | NVIDIA H200 | 2537 | 3d6996ad482a | 4e-15 | 1336 | 1336 |
| [cL](runs/cL/output/result.json) | 8491124 | NVIDIA H200 | 645 | 4d2c8f07212a | 1.1e-12 | 864 | 864 |
| [dL](runs/dL/output/result.json) | 8490412 | NVIDIA A100 80GB PCIe | 96 | 14cc85e43169 | 1.1e-15 | 44 | 44 |
| [dT](runs/dT/output/result.json) | 8490413 | NVIDIA A100 80GB PCIe | 97 | 14cc85e43169 | 5.6e-15 | 44 | 44 |
| [fOrder](runs/fOrder/output/result.json) | 8491585 | NVIDIA A100-PCIE-40GB | 36 | f04b0d8050df | 1.9e-16 | 16 | 16 |
| [fitN](runs/fitN/output/result.json) | 8491252 | NVIDIA H200 | 102 | c09e5ba5c803 | 9.9e-14 | 8 | 8 |
| [longN](runs/longN/output/result.json) | 8491255 | NVIDIA H200 | 334 | 5c4ac6ccfd81 | 6.7e-15 | 8 | 8 |
| [morefit](runs/morefit/output/result.json) | 8492109 | NVIDIA A100-PCIE-40GB | 175 | 8e506effec77 | 1.3e-12 | 1083 | 1083 |
| [moretest](runs/moretest/output/result.json) | 8492340 | NVIDIA A100 80GB PCIe | 2842 | 9d46022c0923 | 1.4e-14 | 3492 | 3492 |
| [obfit](runs/obfit/output/result.json) | 8491591 | NVIDIA A100-PCIE-40GB | 66 | 1d8b93d0eef8 | 2.7e-13 | 1044 | 1044 |
| [obtest](runs/obtest/output/result.json) | 8491817 | NVIDIA A100 80GB PCIe | 2820 | 7ee2934ab7b1 | 3.2e-14 | 3492 | 3492 |
| [ord](runs/ord/output/result.json) | 8490479 | NVIDIA A100-PCIE-40GB | 46 | 3d6996ad482a | 2.2e-16 | 6 | 6 |
| [rL0](runs/rL0/output/result.json) | 8491547 | NVIDIA A100 80GB PCIe | 4549 | 1361d77ca49a | 1.8e-13 | 7636 | 7636 |
| [rL1](runs/rL1/output/result.json) | 8491542 | NVIDIA H200 | 2156 | 1361d77ca49a | 2.6e-15 | 2264 | 2264 |
| [rN0](runs/rN0/output/result.json) | 8491544 | NVIDIA A100 80GB PCIe | 8716 | 1361d77ca49a | 1.6e-14 | 5980 | 5980 |
| [rN1](runs/rN1/output/result.json) | 8491545 | NVIDIA A100 80GB PCIe | 4669 | 1361d77ca49a | 1.2e-14 | 2392 | 2392 |
| [rN2](runs/rN2/output/result.json) | 8491543 | NVIDIA H200 | 2332 | 1361d77ca49a | 6.6e-15 | 1196 | 1196 |
| [rN3b](runs/rN3b/output/result.json) | 8491622 | NVIDIA H200 | 2504 | 1d8b93d0eef8 | 9.3e-15 | 1196 | 1196 |
| [rT0](runs/rT0/output/result.json) | 8491546 | NVIDIA A100 80GB PCIe | 5164 | 1361d77ca49a | 5.1e-13 | 7636 | 7636 |
| [rT1](runs/rT1/output/result.json) | 8491541 | NVIDIA H200 | 2610 | 1361d77ca49a | 2.3e-15 | 2264 | 2264 |
| [sCap](runs/sCap/output/result.json) | 8493517 | NVIDIA H200 | 56 | e33b77f53886 | 0 | 10 | 10 |
| [sDeep3](runs/sDeep3/output/result.json) | 8493482 | NVIDIA A100 80GB PCIe | 196 | b16075978889 | 4.7e-12 | 2 | 2 |
| [sFit1](runs/sFit1/output/result.json) | 8493449 | NVIDIA A100 80GB PCIe | 44 | 8e66746700c8 | 2.4e-11 | 2 | 2 |
| [sFit2](runs/sFit2/output/result.json) | 8493450 | NVIDIA A100 80GB PCIe | 60 | 8e66746700c8 | 8e-12 | 2 | 2 |
| [sFit3](runs/sFit3/output/result.json) | 8493451 | NVIDIA A100 80GB PCIe | 159 | 8e66746700c8 | 8e-13 | 2 | 2 |
| [sPilot](runs/sPilot/output/result.json) | 8493422 | NVIDIA A100 80GB PCIe | 62 | cb4ccebb16e7 | 5.6e-17 | 24 | 24 |
| [sRace16](runs/sRace16/output/result.json) | 8493551 | NVIDIA H200 | 1544 | 5d746961b3eb | 2.2e-15 | 1740 | 1740 |
| [sRace24](runs/sRace24/output/result.json) | 8493550 | NVIDIA H200 | 1709 | 5d746961b3eb | 2.6e-15 | 1680 | 1680 |
| [sRace32](runs/sRace32/output/result.json) | 8493549 | NVIDIA H200 | 2568 | 5d746961b3eb | 8.5e-15 | 1680 | 1680 |
| [sWide3](runs/sWide3/output/result.json) | 8493481 | NVIDIA A100 80GB PCIe | 183 | b16075978889 | 3.2e-12 | 2 | 2 |
| [sym](runs/sym/output/result.json) | 8491831 | NVIDIA A100 80GB PCIe | 3630 | 7ee2934ab7b1 | 6.8e-13 | 1908 | 1908 |
| [uN0](runs/uN0/output/result.json) | 8492068 | NVIDIA A100 80GB PCIe | 5038 | b93bb8e5c26f | 1.6e-14 | 2563 | 2563 |
| [uN1](runs/uN1/output/result.json) | 8492083 | NVIDIA A100 80GB PCIe | 6528 | b93bb8e5c26f | 1e-14 | 2885 | 2885 |
| [uN2](runs/uN2/output/result.json) | 8492067 | NVIDIA A100 80GB PCIe | 5665 | b93bb8e5c26f | 1.2e-14 | 1914 | 1914 |
| [uN3](runs/uN3/output/result.json) | 8491840 | NVIDIA H200 | 2989 | b93bb8e5c26f | 9.3e-15 | 992 | 992 |
| [wBench](runs/wBench/output/result.json) | 8494166 | NVIDIA H200 | 4564 | db900163e870 | 4.9e-15 | 876 | 596 |
| [wFit1](runs/wFit1/output/result.json) | 8493963 | NVIDIA H200 | 89 | adbbf8078ae8 | 8.1e-14 | 8 | 8 |
| [wFit2](runs/wFit2/output/result.json) | 8493964 | NVIDIA H200 | 101 | adbbf8078ae8 | 2e-14 | 8 | 8 |
| [wFit3](runs/wFit3/output/result.json) | 8493965 | NVIDIA H200 | 247 | adbbf8078ae8 | 2.8e-14 | 8 | 8 |
| [wMore1](runs/wMore1/output/result.json) | 8494058 | NVIDIA H200 | 61 | 62dd6d2385bf | 1.8e-13 | 24 | 24 |
| [wMore2](runs/wMore2/output/result.json) | 8494059 | NVIDIA H200 | 66 | 62dd6d2385bf | 2e-14 | 24 | 24 |
| [wMore3](runs/wMore3/output/result.json) | 8494060 | NVIDIA H200 | 332 | 62dd6d2385bf | 2.8e-14 | 24 | 24 |
| [wPod1](runs/wPod1/output/result.json) | 8494037 | NVIDIA H200 | 46 | 61992b9dcfd8 | 1.1e-13 | 8 | 8 |
| [wPod2](runs/wPod2/output/result.json) | 8494038 | NVIDIA H200 | 50 | 61992b9dcfd8 | 2e-14 | 8 | 8 |
| [wPod3](runs/wPod3/output/result.json) | 8494039 | NVIDIA H200 | 168 | 61992b9dcfd8 | 2.8e-14 | 8 | 8 |
| [wProbe](runs/wProbe/output/result.json) | 8493946 | NVIDIA H200 | 37 | 70883c4fad11 | 0 | 6 | 6 |
| [wScan1](runs/wScan1/output/result.json) | 8494112 | NVIDIA H200 | 205 | c38c9f814bfb | 5.6e-17 | 446 | 286 |
| [wScan13](runs/wScan13/output/result.json) | 8494108 | NVIDIA H200 | 358 | c38c9f814bfb | 1.1e-16 | 256 | 138 |
| [wScan2](runs/wScan2/output/result.json) | 8494113 | NVIDIA H200 | 423 | c38c9f814bfb | 1.1e-16 | 653 | 380 |
| [wScan23](runs/wScan23/output/result.json) | 8494109 | NVIDIA H200 | 378 | c38c9f814bfb | 1.1e-16 | 256 | 138 |
| [wScan33](runs/wScan33/output/result.json) | 8494110 | NVIDIA H200 | 649 | c38c9f814bfb | 5.6e-17 | 182 | 110 |
| [wScan43](runs/wScan43/output/result.json) | 8494111 | NVIDIA H200 | 433 | c38c9f814bfb | 1.1e-16 | 114 | 62 |
| [xChunk3](runs/xChunk3/output/result.json) | 8494972 | NVIDIA H200 | 717 | cdbf7e9b235b | 7.5e-11 | 24 | 24 |
| [xFit1](runs/xFit1/output/result.json) | 8494935 | NVIDIA H200 | 123 | 689531f8b0e8 | 2e-14 | 24 | 24 |
| [xFit2](runs/xFit2/output/result.json) | 8494934 | NVIDIA H200 | 150 | 689531f8b0e8 | 7.7e-15 | 24 | 24 |
| [xLastDev](runs/xLastDev/output/result.json) | 8495986 | NVIDIA H200 | 1218 | ceee7dba9a4d | 2.1e-12 | 3 | 72 |
| [xLastTime](runs/xLastTime/output/result.json) | 8496146 | NVIDIA H200 | 2222 | 7e97e1d438d5 | 2.2e-16 | 262 | 12 |
| [xLong3](runs/xLong3/output/result.json) | 8494990 | NVIDIA A100 80GB PCIe | 3427 | 5ccb0f7d1fad | 5.4e-11 | 24 | 24 |
| [xPlus2](runs/xPlus2/output/result.json) | 8494957 | NVIDIA H200 | 343 | 000d7696cb87 | 4e-11 | 24 | 24 |
| [xTime](runs/xTime/output/result.json) | 8495299 | NVIDIA H200 | 3228 | ee126bc33af0 | 3.4e-16 | 944 | 654 |
| [yD116](runs/yD116/output/result.json) | 8496908 | NVIDIA H200 | 146 | 7c314db3b6cb | 0 | 24 | 24 |
| [yD124](runs/yD124/output/result.json) | 8496876 | NVIDIA H200 | 151 | 7c314db3b6cb | 0 | 24 | 24 |
| [yD132](runs/yD132/output/result.json) | 8496875 | NVIDIA H200 | 149 | 7c314db3b6cb | 0 | 24 | 24 |
| [yD216](runs/yD216/output/result.json) | 8496874 | NVIDIA H200 | 227 | 7c314db3b6cb | 0 | 24 | 24 |
| [yD224](runs/yD224/output/result.json) | 8496873 | NVIDIA H200 | 250 | 7c314db3b6cb | 0 | 24 | 24 |
| [yD232](runs/yD232/output/result.json) | 8496872 | NVIDIA H200 | 260 | 7c314db3b6cb | 0 | 24 | 24 |
| [yD316](runs/yD316/output/result.json) | 8496871 | NVIDIA H200 | 963 | 7c314db3b6cb | 0 | 24 | 24 |
| [yDstream324](runs/yDstream324/output/result.json) | 8496917 | NVIDIA H200 | 1913 | 3df46b3195a4 | 0 | 24 | 24 |
| [yRD216](runs/yRD216/output/result.json) | 8497444 | NVIDIA H200 | 91 | ab3e6ac450f0 | 0 | 72 | 72 |
| [yRD224](runs/yRD224/output/result.json) | 8497443 | NVIDIA H200 | 98 | ab3e6ac450f0 | 0 | 72 | 72 |
| [yRD232](runs/yRD232/output/result.json) | 8497442 | NVIDIA H200 | 102 | ab3e6ac450f0 | 0 | 72 | 72 |
| [yRT216](runs/yRT216/output/result.json) | 8497461 | NVIDIA H200 | 860 | dc5b385ae6ab | 1.7e-18 | 24 | 24 |
| [yRT224](runs/yRT224/output/result.json) | 8497460 | NVIDIA H200 | 878 | dc5b385ae6ab | 3.5e-18 | 24 | 24 |
| [yRT232](runs/yRT232/output/result.json) | 8497459 | NVIDIA H200 | 912 | dc5b385ae6ab | 3.5e-18 | 24 | 24 |
| [yT116](runs/yT116/output/result.json) | 8497394 | NVIDIA H200 | 398 | 7f377fefd570 | 1.7e-18 | 24 | 24 |
| [yT124](runs/yT124/output/result.json) | 8497393 | NVIDIA H200 | 405 | 7f377fefd570 | 2.6e-18 | 24 | 24 |
| [yT132](runs/yT132/output/result.json) | 8497392 | NVIDIA H200 | 431 | 7f377fefd570 | 1.7e-18 | 24 | 24 |
| [yT216](runs/yT216/output/result.json) | 8497391 | NVIDIA H200 | 795 | 7f377fefd570 | 3.5e-18 | 24 | 24 |
| [yT224](runs/yT224/output/result.json) | 8497390 | NVIDIA H200 | 823 | 7f377fefd570 | 3.5e-18 | 24 | 24 |
| [yT232](runs/yT232/output/result.json) | 8497389 | NVIDIA H200 | 829 | 7f377fefd570 | 6.9e-18 | 24 | 24 |
| [yT316](runs/yT316/output/result.json) | 8497388 | NVIDIA H200 | 4561 | 7f377fefd570 | 2.6e-18 | 24 | 24 |
| [yT324](runs/yT324/output/result.json) | 8497387 | NVIDIA H200 | 5762 | 7f377fefd570 | 3.5e-18 | 24 | 24 |
| [zE1](runs/zE1/output/result.json) | 8498557 | NVIDIA H200 | 252 | 62b08b4b5977 | 0 | 24 | 24 |
| [zE2](runs/zE2/output/result.json) | 8498556 | NVIDIA H200 | 553 | 62b08b4b5977 | 0 | 72 | 72 |
| [zE3](runs/zE3/output/result.json) | 8498555 | NVIDIA H200 | 782 | 62b08b4b5977 | 0 | 24 | 24 |
| [zF1](runs/zF1/output/result.json) | 8498495 | NVIDIA H200 | 206 | d3b6b2666ea8 | 0 | 24 | 24 |
| [zF2](runs/zF2/output/result.json) | 8498494 | NVIDIA H200 | 490 | d3b6b2666ea8 | 0 | 72 | 72 |
| [zF3](runs/zF3/output/result.json) | 8498493 | NVIDIA H200 | 726 | d3b6b2666ea8 | 0 | 24 | 24 |
| [zG1](runs/zG1/output/result.json) | 8498471 | NVIDIA H200 | 116 | 012809c947f4 | 0 | 24 | 24 |
| [zG2](runs/zG2/output/result.json) | 8498470 | NVIDIA H200 | 304 | 012809c947f4 | 0 | 72 | 72 |
| [zG3](runs/zG3/output/result.json) | 8498469 | NVIDIA H200 | 728 | 012809c947f4 | 0 | 24 | 24 |
| [zP1](runs/zP1/output/result.json) | 8498497 | NVIDIA H200 | 68 | d3b6b2666ea8 | 0 | 24 | 24 |
| [zP2](runs/zP2/output/result.json) | 8498496 | NVIDIA H200 | 130 | d3b6b2666ea8 | 0 | 72 | 72 |
| [zQ1](runs/zQ1/output/result.json) | 8498558 | NVIDIA H200 | 71 | 62b08b4b5977 | 0 | 24 | 24 |
| [zT1](runs/zT1/output/result.json) | 8498834 | NVIDIA H200 | 1222 | 3f0166c29c90 | 2.6e-18 | 24 | 24 |
| [zT2](runs/zT2/output/result.json) | 8498833 | NVIDIA H200 | 2626 | 3f0166c29c90 | 1.7e-18 | 24 | 24 |
| [zT3](runs/zT3/output/result.json) | 8498832 | NVIDIA H200 | 3723 | 3f0166c29c90 | 3.5e-18 | 24 | 24 |

All 64,997 swapped-case checks and 63,453 shifted-time checks rejected the corrupted data. Largest accepted scaled replay gap was 7.49e-11.

Excluded job 8496870 after 100 seconds because the full training covariance exhausted GPU memory. Training was repeated in two passes.

Excluded job 8494933 (xFit3) after 751 seconds. The allocator reported out-of-memory errors during the original joint fit. The recovery job operates in smaller blocks.

Excluded sLimit, job 8493467 (125 seconds). XLA ran out of memory tuning an oversized native allocation. No measurements from this job enter a comparison.
Tufts gpu partition, vlasov4d-onepct namespace. 107 jobs used 37.6967 GPU-hours. All accepted jobs enabled double precision and highest matmul precision. The wide-family comparator menus explicitly include single precision. The empirical quadrature round used 15 jobs and 3.3325 GPU-hours. The sampling sweep used 23 jobs and 5.8622 GPU-hours including exclusions. The three-model follow-up used 9 jobs and 3.3831 GPU-hours, including exclusions. The wider one-period study used 17 jobs and 2.2797 GPU-hours, including all exploratory runs. The coupled nonlinear study used 11 jobs and 1.8628 GPU-hours. The verification follow-up used 19 jobs and 17.4256 GPU-hours, including failed allocations. The initial study used 13 jobs and 3.5508 GPU-hours.

The first Landau comparator replay required exact equality of floating-point condition estimates from different allocations. Their difference was at roundoff. The verification amendment retains exact parameter and count checks and uses a numerical tolerance for the estimates.

Rejected cold-beam comparison 8490482 (1843 seconds) after GPU allocation failures. Its clocks and errors are excluded. The replacement keeps the reference on the host and adds the background during the last drift. See the memory amendment in the design.
Rejected rN3 in job 8491530 after 243 seconds. Native cold-beam storage exhausted GPU memory. No partial scores or clocks enter the search.
The reproducibility script checks the archived content hashes, numerical summaries, generated Markdown and PNG files. Each chart is generated from the checked summaries and uses one GPU type.

## Glossary

- A bank is a list of learned basis functions. Width counts the functions used. Encode projects the initial wave, solve advances its coefficients, and decode reconstructs the distribution.
- A side counts points along each position and velocity axis. Train side counts velocity samples in the training data. A rule specifies integration points per velocity axis. Tests are the smooth functions used to measure the equation residual.
- A case is a set of input parameters, including amplitude and wave number. Held-out cases were excluded from training and bank selection. The perturbation is the departure from the equilibrium distribution $F$.
- Median is the middle case value and worst is the largest. Misses count cases above the target. Slow counts total times above three times the within-case median. A millisecond is denoted by ms.
- A job is a single GPU allocation. Commit identifies its exact code. Replay gap is the largest scaled disagreement. Swaps change case identity and shifts change output time.
- FFT is the fast Fourier transform. Delta advances only the perturbation. FD8 applies exact exponentials of an eighth-order centered stencil by FFT. Lin2 and Lin4 solve the linearized waves with different splitting orders.
- Native solves use the output grid. Coarse solves include interpolation. Transfer can also sample a finer source. The ratio divides solver time by bank time. A bootstrap interval measures how that result changes when cases are resampled.
- A marginal describes one position and velocity pair. An additive bank shares that marginal across pairs. The tensor count multiplies per-pair quadrature sizes.
- Real uses direct finite differences for advection. Marg solves one nonlinear grid and extends it across coordinate pairs. Strict requires the solver to meet the bank median and maximum. A threshold match only imposes the shared ceiling.
- Oblique waves vary along multiple coordinates at once. A phase shifts a wave. A mode is one spatial frequency. A snapshot is one field at one time. Codes are coordinates of training snapshots in a learned basis.
- A moment is an integral against a test function. A node is a numerical integration site. Development cases choose the configuration before the separate test cases are generated. A slope describes how the logarithm of time changes with the logarithm of size.
- Tensor counts every product site in phase space. Sobol uses a scrambled low-discrepancy sequence. A visit is one draw, possibly repeated. Field sites count the separate auxiliary grid in position.
- A projection floor is the smallest error possible in the chosen space, even with exact coefficients. A rank limits the number of separated products of a position function and a velocity function.
- New modes measure the fraction of perturbation energy outside the driven position frequencies and their mean. Warm beams have a finite velocity spread. Final time stops at the source state. Dense time includes reconstruction on the requested grid.
- In the wider test, POD means proper orthogonal decomposition. It finds velocity functions explaining the variance of the training fields. A tensor site counts a velocity-product quadrature point. A Sobol visit supplies samples for all marginal integrals.
- The native state is the final internal representation. Common output is charge density relative to neutrality plus electric-field energy. Dense output contains the full distribution on the requested mesh.
- A batch runs several inputs in one compiled call. JIT means compilation before the timed calls. Payback counts queries needed for online savings to recover setup costs. A dash marks an unavailable comparison or no payback.
- Full evaluates the coupling on every training position. Sample uses a smaller position quadrature. Support counts position and joint velocity modes available to the POD surrogate. A stage is one evaluation of the derivative in a time step.
- Latency times one query. Throughput time is the best measured milliseconds per query over the batch menu. Dim counts all space and velocity dimensions. Fit seconds measure offline model construction.
- EQ is empirical quadrature. It learns positive integration weights by nonnegative least squares (NNLS). Q-DEIM uses pivoted matrix factorization to choose points for interpolation.
- A phase pair gives one sampled position and velocity. Stage work counts the main matrix products per derivative evaluation. Payback counts queries to recover one-time costs. The projection floor is the error left by the best fit within the selected span.
