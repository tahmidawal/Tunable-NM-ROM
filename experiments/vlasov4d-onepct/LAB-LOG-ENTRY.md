# Vlasov–Poisson lane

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

### What the point counts can tell us

Fit counts in log space to proportional dimension, proportional rank and geometric growth, in that order. At 1% the multiplicative prediction errors when leaving one dimension out were 3.98× / 2.02× / 1.83× for EQ, 3.15× / 1.60× / 1.93× for Q-DEIM, 35.05× / 3.52× / 2.47× for joint EQ and 24.16× / 2.40× / 3.07× for joint Q-DEIM. Position rules use position rank. Joint rules use the product of ranks. Rank has the smallest observed Q-DEIM error. The coarse site menu and the full-mesh EQ endpoint limit what these fits can establish. Varying tolerance here cannot identify a power of per-axis resolution at fixed accuracy.

**Which result was about 30×?** The previous 6D final-state ratio at batch 8 was 30.3× for the tensor sub-grid at ranks 128 × 224. The comparable tensor result here is 24.3× at ranks 144 × 224. The earlier site counts were 16 → 196 → 1,331, including the separate post hoc repeat in the middle dimension. The ranks and cases changed between rounds.

**The basis and closure limit the tightest target.** At 0.25% in 6D, the largest stored ranks (192 × 320) gave a 0.365% full-position rollout error against a 0.20% development gate. Even the best projection into that span left 0.2082% error. The additional rollout error can include closure and time integration. Position sampling alone cannot clear this gate. The grid reached the target with 37.9 million cells and 246 ms per final state at batch 8 (worst error 0.17205%).

**Stability.** Of the screened factor configurations, 3 crossed unit relative error or became nonfinite. Tensor_20_20_4_64_16 (100.07%), JointEQ_112_144_2490160_64_16 (2.4845e+148%), JointEQ_112_144_2490192_64_16 (nonfinite). The conditional rule uses alternating groups of positions. The velocity supports coincided for JointDEIM_20_20_160018, JointDEIM_20_20_190018. Those cases do not demonstrate a non-Cartesian pair set.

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

At side 160, cold beams gave 2.253× [2.233, 2.260] at 1% and 3.629× [3.611, 3.635] matching the bank’s median and worst errors. Solve took 42.7 ms for the solver versus 7.3 ms for the bank. Output took 110.9 versus 61.8 ms. At side 144, within-job threshold ratios differed by GPU and search panel, 3.03× on NVIDIA A100 80GB PCIe and 2.68× on NVIDIA H200. These panels cannot isolate a hardware effect. The refined intervals give the min–max across all four-case resamples conditional on the rejection screen. Landau favors the linearized solver. The three leading two-stream methods are effectively tied.

On additive waves, a one-pair grid with the same extension beat the bank in 9 of 9 comparisons. On oblique waves, the initial bank missed in 6 dimensions with 1.6631% worst error. The separate replication reached 0.39882% worst in 2 dimensions, 0.72371% worst in 4 dimensions, 0.48786% worst in 6 dimensions. The linearized solver was fastest in 9 of 9 panels. The oblique family reduces to linear waves and cannot test the proposed dimension law.


For the 12 fresh nonlinear counterstream cases, each at 3 output sizes, worst errors were 0.85961% with tensor quadrature and 0.86369% with Sobol sampling. At 32 points per axis, moving through 2 → 4 → 6 dimensions, the cheapest qualifying grid solver took 1.17× → 1.92× → 24.1× the tensor bank time for the final state and 1.16× → 1.67× → 1.43× for dense output. The minimum final share in new nonzero modes was 6.09%. Even the most accurate linearized configuration had at least 41.897% worst-case error.

The 64-step march alone explains the meeting scores of 4.8921% and 3.3278%. The sampled metric used 2 selected times and 16 nodes per axis, all on the training lattice. Interpolation leaves those scores unchanged. At 512 steps the off-lattice reconstruction matters on the full grid. Interpolation reduces Landau’s median from 0.81276% to 0.26562%. With interpolation, quadrature sides 64, 96 and 128 give 0.56564%, 0.26562% and 0.16995% respectively. The old timings at different errors cannot establish a speedup at a common target.

| Family | Side | Median | Worst | Full | Field | Misses | Slow | Encode ms | Solve ms | Decode ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Landau | 160 | 0.27208% | 0.27494% | 0.00041936% | 0.02911% | 0 | 0 | 0.137 | 44.482 | 24.173 | 68.789 |
| Two-stream | 160 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15584 | 49.089 | 24.221 | 73.484 |
| Cold beams | 160 | 0.22761% | 0.23937% | 0.037901% | 0.0034609% | 0 | 0 | 0.12127 | 7.1558 | 60.916 | 68.235 |

The reference itself gives median log-amplitude slopes of 0.2455 over $[8,16.0]$, 0.31371 over $[10,16.0]$, 0.22903 over $[12,16.0]$, against a linear root of 0.27917. These post-data windows show the sensitivity of the two-stream fit.

## Field convergence

Real applies a conservative finite difference stencil directly to each position and velocity line. It translates whole cells by permutation and applies the centered Lax–Wendroff polynomial to the remaining fraction, at most half a cell. Its only FFT in the evolution is for Poisson. FD8 applies exact exponentials of an eighth-order stencil through FFTs, with costs similar to spectral splitting. Spatial order uses smooth periodic fields transported in both directions at Courant number 0.4. Time order uses nonlinear Landau fields on a fixed 32 by 64 grid per pair against 1024 steps of the same method. The spatial test isolates advection and does not measure the full plasma solver’s spatial error.

| Solver | Refined | Sequence | Median field errors | Orders |
|---|---|---|---|---|
| Real | mesh | 16, 32, 64, 128 | 0.78586%, 0.004099%, 1.719e-05%, 6.8349e-08% | 7.5829, 7.8976, 7.9744 |
| Real | steps | 8, 16, 32, 64 | 0.74008%, 0.18303%, 0.045603%, 0.01136% | 2.0156, 2.0049, 2.0052 |
| FD8 | mesh | 16, 32, 64, 128 | 1.0077%, 0.0052286%, 2.1923e-05%, 8.7165e-08% | 7.5904, 7.8978, 7.9745 |
| FD8 | steps | 8, 16, 32, 64 | 0.74008%, 0.18303%, 0.045603%, 0.01136% | 2.0156, 2.0049, 2.0052 |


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

The linearized solver never won this menu.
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


| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 0.22761% / 0.23937% | 0.1045 / 7.165 / 61.8 / 69.09 | Delta_56_108_8 | 0.90194% / 0.93851% | 2.377 / 42.29 / 110.4 / 155.2 | 2.25× [2.24, 2.26] | Delta_80_120_8 | 0.12181% / 0.12346% | 5.549 / 114.4 / 130.6 / 250.5 | 3.63× [3.62, 3.63] |


| Side | Match | Winner | Smaller position | Smaller velocity | Fewer steps |
|---|---|---|---|---|---|
| 160 | Threshold | Delta_56_108_8 | — | 104 · 1.0613% · fails | — |
| 160 | Strict | Delta_80_120_8 | 64 · 0.83331% · fails | 112 · 0.26603% · fails | — |


### Refined cold-beam measurements

The refined cold-beam menu adds a Cartesian search after inspecting the first common-grid cases. All methods see the same sources. Any candidate above 1% on the first case is already ineligible. The refinement omits those clocks and preserves their raw scores. This cannot change eligibility on the complete cohort. Its intervals condition on that screen. Every surviving candidate and the bank are timed again together.

| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 0.22761% / 0.23937% | 0.1315 / 7.32 / 61.84 / 69.3 | Delta_56_108_8 | 0.90194% / 0.93851% | 2.514 / 42.7 / 110.9 / 156.1 | 2.25× [2.23, 2.26] | Delta_80_116_8 | 0.17441% / 0.17552% | 5.449 / 117.7 / 128.5 / 251.5 | 3.63× [3.61, 3.63] |


| Side | Match | Winner | Smaller position | Smaller velocity | Fewer steps |
|---|---|---|---|---|---|
| 160 | Threshold | Delta_56_108_8 | 52 · 2.5003% · screen | 104 · 1.057% · screen | 4 · 1.4141% · screen |
| 160 | Strict | Delta_80_116_8 | 76 · 0.37259% · fails | 112 · 0.26603% · fails | 4 · 1.4028% · screen |

Of 18 refined selections across both matching rules, 18 have a failing smaller candidate in every coordinate with the other two fixed. Only 14 of 18 have a failing nearest smaller neighbor on every axis. The optimum over all possible grids and integrators is unknown.

| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 0.22761% / 0.23937% | 0.1003 / 7.055 / 60.58 / 67.73 | Delta_56_112_8 | 0.84429% / 0.88338% | 2.45 / 46.15 / 111 / 159.9 | 2.36× [2.34, 2.37] | FFT_80_128_8 | 0.10639% / 0.11175% | 6.218 / 129.2 / 133.7 / 269.1 | 3.97× [3.95, 3.99] |

The earlier [large-grid study](../vlasov4d-large/REPORT.md) reported 7.38× at 112 position and 128 velocity points per axis. It required the solver to match the bank’s 0.22103% median and 0.23245% worst error. Here the original equal-side menu at 112 gave 8.26× [8.22, 8.26] under that stricter rule. The output shapes, cohorts and candidate lists differ. Much of the gap at small sides disappears as the cost of writing the fields grows. The old threshold winner sat at the cheap edge of the search.

## Coupled dimension test


| Dimensions | Waves | Width | Rule side | Nodes | Moments | Development worst | Scored | Rejected |
|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 10 | 14 | 14 | 28 | 0.39579% | 54 | 0 |
| 4 | 2 | 20 | 12 | 144 | 576 | 0.72612% | 121 | 0 |
| 6 | 3 | 28 | 12 | 1728 | 10368 | 0.85732% | 173 | 0 |

The first passing choice stayed fixed as output side increased from 12 to 24 in every dimension. The velocity node counts were 14, 144, 1,728. The rule is independent of output side here. The node count rose sharply with dimension under tensor quadrature. Sparse alternatives were not tested.

### Sealed oblique cases


| Dimensions | Side | Median | Worst | Encode ms | Solve ms | Decode ms | Total ms | Best solver | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 24 | 0.38733% | 0.39996% | 0.07776 | 1.52 | 0.1417 | 1.739 | Lin4_0_24_8 | 0.37725% | 1.015 | 0.584× [0.556, 0.654] |
| 4 | 24 | 0.71556% | 0.73075% | 0.0563 | 1.438 | 0.165 | 1.669 | Lin4_0_24_8 | 0.3585% | 1.068 | 0.64× [0.581, 0.702] |
| 6 | 24 | 0.82902% | 1.6631% | 0.06248 | 1.536 | 14.99 | 16.52 | Lin4_0_16_8 | 0.77029% | 15.95 | — |

Lin4 was the fastest grid or linear comparator at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
At side 24 in 6 dimensions, even fitting every snapshot separately in the frozen space leaves 1.6415% error in the worst case. A more accurate time stepper alone cannot reach the target.
The bank failed qualification in 6 dimensions. Worst held-out error was 1.6631%. Solver times remain visible. There is no matched ratio on failed panels.
The bank never beat the fastest eligible comparator.
A linearized solver beat the bank at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24.
At 6 dimensions, going from side 12 to 24 multiplies the output size by 64. The bank solve changes from 1.49 to 1.536 ms, decode from 0.4189 to 14.99 ms, and total from 1.96 to 16.52 ms. These bank times miss the accuracy gate.
This reducible family cannot test the proposed $N$ versus $N^D$ cost law. At fixed physics and tolerance, output side, velocity quadrature and solver resolution are distinct choices. Returning dense fields alone requires $N^D$ values per frame. A solver can also evolve a smaller grid and transfer the answer. Neither reduced evolution nor those transfers imply a dimension-independent total cost.

### Post-data replication with a larger development cohort

The first oblique study had only 4 development cases per dimension. After seeing a held-out miss, we kept all original results and registered a separate search on 64 fresh development cases per dimension. It uses the same training data, networks, ordered basis and candidate menus. The original test cases stay outside selection. The new test uses independent seeds. This replication was motivated by the earlier failure.

| Dimensions | Width | Rule side | Nodes | Development worst | Scored | Reference s | Search s |
|---|---|---|---|---|---|---|---|
| 2 | 10 | 14 | 14 | 0.44856% | 54 | 6.482 | 8.085 |
| 4 | 20 | 12 | 144 | 0.73161% | 121 | 10.6 | 17.24 |
| 6 | 30 | 12 | 1728 | 0.50508% | 186 | 37.41 | 63.25 |


### Fresh oblique cases after the larger development search


| Dimensions | Side | Median | Worst | Encode ms | Solve ms | Decode ms | Total ms | Best solver | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 24 | 0.38155% | 0.39882% | 0.0884 | 1.657 | 0.1585 | 1.904 | Lin4_0_24_8 | 0.38041% | 1.186 | 0.623× [0.579, 0.66] |
| 4 | 24 | 0.71077% | 0.7237% | 0.0936 | 1.659 | 0.1913 | 1.942 | Lin4_0_24_8 | 0.36956% | 1.306 | 0.673× [0.643, 0.687] |
| 6 | 24 | 0.4573% | 0.48786% | 0.08632 | 1.554 | 15.49 | 17.15 | Lin4_0_16_8 | 0.77085% | 16.64 | 0.97× [0.963, 0.972] |

Lin4 was the fastest grid or linear comparator at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
The bank never beat the fastest eligible comparator.
A linearized solver beat the bank at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
At 6 dimensions, going from side 12 to 24 multiplies the output size by 64. The bank solve changes from 1.531 to 1.554 ms, decode from 0.43 to 15.49 ms, and total from 2.048 to 17.15 ms.

#### What the oblique replication measures

This linear-regime family cannot test the dimension hypothesis. Each wave’s velocity dependence after factoring out the Maxwellian reduces to $q\cdot v$. The independent verifier reported unexplained variance 3e-13 and at most 0.14% outside the driven modes. The bank march has no quadratic term. The driven waves do not close a quadratic triad.

- Against the cheapest nonlinear grid solver, the median time ratios across sides are 0.93× and 1.17× in the first two dimensions tested. They range from 1.9× to 2.2× in the last. The bank solve stays near 1.63 ms. Some solvers pass on only 4–6 position points per axis. At side 24 in 6 dimensions the cheapest nonlinear solver is Delta at 1.88×.
- The linearized solver was fastest in all 9 panels. Its advantage over the bank was 0.585–0.724 ms in the lower dimensions and 3% at side 24 in 6 dimensions.
- The offline tensor rules used $14^1, 12^2, 12^3$ velocity nodes. That count grows exponentially with the number of velocity directions. It stayed fixed when the output grid changed.
This reducible family cannot test the proposed $N$ versus $N^D$ cost law. At fixed physics and tolerance, output side, velocity quadrature and solver resolution are distinct choices. Returning dense fields alone requires $N^D$ values per frame. A solver can also evolve a smaller grid and transfer the answer. Neither reduced evolution nor those transfers imply a dimension-independent total cost.

### Additive waves with a one-pair grid baseline


| Dimensions | Side | Median | Worst | Encode ms | Solve ms | Decode ms | Total ms | Best solver | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 24 | 0.10447% | 0.11404% | 0.1877 | 42.77 | 0.2724 | 43.26 | Lin2_0_48_64 | 0.75638% | 1.981 | 0.0458× [0.0424, 0.0469] |
| 4 | 24 | 0.1176% | 0.12259% | 0.1783 | 42.92 | 0.2589 | 43.42 | Lin2_0_64_64 | 0.75953% | 1.997 | 0.046× [0.0434, 0.0471] |
| 6 | 24 | 0.12932% | 0.13469% | 0.1925 | 43.41 | 10.41 | 54.06 | Lin2_0_48_64 | 0.76268% | 12.26 | 0.227× [0.214, 0.228] |

Lin2 was the fastest grid or linear comparator at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
The bank never beat the fastest eligible comparator.
A linearized solver beat the bank at 2D/12, 2D/16, 2D/24, 4D/12, 4D/16, 4D/24, 6D/12, 6D/16, 6D/24.
The one-pair nonlinear grid beat the bank in 9 of 9 panels at the shared target.

The independent verifier fitted an affine lookup in amplitude and wave number to 8 development cases. It performs no time integration. On the same sealed cases its worst errors were 0.080% → 0.085% → 0.771%, versus 0.757% → 0.768% → 0.860% for the bank at side 32. The table matches or beats the solver throughout. We withdraw the inference about algorithmic scaling from this family.

Approximate offline seconds include data, fitting and search. The verifier estimated payback in the highest dimension at about 15,500 native-state queries, or 46,000 counting all three fits. These are approximate cross-hardware estimates, excluding dense outputs. There is no payback established against the lookup.

GPU dispatch dominates the roughly 0.43 ms bank solve and lower-dimensional grid calls. The independent CPU JIT march took 0.061 ms. The lower-dimensional ratios are overhead measurements. The output sides are replicate allocations for solve-only because the side never enters the march at fixed source settings. The menu includes each native mesh. The highest-dimensional result is about 20–25× on this menu, about 18× with a 6-step comparator, float32 untested. The latter estimate uses the verifier’s final-only error of 0.865%. The native states differ and no common downstream quantity was timed. Nonlinearity weakens with dimension as the initial amplitude is spread over more waves. The lowest worst linear errors fall through 76% → 53% → 42%. The [verifier’s supplied values](narrow_verifier.json) are external evidence, separate from the runs replayed here.

The first 6D model failed on development. Its minimum projection error at width 24 was 1.1949%, and its best tensor rollout gave 1.1951%. Spatial compression discarded 0.0027666% of normalized training energy versus 0.00015662% in subsequent velocity compression. Increasing spatial directions from 96 to 192 at fixed velocity rank 128 brought the selected tensor rollout to 0.83128% at width 8. The larger alternative with velocity rank 192 also passed development with width 6 and 262,144 Sobol visits. The preregistered rule kept the smaller passing factor space. The width and site choices are conditional on this architecture.

On the H200 the largest common even side was 32. The four-frame protocol budgeted 128.14 GB after reserving workspace. XLA estimated 122.48 GB at side 32 and 176.01 GB at 34. All native planning arms ran at 32 on open cases. Streaming individual frames could change this limit.

At side 16, final-state ratios were 1.12× → 1.99× → 24.2× and dense ratios were 1.2× → 1.76× → 11.1×.

At side 24, final-state ratios were 1.17× → 1.82× → 22.6× and dense ratios were 1.25× → 1.8× → 2.87×.

At side 32, final-state ratios were 1.17× → 1.92× → 24.1× and dense ratios were 1.16× → 1.67× → 1.43×.

Side 32, tensor bank and fastest qualifying grid, in ms.

| Dimensions | Bank final | Bank decode | Bank dense | Grid final | Grid dense |
|---|---|---|---|---|---|
| 2 | 0.4319 | 0.1122 | 0.5618 | 0.5035 | 0.651 |
| 4 | 0.4481 | 0.1749 | 0.6761 | 0.8611 | 1.126 |
| 6 | 0.4773 | 52.08 | 52.98 | 11.5 | 75.66 |


With the shared 1% ceiling, the median grid-to-bank ratio rose at both dimension increases for the final state at every side and for dense output at sides 16, 24. At 32 points per axis in 6D, the bank spent 52.08 of 52.98 ms on decoding. The dense grid winner spent 61.9 of 75.66 ms transferring fields. A final-state comparison answers a different question from the cost to return every grid value.

At the largest side the dense median fell from 1.67× to 1.43× between the last two dimensions. Resampling ranges overlap. The final-state ratio in the largest dimension was 24.1× [20.3, 24.6], compared with 1.428× [1.426, 1.43] for dense output. The grid evolved 8,000,000 source values to deliver 1,073,741,824 values per field. Spectral and Delta times were effectively tied there. The lower-dimensional final-state differences are fractions of a millisecond and include dispatch overhead.

Selected widths were 6 → 6 → 8. Offline integration used 576 → 65,536 → 16,777,216 tensor sites or 65,536 → 65,536 → 1,048,576 Sobol visits. Training used 92,160 → 29,491,200 → 4,076,863,488 scalar values. These timings cannot support a dimension claim or establish linear sample growth. Each rule was chosen once per dimension and reused at every output side. No sample count versus output resolution was fitted. The auxiliary tables and full training grids still grow by products. A native grid and a dense output each contain $n^d$ entries, but the winning grid may evolve many fewer entries. These short runs with fixed phases cannot determine an asymptotic law.

Each sealed job passed the reference and coupling gates. The replay rebuilt the nonlinear coefficient trajectory with NumPy, reconstructed raw samples, rescored the full fields using saved reference projections and norm blocks, checked the separate final-state invocations and rejected time shifts and case swaps. Grid transfer checks use a second sample of the timed source state produced on the job. The replay does not recompute the reference solution. Large archives have SHA256 entries and lossless XZ copies. The reproduction script verifies those copies and restores missing originals before checking the runs.

## Wider counterstreams

**Historical comparison only.** Every ratio in this earlier study uses the product-basis Galerkin solver at an untuned 64 RK4 steps in float64. The grids were tuned in float32 and float64 unless restricted to one precision. This solver advances a full position grid times a tensor product of per-axis learned velocity functions. It differs from the project’s small global bank. Both grid and product state counts can grow exponentially with dimension.
At equal batch size 2 in 6D, grid time divided by product time was 0.320× [0.320, 0.325] for charge and energy, 0.590× [0.590, 0.594] for dense output and 0.507× [0.506, 0.511] for native state. The dense winners had 512 → 57,600 → 7,077,888 cells versus 256 → 20,736 → 1,728,000 product unknowns. The 6D maximum-batch native grid passed at 0.99848%, only 0.001521 percentage points below the threshold. The reference space gap of 0.016454% exceeds that margin. Eligibility is sensitive to reference uncertainty. Only the measured product configuration was slower throughout. No tuned-model conclusion follows.


With 24 training and 24 development cases per dimension, the median peak error of the resolved linearization was 22.17% → 19.611% → 20.098% across 2 → 4 → 6 dimensions. The strongest of three tables by worst error missed by 40.729% → 58.964% → 80.685%. The simpler two-parameter results cannot be used as evidence for this family.

| Dimensions | x side | m per axis | Position rank | Velocity rank | Width | Tensor sites | Sobol visits | Tensor dev worst | Sobol dev worst |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 16 | 16 | 16 | 16 | 256 | 24 | 64 | 0.68633% | 0.58113% |
| 4 | 12 | 12 | 144 | 144 | 20,736 | 400 | 64 | 0.71831% | 0.91014% |
| 6 | 10 | 12 | 1,000 | 1,728 | 1,728,000 | 8,000 | 64 | 0.91512% | 0.9755% |


All initial Hermite marches missed. The reported miss is a lower bound on the maximum because the search stopped each trial at its first failure. On the initial 8 development cases the empirical basis passed. We increased development to 24 before test because one result was close to the ceiling. That changed all the selected widths. This is an architecture change on open data. The same training cases are used throughout. The empirical basis keeps a full product of the selected factors. Its width counts everything marched online and differs from the narrow study’s count of global basis functions.


The test cases were sealed until the product solver was frozen. Their median linearization errors were 23.438% → 17.699% → 19.348%. The grid search made 1,883 accuracy checks. It retained 240 source and step combinations across services and precisions, including 90 odd counts.


### Charge and energy

| Run | Dimensions | product solver batch | product solver ms | product solver worst | Grid / sides / steps | Grid batch | Grid ms | Grid worst | Grid / product solver |
|---|---|---|---|---|---|---|---|---|---|
| Paired batches | 6 | 2 | 52.72 | 0.30398% | FFT f32 / 8 × 20 / 12 | 2 | 16.9 | 0.95045% | 0.320× [0.320, 0.325] |
| One query | 2 | 1 | 3.57 | 0.27583% | Real f32 / 16 × 20 / 11 | 1 | 1.495 | 0.9917% | 0.419× [0.415, 0.420] |
| One query | 4 | 1 | 9.384 | 0.21344% | Real f32 / 12 × 20 / 11 | 1 | 2.864 | 0.98739% | 0.305× [0.301, 0.309] |
| One query | 6 | 1 | 60.68 | 0.30398% | FFT f32 / 8 × 20 / 12 | 1 | 18.23 | 0.9506% | 0.300× [0.300, 0.301] |
| Batch | 2 | 64 | 0.06708 | 0.27583% | Real f32 / 16 × 24 / 11 | 64 | 0.02437 | 0.98214% | 0.363× [0.361, 0.445] |
| Batch | 4 | 64 | 0.5165 | 0.21344% | FFT f32 / 8 × 20 / 12 | 64 | 0.1385 | 0.92886% | 0.268× [0.267, 0.270] |
| Batch | 6 | 64 | 41.94 | 0.30398% | FFT f32 / 8 × 20 / 12 | 64 | 14.02 | 0.95056% | 0.334× [0.332, 0.335] |


### Dense fields

| Run | Dimensions | product solver batch | product solver ms | product solver worst | Grid / sides / steps | Grid batch | Grid ms | Grid worst | Grid / product solver |
|---|---|---|---|---|---|---|---|---|---|
| Paired batches | 6 | 2 | 54.4 | 0.43638% | FFT f32 / 8 × 24 / 12 | 2 | 32.11 | 0.98152% | 0.590× [0.590, 0.594] |
| One query | 2 | 1 | 3.548 | 0.43138% | Real f32 / 16 × 32 / 12 | 1 | 1.731 | 0.89337% | 0.488× [0.480, 0.490] |
| One query | 4 | 1 | 9.334 | 0.38389% | Real f32 / 16 × 28 / 12 | 1 | 3.589 | 0.90203% | 0.385× [0.383, 0.386] |
| One query | 6 | 1 | 62.68 | 0.43638% | FFT f32 / 8 × 24 / 12 | 1 | 32.33 | 0.98149% | 0.516× [0.515, 0.517] |
| Batch | 2 | 64 | 0.06658 | 0.43138% | Real f64 / 16 × 32 / 12 | 64 | 0.02718 | 0.89236% | 0.408× [0.400, 0.486] |
| Batch | 4 | 64 | 0.5277 | 0.38389% | FFT f32 / 10 × 24 / 12 | 64 | 0.2191 | 0.88872% | 0.415× [0.415, 0.417] |
| Batch | 6 | 16 | 44.27 | 0.43638% | FFT f32 / 8 × 24 / 12 | 4 | 29.96 | 0.98147% | 0.677× [0.670, 0.683] |


### Native state

| Run | Dimensions | product solver batch | product solver ms | product solver worst | Grid / sides / steps | Grid batch | Grid ms | Grid worst | Grid / product solver |
|---|---|---|---|---|---|---|---|---|---|
| Paired batches | 6 | 2 | 52.77 | 0.43279% | FFT f32 / 8 × 24 / 47 | 2 | 26.77 | 0.99846% | 0.507× [0.506, 0.511] |
| One query | 2 | 1 | 3.5 | 0.31655% | Real f32 / 16 × 32 / 40 | 1 | 1.301 | 0.98898% | 0.372× [0.370, 0.377] |
| One query | 4 | 1 | 9.303 | 0.38389% | Real f32 / 16 × 28 / 40 | 1 | 2.825 | 0.98042% | 0.304× [0.303, 0.304] |
| One query | 6 | 1 | 60.71 | 0.43279% | FFT f32 / 8 × 24 / 47 | 1 | 27.7 | 0.99845% | 0.456× [0.455, 0.456] |
| Batch | 2 | 64 | 0.06643 | 0.31655% | Real f32 / 16 × 32 / 40 | 64 | 0.02022 | 0.98898% | 0.304× [0.298, 0.455] |
| Batch | 4 | 64 | 0.5177 | 0.38389% | FFT f32 / 10 × 24 / 40 | 64 | 0.17 | 0.96504% | 0.328× [0.326, 0.330] |
| Batch | 6 | 64 | 41.53 | 0.43279% | FFT f32 / 8 × 24 / 47 | 32 | 23.02 | 0.99848% | 0.554× [0.551, 0.555] |


Allowing single precision matters. If the grids also have to use double precision, the 6D batched ratio becomes 1.232× [1.220, 1.240] for dense output and 1.100× [1.094, 1.101] for state. The charge-and-energy ratio remains below unity at 0.668× [0.664, 0.669]. At equal batch size the double-only dense ratio is 1.050× [1.049, 1.054]. These are post hoc restrictions on the measured menu. The requested comparison permits both precisions wherever they pass.

From 2D through 6D, batching improved tensor state throughput by 52.7× → 18× → 1.46× and grid throughput by 64.3× → 16.6× → 1.2×. Treat 2D single queries as overhead-bound. The CPU product solver is faster there and batching removes most of the per-query cost. The 4D timings also depend strongly on amortizing fixed costs and using the GPU efficiently. The 6D march gains much less from batching and is dominated by work on large arrays. The launch measurement is a scale check. We do not subtract it from any time.


| Dimensions | Data s | Fit s | Tensor assembly s | Tensor rebuild s | Sobol rebuild s |
|---|---|---|---|---|---|
| 2 | 0.8395 | 0.4608 | 0.001989 | 1.302 | 1.304 |
| 4 | 1.664 | 1.162 | 0.002091 | 2.828 | 2.83 |
| 6 | 20.61 | 1.763 | 0.002411 | 22.38 | 22.38 |

Payback assumes repeated queries of the same kind. Divide offline cost by the measured per-query saving and round up. A dash means no positive saving at equal error. Search charges the full expanded development exercise, including reference checks, in place of the rebuild. This is a budget estimate from a separate allocation. Neither estimate includes earlier discarded architectures or deployment overhead.

Neither product solver has a finite payback against the best eligible grid in any of the 21 primary and equal-batch comparisons. This applies only to the earlier untuned configuration. The double-only sensitivity above is a separate calculation.

The product solver compresses velocity, yet still evolves a full spatial grid times a product velocity basis. It applies dense matrices along each axis at every Runge–Kutta stage. The winning grids use local stencils or Fourier shifts and can run in single precision. The degree of compression alone does not predict elapsed time. A small fixed Sobol budget works here because the projected operators use marginal integrals. It gives no evidence that a general coupled phase-space quadrature would scale the same way. The test rejects the three specific interpolation baselines. It cannot exclude a better surrogate. The results describe a fixed output size and a short test cohort. They leave scaling with resolution, alternative time integration for the product solver and late saturation open.


Timing job 8494166 rejected all 876 case swaps and 596 time shifts. The largest scaled replay gap was 4.85e-15. NumPy recomputed charge errors and field energy. SciPy and NumPy reconstructed product solver samples from the position slices and velocity factors. Fixed-subset errors use raw reference samples. Full distribution norms rely on the job’s saved block sums. A separate reduction of raw timing arrays and job errors reproduced 126 ratios and intervals across both product solver rules, the full grid menu and each precision separately. The first replay stopped when the energy check tried to scale a decoded JSON list. Converting it to a NumPy array fixed the reader. No scores or tolerances changed.


## Three reduced models on the same wide family


We regenerated the full training fields and measured the span on 24 development cases per dimension. With 24 runs and all 96 training snapshots the best possible global errors were 1.5994% → 19.223% → 29.681%. The fit uses the target-grid norm and permits independent coefficients at each output time. The diagnostic factor ranks test a different space. They combine any retained position mode with any retained joint velocity mode.


| Dimensions | Job tag | Inputs | Global span floor | Diagnostic ranks | Factor floor | Selected ranks | Unknowns | Selected floor | Worst rollout |
|---|---|---|---|---|---|---|---|---|---|
| 2 | xFit1 | 8 | 1.5994% | 16 × 16 | 1.825e-06% | 14 × 16 | 224 | 0.48221% | 0.82363% |
| 4 | xPlus2 | 12 | 19.223% | 64 × 64 | 0.32545% | 48 × 64 | 3,072 | 0.883% | 0.9851% |
| 6 | xLong3 | 16 | 29.681% | 128 × 256 | 0.47792% | 112 × 192 | 21,504 | 0.68951% | 0.90124% |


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

### 2 dimensions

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


At 6D the global POD surrogate with 1,536 training runs and 6,144 modes projects to 0.46609%. Its actual trajectory reaches 1.9139% dense error and 1.3343% common error. The best available coefficients can represent the snapshots. That does not guarantee accurate dynamics. At rank 384, the smaller cohort already showed instability with 707.6% dense error. Every stage pays for the full factor derivative and two matrix-vector products with a 6,144 × 61,440 matrix. The independent verifier reports final errors 0.9195% → 0.9186% → 0.9431% for 64 → 32 → 16 steps and little precision sensitivity. These final-frame checks argue against time step or roundoff as the explanation for the trajectory miss. They cannot identify a unique closure error. No larger global POD surrogate was tested.

In single queries the lowest-dimensional global POD surrogate does beat the grid for state, common and dense outputs, by 1.255× → 1.214× → 1.420×. In pairs the corresponding ratios fall to 0.802× → 0.844× → 0.914×. Its dense pair interval includes equality. These short calls are sensitive to GPU overhead. The fastest method can change with the batch size. The single-query and batch ratios use separate timed invocations.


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

The extended bank met the 1% full-distribution target through $T=0.9$. The worst full-distribution errors were 0.71914% with the original bank and 0.34569% after retraining. The latter corresponds to 1.135% of the perturbation at its worst. The harder perturbation criterion would fail. Even fitting every answer separately gives 1.1306% worst error relative to the perturbation. Increasing only the number of time steps cannot fix that representation limit.

All 64,997 swapped-case checks and 63,453 shifted-time checks rejected the corrupted data. Largest accepted scaled replay gap was 7.49e-11.
Excluded job 8496870 after 100 seconds because the full training covariance exhausted GPU memory. Training was repeated in two passes.

Excluded job 8494933 (xFit3) after 751 seconds. The allocator reported out-of-memory errors during the original joint fit. The recovery job operates in smaller blocks.

Excluded sLimit, job 8493467 (125 seconds). XLA ran out of memory tuning an oversized native allocation. No measurements from this job enter a comparison.

Rejected cold-beam comparison 8490482 (1843 seconds) after GPU allocation failures. Its clocks and errors are excluded. The replacement keeps the reference on the host and adds the background during the last drift. See the memory amendment in the design.
Rejected rN3 in job 8491530 after 243 seconds. Native cold-beam storage exhausted GPU memory. No partial scores or clocks enter the search.
Open questions include nonlinear saturation, transfer to larger output grids, and whether the product basis can be compressed further. The original wider comparison fixed the product time step and precision. The follow-up reuses its test inputs. The position sampling study uses a separate fresh cohort. Threshold matches depend on the finite solver menu.

Tufts gpu partition, vlasov4d-onepct namespace. 107 jobs used 37.6967 GPU-hours. All accepted jobs enabled double precision and highest matmul precision. The wide-family comparator menus explicitly include single precision. The empirical quadrature round used 15 jobs and 3.3325 GPU-hours. The sampling sweep used 23 jobs and 5.8622 GPU-hours including exclusions. The three-model follow-up used 9 jobs and 3.3831 GPU-hours, including exclusions. The wider one-period study used 17 jobs and 2.2797 GPU-hours, including all exploratory runs. The coupled nonlinear study used 11 jobs and 1.8628 GPU-hours. The verification follow-up used 19 jobs and 17.4256 GPU-hours, including failed allocations. The initial study used 13 jobs and 3.5508 GPU-hours.

Jobs 8490452, 8490454, 8490453, 8490480, 8490544, 8490481, 8491124, 8490412, 8490413, 8491585, 8491252, 8491255, 8492109, 8492340, 8491591, 8491817, 8490479, 8491547, 8491542, 8491544, 8491545, 8491543, 8491622, 8491546, 8491541, 8493517, 8493482, 8493449, 8493450, 8493451, 8493422, 8493551, 8493550, 8493549, 8493481, 8491831, 8492068, 8492083, 8492067, 8491840, 8494166, 8493963, 8493964, 8493965, 8494058, 8494059, 8494060, 8494037, 8494038, 8494039, 8493946, 8494112, 8494108, 8494113, 8494109, 8494110, 8494111, 8494972, 8494935, 8494934, 8495986, 8496146, 8494990, 8494957, 8495299, 8496908, 8496876, 8496875, 8496874, 8496873, 8496872, 8496871, 8496917, 8497444, 8497443, 8497442, 8497461, 8497460, 8497459, 8497394, 8497393, 8497392, 8497391, 8497390, 8497389, 8497388, 8497387, 8498557, 8498556, 8498555, 8498495, 8498494, 8498493, 8498471, 8498470, 8498469, 8498497, 8498496, 8498558, 8498834, 8498833, 8498832.
Full-grid replay reuses job-computed reference projections and block sums. Raw-sample replay checks the reconstruction without those projections. The jobs listed above were accepted. Results are in experiments/vlasov4d-onepct on exp/2026-12-19-vlasov4d-onepct.
