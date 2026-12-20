# Vlasov–Poisson lane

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


## What happens over a longer cold-beam transient?

The extended bank met the 1% full-distribution target through $T=0.9$. The worst full-distribution errors were 0.71914% with the original bank and 0.34569% after retraining. The latter corresponds to 1.135% of the perturbation at its worst. The harder perturbation criterion would fail. Even fitting every answer separately gives 1.1306% worst error relative to the perturbation. Increasing only the number of time steps cannot fix that representation limit.

All 62,564 swapped-case checks and 61,491 shifted-time checks rejected the corrupted data. Largest accepted scaled replay gap was 7.49e-11.

Excluded job 8494933 (xFit3) after 751 seconds. The allocator reported out-of-memory errors during the original joint fit. The recovery job operates in smaller blocks.

Excluded sLimit, job 8493467 (125 seconds). XLA ran out of memory tuning an oversized native allocation. No measurements from this job enter a comparison.

Rejected cold-beam comparison 8490482 (1843 seconds) after GPU allocation failures. Its clocks and errors are excluded. The replacement keeps the reference on the host and adds the background during the last drift. See the memory amendment in the design.
Rejected rN3 in job 8491530 after 243 seconds. Native cold-beam storage exhausted GPU memory. No partial scores or clocks enter the search.
Open questions include nonlinear saturation, transfer to larger output grids, and whether the product basis can be compressed further. The original wider comparison fixed the product time step and precision. The follow-up reuses its test inputs. A fresh external cohort remains open. Threshold matches depend on the finite solver menu.

Tufts gpu partition, vlasov4d-onepct namespace. 66 jobs used 26.6497 GPU-hours. All accepted jobs enabled double precision and highest matmul precision. The wide-family comparator menus explicitly include single precision. The three-model follow-up used 6 jobs and 1.5308 GPU-hours, including exclusions. The wider one-period study used 17 jobs and 2.2797 GPU-hours, including all exploratory runs. The coupled nonlinear study used 11 jobs and 1.8628 GPU-hours. The verification follow-up used 19 jobs and 17.4256 GPU-hours, including failed allocations. The initial study used 13 jobs and 3.5508 GPU-hours.

Jobs 8490452, 8490454, 8490453, 8490480, 8490544, 8490481, 8491124, 8490412, 8490413, 8491585, 8491252, 8491255, 8492109, 8492340, 8491591, 8491817, 8490479, 8491547, 8491542, 8491544, 8491545, 8491543, 8491622, 8491546, 8491541, 8493517, 8493482, 8493449, 8493450, 8493451, 8493422, 8493551, 8493550, 8493549, 8493481, 8491831, 8492068, 8492083, 8492067, 8491840, 8494166, 8493963, 8493964, 8493965, 8494058, 8494059, 8494060, 8494037, 8494038, 8494039, 8493946, 8494112, 8494108, 8494113, 8494109, 8494110, 8494111, 8494972, 8494935, 8494934, 8494990, 8494957.
Full-grid replay reuses job-computed reference projections and block sums. Raw-sample replay checks the reconstruction without those projections. The jobs listed above were accepted. Results are in experiments/vlasov4d-onepct on exp/2026-12-19-vlasov4d-onepct.
