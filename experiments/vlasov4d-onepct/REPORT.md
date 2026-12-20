# Accuracy and cost of the trained Vlasov–Poisson bank

12 held-out cases, each on nine output grids, passed the 1% perturbation target. The largest errors over the full ladder were 0.2755% for Landau, 0.16071% for Two-stream, 0.35212% for Cold beams.
These are final accuracy results for 4 fresh cases per family on 9 grids from 32 to 160 points per axis. All parameter boxes are narrow. The grids reuse the same coefficients for each case. The cold beams cover only a short transient.

At side 160, the updated search gives these within-job comparisons. Each method meets the common threshold. The solver may be less accurate than the bank. A ratio above unity favors the bank.

| Family | Bank ms | Bank worst | Cheapest eligible | Solver ms | Solver worst | Ratio and interval |
|---|---|---|---|---|---|---|
| Landau | 68.28 | 0.27494% | Lin4_0_160_48 | 25.14 | 0.30178% | 0.368× [0.363, 0.369] |
| Two-stream | 73.18 | 0.16071% | Real_10_32_88 | 38.26 | 0.92863% | 0.523× [0.518, 0.53] |
| Cold beams | 69.3 | 0.23937% | Delta_56_108_8 | 156.1 | 0.93851% | 2.25× [2.23, 2.26] |

At side 160 the cold-beam ratio is 2.25× at the shared 1% threshold and 3.63× when the solver must also match the bank’s median and worst errors. The refined search conditions its intervals on the first-case rejection screen. Landau favors a linearized solver. Two-stream favors the local stencil by a small margin over the spectral solver.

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
At side 160 the old job gave 38.9 ms for FD8_10_32_88 versus 41.1 ms for FFT_6_40_88. Here are the new times within a single job at the former stencil winner’s grid and step count. The time differences are small.

| Run | Median | Worst | Total ms |
|---|---|---|---|
| FFT_10_32_88 | 0.76157% | 0.831% | 38.689 |
| Delta_10_32_88 | 0.76157% | 0.831% | 39.119 |
| FD8_10_32_88 | 0.85207% | 0.92258% | 38.642 |
| Real_10_32_88 | 0.85807% | 0.92863% | 38.258 |


### Cold beams on the common menu


| Side | Job | GPU | Bank worst | Bank ms | Cheapest | Solver worst | Solver ms | Ratio and interval |
|---|---|---|---|---|---|---|---|---|
| 112 | 8491545 | NVIDIA A100 80GB PCIe | 0.23933% | 43.636 | FFT_56_112_8 | 0.88205% | 172.84 | 3.96× [3.94, 3.97] |
| 128 | 8491545 | NVIDIA A100 80GB PCIe | 0.23937% | 67.942 | Delta_56_108_8 | 0.93852% | 237.01 | 3.49× [3.49, 3.49] |
| 144 | 8491543 | NVIDIA H200 | 0.23937% | 47.462 | Delta_56_108_8 | 0.93851% | 127.24 | 2.68× [2.67, 2.69] |
| 160 | 8491622 | NVIDIA H200 | 0.23937% | 69.086 | Delta_56_108_8 | 0.93851% | 155.25 | 2.25× [2.24, 2.26] |


| Side | Delta | FD8 | FFT | Real |
|---|---|---|---|---|
| 112 | 3.97× [3.96, 3.98] | 17.4× [17.4, 17.5] | 3.96× [3.94, 3.97] | 13.9× [13.9, 14] |
| 128 | 3.49× [3.49, 3.49] | 12× [11.9, 12] | 4.05× [4.04, 4.06] | 9.72× [9.71, 9.73] |
| 144 | 2.68× [2.67, 2.69] | 7.38× [7.36, 7.39] | 3.08× [2.77, 3.08] | 7.07× [7.05, 7.08] |
| 160 | 2.25× [2.24, 2.26] | 6.21× [6.21, 6.22] | 2.55× [2.32, 2.56] | 6.01× [6, 6.03] |


![Stage times and eligible solver times with worst errors](figures/rN1.png)


![Stage times and eligible solver times with worst errors](figures/rN2.png)


![Stage times and eligible solver times with worst errors](figures/rN3b.png)

Cold beams at two tolerances. The shared threshold allows up to 1% for each method. The stricter search also requires the solver to match or improve both the bank median and its worst error. Both limits and the winner are recomputed in each paired bootstrap draw. Errors show median / worst. Times give encode / solve / output / total in ms. Output includes interpolation for transferred solutions and reconstruction for the bank.

| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 112 | 0.22757% / 0.23933% | 0.2333 / 7.447 / 35.94 / 43.64 | FFT_56_112_8 | 0.84286% / 0.88205% | 5.083 / 111 / 56.69 / 172.8 | 3.96× [3.94, 3.97] | Delta_80_112_8 | 0.14782% / 0.15182% | 10.17 / 231.7 / 71.55 / 313.5 | 7.18× [7.17, 7.2] |
| 128 | 0.22761% / 0.23937% | 0.2107 / 7.457 / 60.3 / 67.94 | Delta_56_108_8 | 0.90195% / 0.93852% | 4.871 / 103.2 / 129 / 237 | 3.49× [3.49, 3.49] | FFT_80_128_8 | 0.071046% / 0.074082% | 13.28 / 296.6 / 110.7 / 420.7 | 6.19× [6.19, 6.2] |
| 144 | 0.22761% / 0.23937% | 0.1155 / 7.025 / 40.31 / 47.46 | Delta_56_108_8 | 0.90194% / 0.93851% | 2.468 / 42.67 / 82.07 / 127.2 | 2.68× [2.67, 2.69] | Delta_80_120_8 | 0.12181% / 0.12346% | 5.627 / 115 / 98.04 / 218.7 | 4.61× [4.6, 4.61] |
| 160 | 0.22761% / 0.23937% | 0.1045 / 7.165 / 61.8 / 69.09 | Delta_56_108_8 | 0.90194% / 0.93851% | 2.377 / 42.29 / 110.4 / 155.2 | 2.25× [2.24, 2.26] | Delta_80_120_8 | 0.12181% / 0.12346% | 5.549 / 114.4 / 130.6 / 250.5 | 3.63× [3.62, 3.63] |


#### Where the cold-beam search stops

Each column shows the nearest smaller value tested with the other two coordinates and method fixed. If that point passes, the next failing point below it is also shown where available. Errors are case maxima except for entries labeled screen, which already failed on the first case. Short marches include timed linear interpolation to the required frames. Eligibility for the stricter match also depends on the median.

| Side | Match | Winner | Smaller position | Smaller velocity | Fewer steps |
|---|---|---|---|---|---|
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

| Side | Job | GPU | Candidates | Screen failures | Timed |
|---|---|---|---|---|---|
| 160 | 8491840 | NVIDIA H200 | 477 | 404 | 73 |

Cold beams at two tolerances. The shared threshold allows up to 1% for each method. The stricter search also requires the solver to match or improve both the bank median and its worst error. Both limits and the winner are recomputed in each paired bootstrap draw. Errors show median / worst. Times give encode / solve / output / total in ms. Output includes interpolation for transferred solutions and reconstruction for the bank.

| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 0.22761% / 0.23937% | 0.1315 / 7.32 / 61.84 / 69.3 | Delta_56_108_8 | 0.90194% / 0.93851% | 2.514 / 42.7 / 110.9 / 156.1 | 2.25× [2.23, 2.26] | Delta_80_116_8 | 0.17441% / 0.17552% | 5.449 / 117.7 / 128.5 / 251.5 | 3.63× [3.61, 3.63] |


| Side | Delta | FD8 | FFT | Real |
|---|---|---|---|---|
| 160 | 2.25× [2.23, 2.26] | 6.22× [6.19, 6.24] | 2.55× [2.31, 2.56] | 5.98× [5.98, 5.99] |


#### Where the cold-beam search stops

Each column shows the nearest smaller value tested with the other two coordinates and method fixed. If that point passes, the next failing point below it is also shown where available. Errors are case maxima except for entries labeled screen, which already failed on the first case. Short marches include timed linear interpolation to the required frames. Eligibility for the stricter match also depends on the median.

| Side | Match | Winner | Smaller position | Smaller velocity | Fewer steps |
|---|---|---|---|---|---|
| 160 | Threshold | Delta_56_108_8 | 52 · 2.5003% · screen | 104 · 1.057% · screen | 4 · 1.4141% · screen |
| 160 | Strict | Delta_80_116_8 | 76 · 0.37259% · fails | 112 · 0.26603% · fails | 4 · 1.4028% · screen |


![Refined menu stage times and errors](figures/uN3.png)

The raw checks rescore a fixed sub-lattice without any reference projections. Sparse samples can miss errors elsewhere. The full grid remains the qualification metric.

| Run | Sides | Worst raw sample error | Rejected swaps | Rejected shifts |
|---|---|---|---|---|
| rL0 | 7 | 0.25672% | 28 | 28 |
| rL1 | 2 | 0.25672% | 8 | 8 |
| rN1 | 2 | 0.46166% | 8 | 8 |
| rN2 | 1 | 0.46166% | 4 | 4 |
| rN3b | 1 | 0.46166% | 4 | 4 |
| rT0 | 7 | 0.16312% | 28 | 28 |
| rT1 | 2 | 0.16312% | 8 | 8 |
| uN3 | 1 | 0.46166% | 4 | 4 |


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
The first passing choice stayed fixed as output side increased from 12 to 24 in every dimension. The velocity node counts were 14, 144, 1,728. These data do not support a linear sample law in the output side. The node count rose sharply with dimension under tensor quadrature. Sparse alternatives were not tested.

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
The experiment does not establish the proposed $N$ versus $N^D$ cost law. At fixed physics and tolerance, output side, velocity quadrature and solver resolution are distinct choices. Returning dense fields alone requires $N^D$ values per frame. A solver can also evolve a smaller grid and transfer the answer. Neither reduced evolution nor those transfers imply a dimension-independent total cost.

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

## Historical comparison with unequal solver menus

All matches require the bank and comparator to pass 1% on every case. A ratio above unity means the bank was quicker. Intervals resample cases together and repeat the search for the cheapest passing configuration. They use 2,000 draws at seed 20261211. They describe this cohort and this menu. They exclude training and machine variability.

Each comparison uses one allocation, including a fresh bank timing. The source can be smaller or larger than the output grid. Transfer time is included. A dash denotes no eligible point estimate. The [complete tables](MENU.md) give every timed error, the fastest native and coarse matches, the smallest passing coarse source and the number of draws without a match.

The FFT-applied stencil showed effective time-splitting orders of 1.993 and 2.002. The derivative and Laplacian symbols gave final orders of 7.954 and 7.962. The grid varied too. This check alone cannot validate spatial order on fields.

| Side | Steps | Median error | Worst error |
|---|---|---|---|
| 32 | 16 | 0.18158% | 0.18347% |
| 64 | 32 | 0.045628% | 0.046109% |
| 128 | 64 | 0.011393% | 0.011513% |


### Landau on NVIDIA H200 in job 8490480

![Synchronized latency by stage and eligible method](figures/matchL.png)
![Largest grid at the shared threshold](figures/fixedL.png)

| Side | Bank worst | Bank ms | Fastest eligible | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|
| 32 | 0.26818% | 44.64 | Lin2_0_32_88 | 0.43663% | 2.705 | 0.0606× [0.0526, 0.061] |
| 48 | 0.2755% | 44.86 | Lin2_0_48_88 | 0.43663% | 3.027 | 0.0675× [0.0561, 0.0678] |
| 64 | 0.26872% | 45.34 | Lin2_0_48_88 | 0.43663% | 3.365 | 0.0742× [0.0701, 0.0764] |
| 80 | 0.27494% | 46.26 | Lin2_0_80_88 | 0.43663% | 4.168 | 0.0901× [0.0822, 0.0906] |
| 96 | 0.27494% | 47.92 | Lin2_0_48_88 | 0.43663% | 5.785 | 0.121× [0.118, 0.122] |
| 112 | 0.27494% | 50.44 | Lin2_0_48_88 | 0.43663% | 8.295 | 0.164× [0.163, 0.167] |
| 128 | 0.27494% | 54.46 | Lin2_0_48_88 | 0.43663% | 12.25 | 0.225× [0.222, 0.226] |
| 144 | 0.27494% | 60.13 | Lin2_0_144_88 | 0.43663% | 18.03 | 0.3× [0.297, 0.302] |
| 160 | 0.27494% | 68.73 | Lin2_0_160_88 | 0.43663% | 26.11 | 0.38× [0.375, 0.384] |

The following ratios include transfer. Each column searches only that method.

| Side | Delta | FD8 | FFT | Lin2 | Lin4 |
|---|---|---|---|---|---|
| 32 | 0.164× [0.163, 0.166] | 0.178× [0.17, 0.18] | 0.162× [0.153, 0.165] | 0.0606× [0.0526, 0.061] | — |
| 48 | 0.195× [0.188, 0.197] | 0.208× [0.206, 0.209] | 0.19× [0.188, 0.19] | 0.0675× [0.0561, 0.0678] | — |
| 64 | 0.21× [0.202, 0.212] | 0.223× [0.214, 0.224] | 0.203× [0.196, 0.205] | 0.0742× [0.0701, 0.0764] | — |
| 80 | 0.242× [0.235, 0.243] | 0.254× [0.245, 0.255] | 0.233× [0.23, 0.234] | 0.0901× [0.0822, 0.0906] | — |
| 96 | 0.278× [0.276, 0.28] | 0.289× [0.28, 0.29] | 0.273× [0.266, 0.274] | 0.121× [0.118, 0.122] | — |
| 112 | 0.333× [0.331, 0.334] | 0.344× [0.338, 0.345] | 0.327× [0.317, 0.331] | 0.164× [0.163, 0.167] | — |
| 128 | 0.398× [0.39, 0.401] | 0.406× [0.398, 0.408] | 0.391× [0.39, 0.392] | 0.225× [0.222, 0.226] | — |
| 144 | 0.52× [0.516, 0.523] | 0.526× [0.521, 0.528] | 0.51× [0.506, 0.515] | 0.3× [0.297, 0.302] | — |
| 160 | 0.601× [0.598, 0.604] | 0.602× [0.6, 0.604] | 0.589× [0.583, 0.592] | 0.38× [0.375, 0.384] | — |

The linearized solver was fastest at sides 32, 48, 64, 80, 96, 112, 128, 144, 160.
At side 160, the smallest worst-case error of any linearized method was 0.43663%.

### Two-stream on NVIDIA H200 in job 8490481

![Synchronized latency by stage and eligible method](figures/matchT.png)
![Largest grid at the shared threshold](figures/fixedT.png)

| Side | Bank worst | Bank ms | Fastest eligible | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|
| 32 | 0.16067% | 49.54 | FFT_6_40_88 | 0.67743% | 10.21 | 0.206× [0.172, 0.209] |
| 48 | 0.16071% | 49.78 | FFT_6_40_88 | 0.67736% | 10.48 | 0.211× [0.177, 0.213] |
| 64 | 0.16071% | 49.91 | FFT_6_40_88 | 0.67736% | 10.98 | 0.22× [0.182, 0.222] |
| 80 | 0.16071% | 51.34 | FFT_6_40_88 | 0.67736% | 12.58 | 0.245× [0.198, 0.248] |
| 96 | 0.16071% | 53.08 | FFT_6_40_88 | 0.67736% | 14.61 | 0.275× [0.232, 0.276] |
| 112 | 0.16071% | 55.35 | FD8_10_32_88 | 0.92258% | 17.64 | 0.319× [0.294, 0.322] |
| 128 | 0.16071% | 58.93 | FD8_10_32_88 | 0.92258% | 22.18 | 0.376× [0.35, 0.382] |
| 144 | 0.16071% | 64.99 | FD8_10_32_88 | 0.92258% | 29.86 | 0.459× [0.454, 0.468] |
| 160 | 0.16071% | 73.89 | FD8_10_32_88 | 0.92258% | 38.87 | 0.526× [0.52, 0.536] |

The following ratios include transfer. Each column searches only that method.

| Side | Delta | FD8 | FFT | Lin2 | Lin4 |
|---|---|---|---|---|---|
| 32 | 0.218× [0.179, 0.222] | 0.213× [0.211, 0.217] | 0.206× [0.172, 0.209] | — | — |
| 48 | 0.223× [0.185, 0.227] | 0.217× [0.206, 0.219] | 0.211× [0.177, 0.213] | — | — |
| 64 | 0.233× [0.196, 0.236] | 0.227× [0.219, 0.229] | 0.22× [0.182, 0.222] | — | — |
| 80 | 0.258× [0.202, 0.261] | 0.247× [0.223, 0.254] | 0.245× [0.198, 0.248] | — | — |
| 96 | 0.288× [0.232, 0.289] | 0.277× [0.248, 0.284] | 0.275× [0.236, 0.276] | — | — |
| 112 | 0.337× [0.305, 0.342] | 0.319× [0.311, 0.324] | 0.324× [0.294, 0.327] | — | — |
| 128 | 0.398× [0.366, 0.401] | 0.376× [0.374, 0.385] | 0.383× [0.35, 0.385] | — | — |
| 144 | 0.503× [0.473, 0.509] | 0.459× [0.454, 0.468] | 0.486× [0.459, 0.492] | — | — |
| 160 | 0.575× [0.548, 0.579] | 0.526× [0.52, 0.536] | 0.556× [0.532, 0.563] | — | — |

No linearized entry won the full menu.
At side 160, the smallest worst-case error of any linearized method was 3.322%.

### Cold beams on NVIDIA H200 in job 8490544

![Synchronized latency by stage and eligible method](figures/matchN.png)
![Largest grid at the shared threshold](figures/fixedN.png)

| Side | Bank worst | Bank ms | Fastest eligible | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|
| 32 | 0.35212% | 7.487 | FFT_64_120_8 | 0.66822% | 80.09 | 10.7× [10.7, 10.9] |
| 48 | 0.25619% | 7.976 | Delta_56_112_8 | 0.80501% | 53.83 | 6.75× [6.71, 6.87] |
| 64 | 0.21592% | 9.026 | Delta_56_112_8 | 0.66784% | 56.1 | 6.22× [6.15, 6.26] |
| 80 | 0.23034% | 11.11 | Delta_56_112_8 | 0.82333% | 63.73 | 5.74× [5.7, 5.8] |
| 96 | 0.23825% | 15.06 | Delta_56_112_8 | 0.87552% | 70.85 | 4.7× [4.62, 4.74] |
| 112 | 0.23933% | 21.44 | FFT_56_112_8 | 0.88205% | 73.73 | 3.44× [3.42, 3.44] |
| 128 | 0.23937% | 31.61 | Delta_56_112_8 | 0.88339% | 95.32 | 3.02× [2.99, 3.03] |
| 144 | 0.23937% | 46.71 | Delta_56_112_8 | 0.88338% | 131.6 | 2.82× [2.78, 2.84] |
| 160 | 0.23937% | 67.73 | Delta_56_112_8 | 0.88338% | 159.9 | 2.36× [2.34, 2.37] |

The following ratios include transfer. Each column searches only that method.

| Side | Delta | FD8 | FFT |
|---|---|---|---|
| 32 | 10.7× [10.7, 10.9] | 53.7× [53.5, 54.6] | 10.7× [10.7, 10.9] |
| 48 | 6.75× [6.71, 6.87] | 50.9× [35, 52] | 10.3× [10.2, 10.5] |
| 64 | 6.22× [6.15, 6.26] | 31.4× [31.1, 31.6] | 8.97× [8.88, 9.04] |
| 80 | 5.74× [5.7, 5.8] | 26.6× [26.4, 27] | 8.41× [8.33, 8.52] |
| 96 | 4.7× [4.62, 4.74] | 19.2× [18.8, 19.3] | 6.71× [6.58, 6.76] |
| 112 | 3.44× [3.43, 3.44] | 14.9× [14.8, 14.9] | 3.44× [3.42, 3.44] |
| 128 | 3.02× [2.99, 3.03] | 10.6× [10.6, 10.7] | 4.03× [3.99, 4.05] |
| 144 | 2.82× [2.79, 2.84] | 7.5× [7.43, 7.53] | 3.58× [2.78, 3.6] |
| 160 | 2.36× [2.34, 2.37] | 6.29× [6.25, 6.32] | 2.92× [2.34, 2.93] |

No native comparator passed at sides 32, 48, 64, 80. The eligible solvers there used larger source grids and returned samples at the requested nodes.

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

## Historical dimension comparison on a separable family

The fastest eligible solver divided by bank time does not increase consistently with dimension. The point estimates do not support a general growing advantage.

This is a separate Landau test. The bank uses the same learned velocity features in each direction. It solves one marginal equation by symmetry, then sums its contributions. This omits interactions between directions. The fully nonlinear reference includes them. The linearized solver also exploits symmetry.

Job 8491124 on NVIDIA H200 returned 4 fields per query. The tested sides are deliberately small. A native solve can fail even when a transferred output at the same nodes is accurate.

| Dimensions | Fine gap | Time estimate | First width | Rule | Actual nodes | Tensor nodes | Timed worst | Bank slope |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.15268% | 0.0028131% | 16 | 40 | 280 | 280 | 0.11404% | 0.00344 |
| 4 | 0.15268% | 0.0028131% | 16 | 40 | 280 | 78400 | 0.12259% | -0.00367 |
| 6 | 0.15268% | 0.0028131% | 16 | 40 | 280 | 21952000 | 0.13469% | 0.156 |

The first passing pair minimizes width and then velocity rule across all cases and sizes. The timed pair was fixed at width 24 and rule 96. Nodes are used in offline assembly. Tensor nodes count a hypothetical product without symmetry. The bank slope is a log time versus log side fit. Changing output size does not change this rule. A linear growth law for the required quadrature cannot be inferred.

![Time against dimension](figures/dimension.png)

![Time against side](figures/side.png)
The dimension advantage here belongs to separability. A single marginal is reused at every dimension. Comparing it with full grids cannot test sample growth for coupled problems. The linearized solver already exploits this structure and wins throughout.

| Dimensions | Side | FFT stencil | Spectral | Perturbation FFT | Linear Strang | Linear fourth order |
|---|---|---|---|---|---|---|
| 2 | 12 | 0.106× [0.0979, 0.108] | 0.0979× [0.0958, 0.108] | 0.102× [0.0986, 0.106] | 0.0512× [0.0425, 0.0518] | — |
| 2 | 16 | 0.101× [0.0964, 0.107] | 0.106× [0.0966, 0.108] | 0.108× [0.0999, 0.109] | 0.044× [0.0411, 0.0514] | — |
| 2 | 24 | 0.103× [0.0968, 0.104] | 0.102× [0.0963, 0.103] | 0.107× [0.099, 0.108] | 0.0512× [0.0409, 0.0515] | — |
| 4 | 12 | 0.203× [0.196, 0.206] | 0.172× [0.167, 0.173] | 0.176× [0.169, 0.178] | 0.0459× [0.0409, 0.0503] | — |
| 4 | 16 | 0.205× [0.202, 0.206] | 0.169× [0.165, 0.173] | 0.177× [0.171, 0.179] | 0.0509× [0.0426, 0.0516] | — |
| 4 | 24 | 0.203× [0.2, 0.207] | 0.176× [0.166, 0.177] | 0.178× [0.169, 0.181] | 0.0505× [0.0433, 0.0507] | — |
| 6 | 12 | 23.3× [23.2, 23.3] | 2.06× [2.06, 2.06] | 2.07× [2.07, 2.07] | 0.0523× [0.0521, 0.0529] | — |
| 6 | 16 | 23.3× [23.2, 23.3] | 2.22× [2.21, 2.22] | 2.23× [2.22, 2.23] | 0.0593× [0.0505, 0.0599] | — |
| 6 | 24 | 22.2× [22.2, 22.3] | 2.9× [2.89, 2.91] | 2.91× [2.9, 2.92] | 0.147× [0.14, 0.148] | — |


| Dimensions | Side | Bank worst | Total ms | Encode ms | Solve ms | Decode ms | Best competitor | Its worst | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 12 | 0.11353% | 40.35 | 0.1027 | 40.09 | 0.157 | Lin2_0_64_64 | 0.71435% | 0.0512× [0.0358, 0.0518] |
| 2 | 16 | 0.088943% | 40.43 | 0.1023 | 40.18 | 0.1443 | Lin2_0_64_64 | 0.7492% | 0.044× [0.0411, 0.0514] |
| 2 | 24 | 0.11404% | 40.45 | 0.1052 | 40.2 | 0.1435 | Lin2_0_48_64 | 0.75638% | 0.0512× [0.0409, 0.0515] |
| 4 | 12 | 0.1215% | 40.45 | 0.1037 | 40.2 | 0.1484 | Lin2_0_48_64 | 0.71912% | 0.0459× [0.0366, 0.0503] |
| 4 | 16 | 0.10635% | 40.45 | 0.1019 | 40.2 | 0.1544 | Lin2_0_48_64 | 0.75237% | 0.0509× [0.0426, 0.0516] |
| 4 | 24 | 0.12259% | 40.35 | 0.09532 | 40.08 | 0.1544 | Lin2_0_48_64 | 0.75953% | 0.0505× [0.0433, 0.0507] |
| 6 | 12 | 0.13005% | 40.5 | 0.1004 | 40.17 | 0.2161 | Lin2_0_48_64 | 0.72387% | 0.0523× [0.0425, 0.0529] |
| 6 | 16 | 0.12296% | 40.9 | 0.1073 | 40.24 | 0.5429 | Lin2_0_48_64 | 0.75553% | 0.0593× [0.0505, 0.0599] |
| 6 | 24 | 0.13469% | 44.96 | 0.1013 | 40.12 | 4.738 | Lin2_0_48_64 | 0.76268% | 0.147× [0.14, 0.148] |

[All dimension configurations and sweep errors](DIMENSION-MENU.md)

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
| [obfit](runs/obfit/output/result.json) | 8491591 | NVIDIA A100-PCIE-40GB | 66 | 1d8b93d0eef8 | 2.7e-13 | 1044 | 1044 |
| [obtest](runs/obtest/output/result.json) | 8491817 | NVIDIA A100 80GB PCIe | 2820 | 7ee2934ab7b1 | 3.2e-14 | 3492 | 3492 |
| [ord](runs/ord/output/result.json) | 8490479 | NVIDIA A100-PCIE-40GB | 46 | 3d6996ad482a | 2.2e-16 | 6 | 6 |
| [rL0](runs/rL0/output/result.json) | 8491547 | NVIDIA A100 80GB PCIe | 4549 | 1361d77ca49a | 1.8e-13 | 7636 | 7636 |
| [rL1](runs/rL1/output/result.json) | 8491542 | NVIDIA H200 | 2156 | 1361d77ca49a | 2.6e-15 | 2264 | 2264 |
| [rN1](runs/rN1/output/result.json) | 8491545 | NVIDIA A100 80GB PCIe | 4669 | 1361d77ca49a | 1.2e-14 | 2392 | 2392 |
| [rN2](runs/rN2/output/result.json) | 8491543 | NVIDIA H200 | 2332 | 1361d77ca49a | 6.6e-15 | 1196 | 1196 |
| [rN3b](runs/rN3b/output/result.json) | 8491622 | NVIDIA H200 | 2504 | 1d8b93d0eef8 | 9.3e-15 | 1196 | 1196 |
| [rT0](runs/rT0/output/result.json) | 8491546 | NVIDIA A100 80GB PCIe | 5164 | 1361d77ca49a | 5.1e-13 | 7636 | 7636 |
| [rT1](runs/rT1/output/result.json) | 8491541 | NVIDIA H200 | 2610 | 1361d77ca49a | 2.3e-15 | 2264 | 2264 |
| [sym](runs/sym/output/result.json) | 8491831 | NVIDIA A100 80GB PCIe | 3630 | 7ee2934ab7b1 | 6.8e-13 | 1908 | 1908 |
| [uN3](runs/uN3/output/result.json) | 8491840 | NVIDIA H200 | 2989 | b93bb8e5c26f | 9.3e-15 | 992 | 992 |

All 37,557 swapped-case checks and 37,557 shifted-time checks rejected the corrupted data. Largest accepted scaled replay gap was 1.32e-12.

Tufts gpu partition, vlasov4d-onepct namespace. 27 jobs used 12.9794 GPU-hours. Every accepted job used double precision and highest matmul precision.

The first Landau comparator replay required exact equality of floating-point condition estimates from different allocations. Their difference was at roundoff. The verification amendment retains exact parameter and count checks and uses a numerical tolerance for the estimates.

Rejected cold-beam comparison 8490482 (1843 seconds) after GPU allocation failures. Its clocks and errors are excluded. The replacement keeps the reference on the host and adds the background during the last drift. See the memory amendment in the design.
Rejected rN3 in job 8491530 after 243 seconds. Native cold-beam storage exhausted GPU memory. No partial scores or clocks enter the search.

## Glossary

- A bank is a list of learned basis functions. Width counts the functions used. Encode projects the initial wave, solve advances its coefficients, and decode reconstructs the distribution.
- A side counts points along each position and velocity axis. Train side counts velocity samples in the training data. A rule specifies integration points per velocity axis. Tests are the smooth functions used to measure the equation residual.
- A case is an amplitude and wave number. Held-out cases were excluded from training and configuration choices. The perturbation is the departure from the equilibrium distribution $F$.
- Median is the middle case value and worst is the largest. Misses count cases above the target. Slow counts total times above three times the within-case median. A millisecond is denoted by ms.
- A job is a single GPU allocation. Commit identifies its exact code. Replay gap is the largest scaled disagreement. Swaps change case identity and shifts change output time.
- FFT is the fast Fourier transform. Delta advances only the perturbation. FD8 applies exact exponentials of an eighth-order centered stencil by FFT. Lin2 and Lin4 solve the linearized waves with different splitting orders.
- Native solves use the output grid. Coarse solves include interpolation. Transfer can also sample a finer source. The ratio divides solver time by bank time. A bootstrap interval measures how that result changes when cases are resampled.
- A marginal describes one position and velocity pair. An additive bank shares that marginal across pairs. The tensor count multiplies per-pair quadrature sizes.
- Real uses direct finite differences for advection. Marg solves one nonlinear grid and extends it across coordinate pairs. Strict requires the solver to meet the bank median and maximum. A threshold match only imposes the shared ceiling.
- Oblique waves vary along multiple coordinates at once. A phase shifts a wave. A mode is one spatial frequency. A snapshot is one field at one time. Codes are coordinates of training snapshots in a learned basis.
- A moment is an integral against a test function. A node is a numerical integration site. Development cases choose the configuration before the separate test cases are generated. A slope describes how the logarithm of time changes with the logarithm of size.
