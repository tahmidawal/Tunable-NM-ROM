# Accuracy and cost of the trained Vlasov–Poisson bank

All 108 held-out case and grid combinations passed the 1% perturbation target. The largest errors over the full ladder were 0.2755% for Landau, 0.16071% for Two-stream, 0.35212% for Cold beams.
These are final accuracy results for 4 fresh cases per family on 9 grids from 32 to 160 points per axis. The cold beams cover only a short transient in a narrow parameter range.

## What caused the meeting errors?

The 64-step march was the main source of the reported 4.8921% and 3.3278% errors. The archived scores used only the last 2 selected times on a common grid with 16 points per axis. Those points coincide with training nodes, so they hide errors between nodes. Taking 512 steps with the same width and rule removed most of the error. Interpolating the trained values additionally improved the full-grid result. The old timing comparison at different errors cannot establish a speedup at a common target.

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

## Physics checks

Rates are medians per unit simulation time. Landau uses a damped cosine. Two-stream uses a late-window exponential. Both are finite-time fits, so agreement with the nonlinear reference and agreement with the asymptotic linear dispersion root are separate tests. Cold beams use a short-window density slope and a linear initial-value prediction. There is no saturation claim.

| Family | Bank rate | Reference rate | Linear prediction | Fine gap | Time estimate |
|---|---|---|---|---|---|
| Landau | -0.151354 | -0.15132 | -0.148988 | 2.8346e-05% | 0.0028482% |
| Two-stream | 0.313648 | 0.313715 | 0.27917 | 8.0573e-07% | 0.0050081% |
| Cold beams | -0.515391 | -0.515491 | -0.515488 | 0.030878% | 0.0012846% |

Fine gap compares a finer grid against the reference interpolant. Time estimate is the step-halving difference divided by three under second-order convergence. The checks do not bound continuum error.

## Evidence and provenance

The [design](DESIGN.md) fixes the parameter boxes, training seeds, grids and timing rules. Each linked archive records the complete configuration, cases, GPU, precision, source hash, outputs and logs. Replays use independent neural evaluations, spatial projections, block sums and Fourier moments. The last columns count rejected real-data corruptions. Every attempted corruption must be detected.

| Run | Job | GPU | Seconds | Commit | Replay gap | Swaps | Shifts |
|---|---|---|---|---|---|---|---|
| [aL](runs/aL/output/result.json) | 8490452 | NVIDIA H200 | 122 | a17ca2453eaa | 3.7e-15 | 36 | 36 |
| [aN](runs/aN/output/result.json) | 8490454 | NVIDIA H200 | 181 | a17ca2453eaa | 1.6e-14 | 36 | 36 |
| [aT](runs/aT/output/result.json) | 8490453 | NVIDIA H200 | 124 | a17ca2453eaa | 4e-15 | 36 | 36 |
| [bL](runs/bL/output/result.json) | 8490480 | NVIDIA H200 | 2170 | 3d6996ad482a | 3.7e-15 | 1336 | 1336 |
| [dL](runs/dL/output/result.json) | 8490412 | NVIDIA A100 80GB PCIe | 96 | 14cc85e43169 | 1.1e-15 | 44 | 44 |
| [dT](runs/dT/output/result.json) | 8490413 | NVIDIA A100 80GB PCIe | 97 | 14cc85e43169 | 5.6e-15 | 44 | 44 |
| [ord](runs/ord/output/result.json) | 8490479 | NVIDIA A100-PCIE-40GB | 46 | 3d6996ad482a | 2.2e-16 | 6 | 6 |

Tufts gpu partition, vlasov4d-onepct namespace. 8 jobs used 1.2997 GPU-hours. Every accepted job used double precision and highest matmul precision.

Rejected cold-beam comparison 8490482 (1843 seconds) after GPU allocation failures. Its clocks and errors are excluded. The replacement keeps the reference on the host and adds the background during the last drift. See the memory amendment in the design.

## Glossary

- A bank is a list of learned basis functions. Width counts the functions used. Encode projects the initial wave, solve advances its coefficients, and decode reconstructs the distribution.
- A side counts points along each position and velocity axis. Train side counts velocity samples in the training data. A rule specifies integration points per velocity axis. Tests are the smooth functions used to measure the equation residual.
- A case is an amplitude and wave number. Held-out cases were excluded from training and configuration choices. The perturbation is the departure from the equilibrium distribution $F$.
- Median is the middle case value and worst is the largest. Misses count cases above the target. Slow counts total times above three times the within-case median. A millisecond is denoted by ms.
- A job is a single GPU allocation. Commit identifies its exact code. Replay gap is the largest scaled disagreement. Swaps change case identity and shifts change output time.
- FFT is the fast Fourier transform. Delta advances only the perturbation. FD8 uses centered finite differences. Lin2 and Lin4 solve the linearized waves with different splitting orders.
- Native solves use the output grid. Coarse solves include interpolation. Transfer can also sample a finer source. The ratio divides solver time by bank time. A bootstrap interval measures how that result changes when cases are resampled.
- A marginal describes one position and velocity pair. An additive bank shares that marginal across pairs. The tensor count multiplies per-pair quadrature sizes.
