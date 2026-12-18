# Grid cost and accuracy for 4D Vlasov–Poisson

These results are final for the registered weak Landau family and 8 held-out cases. The extra whole-grid check is labelled post-data. [Design](../DESIGN.md) · [Validation note](SETUP-FOR-HARI.md) · [Fit data](../checks/fits.json)

At $64^4$ and 32 steps, the same-grid spectral solve took **305 ms** and the complete model took **9.84 ms**. The ratio of median times was 31.0×. The spectral solve was more accurate on the common lattice. Across the tested grids the cost exponents were 0.7358 for the spectral solver, -0.0097 for model evolution, 0.0694 for decoding and -0.0017 for the complete model.

In a separate **post-data** comparison on every $64^4$ node, the $16^4$ spectral solver with interpolation took 5.3 ms with 0.30624% median error. The model took 8.14 ms with 0.067118% median error. Interpolation was faster in 8 of 8 cases and more accurate in 0. Both met the 1% target in every case.

At $R'=16$ and 512 steps, the median maximum error on the common lattice was 0.060546% of the initial distribution norm, or 1.4222% of the initial wave norm. The lowest median was 0.059144% at $R'=12$.

![Warm query time versus grid size and model error versus quadrature size](scaling.svg)

Both axes are logarithmic. The right panel separates agreement with the finest quadrature rule from agreement with the full solver.

## What was measured

For electrons in a fixed uniform ion background we solve

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
-\Delta_x\phi=1-\int f\,dv,\qquad E=-\nabla_x\phi .
$$

Set $z=kx$ and give each periodic spatial direction length $2\pi/k$. Truncate each velocity to $[-6,6)$. The initial distribution is

$$
f_0=(1+a\cos z_1+a\cos z_2)\exp(-|v|^2/2)/(2\pi).
$$

Amplitude and wave number are independent uniforms on $[0.025,0.075)$ and $[0.45,0.55)$. PCG64 seeds 2026121701 and 2026121702 generated 8 training and 8 disjoint test cases. Each training trajectory provided 17 spectral snapshots on $32^4$ with 128 steps. At $T=3.2$ the largest primary phase increment on the coarsest velocity grid is 1.32 radians, below $\pi/2$.

The coordinate network combines 13 fixed spatial Fourier features with 78 Gaussian–Hermite velocity products. Only the linear output weights are learned, by a singular value decomposition of projected snapshots. This gives an ordered continuous basis with a strong prior for a Maxwellian. The results test that particular architecture and a short, symmetric wave family.

At each prefix, pivoted QR and row energy select $M=4R'$ smooth tests. We integrate transport by parts, neglect the velocity boundary flux for the decaying basis, form the field from the velocity integral, and project the tested equations by thin QR. The same tensor rule projects the initial field and assembles the linear and quadratic operators offline. A fixed-point solve advances Crank–Nicolson to relative residuals 1e-10, 1e-13 (main and tight). No output-grid array is used to advance the coefficients.

```mermaid
flowchart LR
  S["Training snapshots"] --> B["Ordered coordinate bank"]
  B --> O["Weak operators and input map"]
  Q["Off-mesh rule"] --> O
  O --> C["Solve for coefficients"]
  P["Amplitude and wave number"] --> C
  C --> D["Decode final field"]
  N["Requested grid"] --> D
  classDef fit fill:#ffedd5,stroke:#92400e
  classDef frozen fill:#e0f2fe,stroke:#075985
  classDef online fill:#dcfce7,stroke:#166534
  class S,B fit
  class Q,O frozen
  class C,D online
```

Unless specified otherwise, each case contributes the maximum over 4 equally spaced evolved times of $\|f-f_{\rm ref}\|_2/\|f_0\|_2$ on an $8\times8\times16\times16$ lattice. The reference is the $64^4$ spectral trajectory at 256 steps. The wave denominator instead subtracts the unperturbed Maxwellian from $f_0$. Timed queries use final-time error alone.

Slopes fit log case medians against log resolution or cost variable. Brackets are 95% percentile intervals from 2000 paired case resamples with seed 20261211. Timing intervals capture variation across these cases on one GPU. They exclude hardware and training uncertainty. Adjacent slopes follow the displayed point order. All registered fits use all eligible points. No trajectory was excluded.

## Q1. Spatial and temporal convergence

The spectral Strang solver uses exact Fourier shifts of the represented modes, with zero Nyquist derivative. The centred solver exponentiates the second-order difference symbol in each transport flow. Both invert Poisson spectrally. Neither needs an iterative full-grid solve.

For $a=0.0001, k=0.5$, damping was -0.1535640 and angular frequency 1.4153872, against -0.1533, 1.4156. Peak relative mass, energy and norm drifts were 8.26e-14, 3.31e-12, 1.67e-13. Halving gave orders 2.0130, 2.0032. [Signed trace and grid checks](SETUP-FOR-HARI.md).

Space varies $N$ through 16, 32, 48 at 128 steps against $N=64$ at the same step. Time varies step count through 16, 32, 64, 128 at $N=32$ against each solver's own 256-step trajectory. The halving rows show distances to the next finer step and descriptive slopes. Power fits use $1/N$ or $\Delta t$.

| Solver | Variable | Median | Worst | Cases above 1% | Slope [CI] | Adjacent |
|---|---|---|---|---|---|---|
| Spectral | Space | 2.39e-04, 1.66e-08, 1.16e-09 | 8.02e-04, 1.95e-07, 1.90e-09 | 0, 0, 0 | 11.42551 [11.25889, 11.70841] | 13.81, 6.57 |
| Spectral | Time | 2.76e-04, 6.78e-05, 1.61e-05, 3.22e-06 | 4.61e-04, 1.13e-04, 2.69e-05, 5.37e-06 | 0, 0, 0, 0 | 2.13422 [2.13420, 2.13424] | 2.03, 2.07, 2.32 |
| Spectral | Halving | 2.09e-04, 5.17e-05, 1.29e-05, 3.22e-06 | 3.48e-04, 8.61e-05, 2.15e-05, 5.37e-06 | 0, 0, 0, 0 | 2.00546 [2.00542, 2.00547] | 2.01, 2.00, 2.00 |
| Centred | Space | 9.93e-03, 2.69e-03, 1.22e-03 | 1.76e-02, 4.84e-03, 2.20e-03 | 4, 0, 0 | 1.90807 [1.89710, 1.90945] | 1.88, 1.96 |
| Centred | Time | 2.64e-04, 6.48e-05, 1.54e-05, 3.08e-06 | 4.40e-04, 1.08e-04, 2.57e-05, 5.13e-06 | 0, 0, 0, 0 | 2.13421 [2.13419, 2.13422] | 2.03, 2.07, 2.32 |
| Centred | Halving | 1.99e-04, 4.94e-05, 1.23e-05, 3.08e-06 | 3.32e-04, 8.24e-05, 2.05e-05, 5.13e-06 | 0, 0, 0, 0 | 2.00544 [2.00541, 2.00546] | 2.01, 2.00, 2.00 |

The spectral space slope describes rapid decay over this range. The last spatial difference (1.16e-09) is comparable to the reference tail. Peak relative Fourier norms in the upper quarter of frequencies along $x,y,v_x,v_y$ were 3.29e-15, 3.90e-15, 2.14e-09, 2.14e-09. The median 128–256 step gap on $64^4$ was 3.22e-06. Assuming second order, one third of this gap estimates the fine time error at 1.07e-06. The finite time reference affects the finest direct comparisons, where the difference to the next step equals the difference to the reference. Successive halving gives the clearer order check.

## Q2. Output resolution

Use $R'=16$ and 512 tight steps. Evaluate the same coefficients on every node of each output grid against the restricted reference. The slope in $1/N$ was **-0.06013 [-0.06607, -0.05813]**. It passes the registered flatness test requiring the entire interval within $\pm 0.1$. Adjacent slopes were -0.120244, -0.000007. The largest change occurs on leaving the coarsest grid.

| $N$ | Median | Worst | Cases above 1% |
|---|---|---|---|
| 16 | 0.060547% | 0.18035% | 0 |
| 32 | 0.065809% | 0.19621% | 0 |
| 64 | 0.06581% | 0.19621% | 0 |

## Q3. Model time order

For step counts 16, 32, 64, 128, 256, 512, $d$ compares consecutive rollouts at the main tolerance. At each end, $s$ compares the main and tight solves. Eligibility requires median $d$ at least 10 times the larger endpoint median $s$. Every resample repeats this decision. The fit needs at least two eligible pairs. Adjacent orders here are medians of individual case orders.

| $R'$ | Median $d$ | Endpoint medians $s$ | Eligible / total | Adjacent orders | Order [CI] | Insufficient draws |
|---|---|---|---|---|---|---|
| 4 | 4.1e-04, 1.0e-04, 2.6e-05, 6.5e-06, 1.6e-06 | 4.6e-10, 4.1e-10, 2.6e-09, 5.1e-09, 3.9e-10, 5.8e-09 | 5/5 | 1.998, 2.000, 1.999, 2.003 | 1.99996 [1.99972, 1.99997] | 0% |
| 8 | 5.2e-04, 1.3e-04, 3.3e-05, 8.3e-06, 2.1e-06 | 3.5e-10, 1.2e-09, 2.8e-09, 5.7e-09, 6.1e-10, 1.1e-08 | 5/5 | 1.988, 1.997, 1.998, 2.001 | 1.99637 [1.99610, 1.99640] | 0% |
| 12 | 5.3e-04, 1.3e-04, 3.3e-05, 8.3e-06, 2.1e-06 | 6.5e-10, 1.1e-09, 8.2e-10, 4.6e-09, 6.5e-10, 1.1e-08 | 5/5 | 1.987, 1.997, 1.998, 2.001 | 1.99633 [1.99597, 1.99634] | 0% |
| 16 | 5.2e-04, 1.3e-04, 3.3e-05, 8.3e-06, 2.1e-06 | 6.3e-10, 1.3e-09, 9.7e-10, 4.1e-09, 6.6e-10, 1.1e-08 | 5/5 | 1.988, 1.997, 1.998, 2.001 | 1.99642 [1.99605, 1.99643] | 0% |

## Q4. Width floor

Tight steps increase from 256 to 512. To qualify, both the absolute change in medians and the main-to-tight distance must be below 1% of the finer median. The last column estimates the remaining time contribution as one third of the median anchor distance divided by the floor, conditional on second order.

| $R'$ | $M$ | Median floor | Worst | Cases above 1% | Change / floor | Tolerance gap / floor | Qualified | Estimated time / floor |
|---|---|---|---|---|---|---|---|---|
| 4 | 16 | 1.0867% | 1.732% | 5 | 0.000242% | 5.34e-05% | yes | 0.00496% |
| 8 | 32 | 0.10506% | 0.17416% | 0 | 0.00179% | 0.00105% | yes | 0.0656% |
| 12 | 48 | 0.059144% | 0.16768% | 0 | 0.0021% | 0.00188% | yes | 0.117% |
| 16 | 64 | 0.060546% | 0.18033% | 0 | 0.0101% | 0.00186% | yes | 0.114% |

The all-width slope was **-2.1741 [-2.6062, -1.7591]**, with adjacent rates -3.371, -1.417, 0.081. All widths qualified. This rate includes the changing test counts. The slight increase at the widest prefix rules out monotone improvement here. With the wave denominator, 7 of 8 cases exceed 1%.

## Q5. Warm query cost

Job 8408777 on NVIDIA A100-PCIE-40GB measured all registered comparisons. We warmed each compiled path, ran a GPU burn-in before each block and retained 3 synchronized repetitions per case. The tables use medians over repetitions, then over cases. Each error comes from the timed output. The inputs and output stay on the GPU. Compilation, training, quadrature assembly, mesh-specific feature tables and transfers are outside the timer. The solver constructs the initial distribution. Model evolution includes its initial projection. The complete model timer spans evolution, synchronization and dense final decode. Stage medians need not add to the complete median.

### Varying grid size

At 32 steps, fit time against $n=N^4$, with $N$ increasing through 16, 32, 48, 64.

| Path | Median ms | Slowest case ms | Exponent [CI] | Adjacent |
|---|---|---|---|---|
| Spectral | 5.25, 16.5, 102, 305 | 5.3, 16.5, 103, 307 | 0.7358 [0.7351, 0.7372] | 0.412, 1.127, 0.948 |
| Centred | 5.28, 16.4, 103, 305 | 5.45, 16.7, 103, 305 | 0.7351 [0.7308, 0.7367] | 0.410, 1.128, 0.948 |
| Complete model | 9.83, 9.69, 9.52, 9.84 | 10.1, 10.2, 10.2, 10.6 | -0.0017 [-0.0054, 0.0061] | -0.005, -0.011, 0.028 |
| Evolution | 9.25, 8.85, 8.68, 8.84 | 9.43, 9.43, 9.37, 9.53 | -0.0097 [-0.0140, 0.0002] | -0.016, -0.012, 0.016 |
| Decode | 0.639, 0.727, 0.748, 1 | 0.675, 0.819, 0.997, 1.09 | 0.0694 [0.0532, 0.0974] | 0.047, 0.017, 0.255 |

Evolution uses the same coefficient system across grids. Decode rose from 0.639 to 1 ms. Writing a dense field requires work proportional to its size even when fixed costs mask that growth. The spectral solver wins at $N=16$ and the complete model is faster at the other measured sizes. This comparison fixes the step count. It gives no equal-error speedup guarantee.

### Varying step count

On $32^4$, steps increase through 16, 32, 64, 128. The final decode has fixed shape, so any trend in its latency should be treated cautiously.

| Path | Median ms | Slowest case ms | Exponent [CI] | Adjacent |
|---|---|---|---|---|
| Spectral | 8.44, 16.5, 32.4, 64.2 | 8.52, 16.5, 32.8, 64.7 | 0.9757 [0.9739, 0.9786] | 0.965, 0.975, 0.987 |
| Centred | 8.51, 16.4, 32.2, 64 | 8.68, 16.7, 32.5, 64.6 | 0.9709 [0.9683, 0.9750] | 0.951, 0.972, 0.990 |
| Complete model | 7.2, 9.69, 15.2, 24.4 | 7.69, 10.2, 15.5, 26 | 0.5933 [0.5673, 0.6218] | 0.429, 0.649, 0.682 |
| Evolution | 6.58, 8.85, 14.4, 23.6 | 7.19, 9.43, 14.7, 25.2 | 0.6235 [0.5908, 0.6518] | 0.429, 0.702, 0.713 |
| Decode | 0.632, 0.727, 0.782, 0.775 | 0.752, 0.819, 0.917, 0.851 | 0.0990 [0.0287, 0.1759] | 0.202, 0.106, -0.013 |

### Errors from timed queries

| Sweep | Path | Final median | Worst | Cases above 1% |
|---|---|---|---|---|
| Grid | Spectral | 0.024694%, 0.006774%, 0.006774%, 0.0067739% | 0.080883%, 0.011299%, 0.011299%, 0.011299% | 0, 0, 0, 0 |
| Grid | Centred | 0.98977%, 0.26495%, 0.11717%, 0.064334% | 1.7525%, 0.47686%, 0.21199%, 0.11678% | 4, 0, 0, 0 |
| Grid | Complete model | 0.062013%, 0.062013%, 0.062013%, 0.062013% | 0.18087%, 0.18087%, 0.18087%, 0.18087% | 0, 0, 0, 0 |
| Steps | Spectral | 0.027617%, 0.006774%, 0.00161%, 0.00032187% | 0.046065%, 0.011299%, 0.0026858%, 0.00053741% | 0, 0, 0, 0 |
| Steps | Centred | 0.25199%, 0.26495%, 0.26828%, 0.26911% | 0.45475%, 0.47686%, 0.48252%, 0.48395% | 0, 0, 0, 0 |
| Steps | Complete model | 0.08547%, 0.062013%, 0.060536%, 0.060521% | 0.20684%, 0.18087%, 0.18005%, 0.18024% | 0, 0, 0, 0 |

In the registered job the $16^4$ spectral solver plus Fourier interpolation to $64^4$ took 5.59 ms. Its final median error was 0.024694% on the common lattice. All those points coincide with coarse nodes. That score misses errors between nodes.

### Whole-grid sensitivity after seeing the data

Amendment A1 used job 8408854 on NVIDIA A100 80GB PCIe with the same 32 steps. Both queries in this table produce and score all 16,777,216 nodes. Compare the times only within this table.

| Method | Median ms | Final median | Worst | Cases above 1% |
|---|---|---|---|---|
| Coarse + interpolation | 5.3 | 0.30624% | 0.60637% | 0 |
| Complete model | 8.14 | 0.067118% | 0.19669% | 0 |

The coarse route was faster in 8 cases and won on both error and time in 0. The model had the lower error throughout. For a 1% tolerance the coarse route remains the stronger measured alternative. A specialised low-rank tensor solver could provide a more demanding comparison. [Einkemmer and Lubich](https://arxiv.org/abs/1801.01103) evolve low-rank factors through lower-dimensional advection problems. We did not benchmark that method.

## Q6. Off-mesh quadrature

At $R'=16$ and 128 tight steps, hold a shifted $7\times7$ spatial lattice fixed. Vary the Gauss–Legendre order $b$ per velocity axis so $m=7^2 b^2$. Each rule changes both the initial projection and the evolution operators. Point count is an offline assembly cost here. The solve uses precomputed tensors.

| $b$ | $m$ | Median error | Worst error | Cases above 1% | Median to next | Median to finest | Worst to finest |
|---|---|---|---|---|---|---|---|
| 14 | 9604 | 13.159% | 27.24% | 8 | 1.39e-01 | 1.32e-01 | 2.72e-01 |
| 18 | 15876 | 2.8411% | 4.7725% | 8 | 2.65e-02 | 2.84e-02 | 4.78e-02 |
| 22 | 23716 | 0.26355% | 0.59582% | 0 | 2.40e-03 | 2.57e-03 | 5.73e-03 |
| 26 | 33124 | 0.090608% | 0.2678% | 0 | 4.77e-04 | 5.11e-04 | 1.50e-03 |
| 30 | 44100 | 0.062295% | 0.1855% | 0 | 3.92e-05 | 3.92e-05 | 1.19e-04 |
| 36 | 63504 | 0.060521% | 0.18024% | 0 | — | — | — |

The registered descriptive slope of distance to the finest rule against $m$ was **-5.2548 [-5.6734, -5.1371]**. Adjacent slopes were -3.05, -5.99, -4.84, -8.97. At 9,604 and 15,876 points every case failed the 1% accuracy target. At 23,716 points every case passed. The wide spread of local slopes and the finite finest rule limit extrapolation. The finest rule itself has no finer quadrature check.

## Verification and limitations

Independent NumPy and SciPy checks used Hermite polynomials to rebuild the decoder from the archived weights. They re-scored solver samples, projected reference data including unresolved energy, and timed outputs. The coarse native check used an independently built interpolation matrix and its adjoint. The validation check also fitted the oscillation in amplitude and phase form. The worst score or statistic disagreement across 6,216 comparisons was 6.24e-13 against a 1e-10 limit. Deliberately corrupting case or time alignment broke agreement in 6,969 of 6,969 comparisons.

The maximum absolute difference between common reference samples regenerated across jobs was 0.00e+00. The largest absolute bank weight difference was 2.50e-13. Every log confirmed GPU execution with double precision and highest matmul precision. The validation log recorded a CPU affinity warning. Its GPU preflight and numerical checks passed. No timing conclusion uses that job.

| Panel | Attempt | Job | GPU | Commit | GPU seconds | Checked | Max difference | Control mismatches / total |
|---|---|---|---|---|---|---|---|---|
| validate | [val01](../runs/val01/output/result.json) | 8408646 | NVIDIA A100-PCIE-40GB | 20c54207a2 | 27 | 2984 | 1.42e-15 | shift 641/641 |
| ladder | [lad01](../runs/lad01/output/result.json) | 8408774 | NVIDIA A100 80GB PCIe | 7acce0fa00 | 50 | 864 | 2.08e-17 | swap 736/736, shift 736/736 |
| model | [mod01](../runs/mod01/output/result.json) | 8408775 | NVIDIA A100-PCIE-40GB | 7acce0fa00 | 72 | 1792 | 2.50e-16 | swap 1696/1696, shift 1696/1696 |
| cost | [cost01](../runs/cost01/output/result.json) | 8408777 | NVIDIA A100-PCIE-40GB | 7acce0fa00 | 125 | 528 | 2.67e-17 | coefficient_swap 168/168, coefficient_shift 168/168, swap 528/528, shift 528/528 |
| native | [nat01](../runs/nat01/output/result.json) | 8408854 | NVIDIA A100 80GB PCIe | b0041b5f7f | 48 | 48 | 6.24e-13 | coarse_swap 24/24, model_swap 24/24, model_shift 24/24 |

5 completed jobs used 322 allocated GPU-seconds (0.089444 GPU-hours of 40). All job directories were removed after checksum verification. No measurement was retracted. The coarse-lattice score is retained only for its sampled points. The study leaves longer horizons, other wave families, offline amortisation and specialised low-rank comparisons open.

## Glossary

- **Case, held-out, median and worst** refer to one parameter draw, a draw excluded from training, the central value and the largest value over cases. Counts above 1% use the full initial norm unless explicitly marked.
- **Distribution and wave** mean the particle density over position and velocity, and its change from the unperturbed Gaussian. Landau damping is decay of the collective electric oscillation.
- **$N$, $n$, $T$, $\Delta t$** denote nodes per axis, total grid points, end time and time per step. A native score uses every requested point. A common score uses coincident samples.
- **Spectral, centred and Strang** refer to Fourier differentiation, centred finite differences, and the symmetric drift–kick–drift sequence. The Nyquist frequency is the highest frequency of an even grid. The tail measures energy near that limit as a relative norm.
- **Bank, prefix and width $R'$** mean ordered learned basis functions, the first functions in that order, and their count. Singular value decomposition orders directions by captured training energy. Hermite polynomials times a Gaussian describe velocity dependence.
- **Tests $M$ and QR** refer to the smooth functions used to average the equation and the orthogonal factorization used to combine those averages. Weak projection solves for coefficients using those averages. Crank–Nicolson averages the dynamics at both ends of each step.
- **$m$, $b$, quadrature** mean total integration nodes, nodes per velocity direction, and weighted sampling to approximate integrals. Off-mesh nodes are independent of the requested output. To next and to finest compare solutions from different rules. A dash means no comparison applies.
- **$d$, $s$, eligible, insufficient** describe the distance after halving the step, the change after tightening the solve, whether a distance clears the contamination threshold, and the fraction of bootstrap draws with too few eligible distances.
- **Floor, change, tolerance gap and estimated time** describe remaining error, change between fine-step medians, sensitivity to solver tolerance and the estimated error from finite time steps. Anchors are the finest two step sizes.
- **Slope, adjacent, CI** mean the fitted power exponent, the exponent between neighbouring settings and the case-bootstrap confidence interval formed by resampling complete cases. Registered choices preceded production. Post-data checks followed observation. Descriptive slopes summarize this range only.
- **Warm query, evolution and decode** mean a request after compilation, advancing the reduced coefficients including initialization, and evaluating the final distribution. The slowest case is the largest case median in milliseconds. GPU-seconds count allocated device time.
- **Panel, attempt, job and commit** identify the question, archived run directory, scheduler allocation and source revision. Checked counts comparisons. Max difference is the largest absolute disagreement. Control mismatches count errors caught by swapping cases or shifting times, including coefficient changes.
- **Adjoint** means the transpose of the linear interpolation map. A low-rank method stores separate factors in place of a dense field. PCG64 is the pseudorandom generator for the parameter draws.
