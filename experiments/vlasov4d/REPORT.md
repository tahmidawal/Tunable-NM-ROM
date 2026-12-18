# 4D Vlasov–Poisson with a trained coordinate bank

These results are final for the [v2 design](DESIGN-v2.md) with 6 held-out cases per family. The extended step, quadrature and solver comparisons are post-data checks.

At $T=16$, the width-40 trained bank at 2048 steps with the tight solver tolerance met the 1% perturbation target. Median peak error was **0.23546%** on Landau and **0.14878%** on two-stream. The worst cases were 0.23599% and 0.15553%, respectively.

**No accuracy-matched speedup survived the expanded solver comparison.** Landau showed no speedup in either menu. The registered two-stream menu gave wins at widths 16, 24, 32, 40. Adding smaller spatial grids and intermediate step counts in the post-data challenge removed those wins. A win requires the entire interval for classical time divided by model time to exceed unity.

| Family | Menu | Median wins | Worst wins | Joint wins |
|---|---|---|---|---|
| Landau | Registered | none | none | none |
| Landau | A3 | none | none | none |
| Two-stream | Registered | 16, 24, 32, 40 | 16, 24, 32, 40 | 16, 24, 32, 40 |
| Two-stream | A3 | none | none | none |

For two-stream at $R'=16$ and 256 steps, the registered joint ratio was **1.583× [1.528, 1.614]**. In the post-data comparison it was **1.049× [0.987, 1.064]**. In that check the model took 29.9 ms with 0.096813% median and 0.11086% worst error. The cheapest joint match (fft 6×40 / 240) took 31.3 ms with 0.094523% median and 0.098354% worst error. That median error difference is smaller than the 0.0054023% maximum estimated reference time error. Close matches depend on the chosen reference. On Landau at this width, the post-data joint match took 9.22 ms versus 26.3 ms for the model, a ratio of 0.351× [0.330, 0.370].

![Matched final field speed ratios by width and solver menu](matched-v2.svg)

Points compare median query times at matched median **and** worst-case final error. Width labels count bank functions. Bars give 95% case-bootstrap intervals. The table lists winning widths for each criterion.

From $32^4$ to $128^4$, model evolution went from 7.94 to 7.92 ms, and decoding from 0.526 to 4.3 ms. On the throughput plateaus, exponents against total points were 0.9840 for spectral, 0.9843 for centred and 0.8686 for decoding. The complete model had no qualifying plateau.

The [v1 pilot](pilot/REPORT.md) used fixed Fourier–Hermite features at $T=3.2$. Its 31.0× same-grid ratio compared unequal accuracies. The interpolated coarse solver took 5.3 ms versus 8.14 ms for the model, with distribution errors 0.30624% and 0.067118%. That ratio provides no evidence of an accuracy-matched speedup. The pilot data remain available.

[Setup for Hari](SETUP-FOR-HARI.md) · [Fitted data](checks/fits-v2.json) · [Lab entry](LAB-LOG-ENTRY.md)

## Problem and measurement

We evolve electrons against a fixed neutralising background,

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
E=-\nabla_x\phi,\qquad -\Delta_x\phi=1-\int f\,dv.
$$

Both spatial periods are $2\pi/k$. Both velocity intervals are $[-6,6)$. Set
$$
F=H(v_1)H(v_2),\qquad f_0=F(1+a\cos(kx_1)+a\cos(kx_2)).
$$

With $G_\sigma$ a centred Gaussian density of standard deviation $\sigma$, Landau uses $H=G_1$. Two-stream uses $H(v)=[G_{0.65}(v-1.9)+G_{0.65}(v+1.9)]/2$. The product gives counterpropagating beams in each direction. This tests the growing stage of the instability. We make no claim of nonlinear saturation.

Draw $a$ and $k$ independently and uniformly by PCG64, 10 training cases and 6 disjoint held-out cases per family.

| Family | $a$ | $k$ | Train seed | Test seed |
|---|---|---|---|---|
| Landau | $[0.0008,0.0012)$ | $[0.48,0.52)$ | 2026121801 | 2026121802 |
| Two-stream | $[0.0003,0.0006)$ | $[0.3,0.33)$ | 2026121811 | 2026121812 |

The horizon $T=16$ spans 3.60 periods at the pilot's measured frequency for $k=0.5$. The primary wave satisfies $kT\Delta v\le 1.56<\pi/2$ radians between adjacent velocities on the reference grid. Coarse controls can violate this filamentation criterion. We check higher harmonics and velocity refinement separately.

Use uniform left endpoints, periodic Fourier translations and a symmetric Strang step. The split flows are explicit, so there is no iterative full-order solve. Drift in space for half a step, solve Poisson with the mean charge removed, accelerate at fixed position for a full step, then drift another half step. The derivative symbol vanishes at the unpaired Nyquist mode. The centred alternative uses the second-order centred symbol in both transport substeps and retains the Fourier Poisson solve.

For accuracy panels use the maximum over $t\in\{4, 8, 12, 16\}$ of
$$
e(t)=\frac{\|\widehat f(t)-f_{\rm ref}(t)\|_2}{\|f_{\rm ref}(t)-F\|_2} .
$$
The secondary distribution score replaces the denominator with $\|f_{\rm ref}(t)\|_2$. Distances between rollouts use the same time-dependent wave denominator. The timed request returns a final dense field and is judged only at $T$. Counts above target use 1%. Medians and maxima are over complete held-out cases.

Fit log–log least squares to case medians. Brackets are 95% percentile intervals from 2,000 paired case resamples with seed 20261211. These intervals condition on the trained weights and the measured timing repetitions. They measure uncertainty across this small cohort, with no adjustment for multiple comparisons. The worst case is the observed maximum. No claim extends to the entire parameter box.

### Learned coordinate bank

Each family has one shared velocity network trained with seed 20261218. Each trajectory contributes 33 snapshots on $16^2\times64^2$ at 512 steps. Each of the two hidden layers has 128 SiLU units. Their inputs are 14 pairs of periodic sine and cosine features. The same learned map $z_\theta$ is evaluated on both velocity coordinates. With 13 spatial Fourier features $X_h$ of total degree at most 2, the bank has the form

$$
B_j(x,v)=\sum_h X_h(kx)\, z_\theta(v_1)^{\mathsf T} C_{jh}z_\theta(v_2),
\qquad \widehat f=F+\sum_{j\le R'} c_j B_j .
$$

This separable architecture keeps the spatial harmonics fixed. Adam trains the hidden weights for 8000 steps against leading velocity directions of normalized snapshot unfoldings. Then 512 steps minimize the projected joint reconstruction loss with the snapshot codes fixed. QR and singular value decomposition refit and order the dense output weights by relative training energy. The two loss scales differ. Each pair below gives the initial and last recorded objective in its own stage.

| Family | Velocity start | Velocity end | Joint start | Joint end |
|---|---|---|---|---|
| Landau | 1.52e+00 | 1.10e-06 | 8.66e-07 | 4.21e-09 |
| Two-stream | 1.45e+00 | 1.08e-06 | 5.33e-07 | 1.70e-10 |

```mermaid
flowchart LR
  S["Solver snapshots"] --> H["Train shared coordinate layers"]
  H --> B["Fit and order joint output weights"]
  B --> P["Select tests by prefix energy"]
  Q["Shifted quadrature"] --> W["Assemble weak operators"]
  P --> W
  W --> C["Project initial state and solve for coefficients"]
  C --> D["Decode dense field"]
  B --> D
  classDef train fill:#daebff,stroke:#225e9a,color:#123553
  classDef frozen fill:#f4efde,stroke:#97642b,color:#513c20
  classDef solve fill:#dff3ed,stroke:#147069,color:#174538
  class H,B train
  class P,Q,W frozen
  class C,D solve
```

For each prefix, rank Fourier test rows by summed energy and take the smallest multiple of four with $M\ge 4R'$ that captures 98% of every column on the training mesh. Integrate transport by parts and use thin QR on the tested bank for the span solve. With $g=f-F$, the field accelerates both $g$ and $F$. In coefficient form,

$$
\dot c=kLc+k^{-1}(Jc+H(c,c)),
$$

where $L$ represents drift, $J$ the forcing from the equilibrium gradient and $H$ quadratic field coupling. A shifted $7\times7\times b\times b$ lattice supplies the initial projection and these tensors offline. Use Crank–Nicolson with a fixed-point solve at relative residual tolerances 1e-10, 1e-13 (main, tight). Unless varied, $b=96$.

### Fixed-feature pilot arm on the long horizon

Refit the pilot's Fourier and Gaussian–Hermite output weights on the same training trajectories for the full distribution at $R'=16$ with order-36 Gauss velocity quadrature. This comparison changes the equilibrium treatment and features together. The small perturbations magnify errors in the equilibrium, especially for separated beams. This arm misses the wave target on every case at the finest tight setting.

| Family | Median peak | Worst peak | Above target | Distribution median |
|---|---|---|---|---|
| Landau | 154.09% | 155.92% | 6 | 0.19507% |
| Two-stream | 1.5671e+05% | 1.7758e+05% | 6 | 212.24% |

## Q1 · Full-order convergence

The spectral reference uses $64^4$ and 1024 steps. The velocity check compares every common node with $32^2\times128^2$ at the same step. This changes spatial resolution too. The spatial tail measures the relative perturbation norm in modes with index magnitude at least 16 along either axis, taking the larger of the two checks. The conditional remaining time error is one third of the gap to 512 steps, assuming second order.

All cases passed. Refinement gaps and estimated time errors are below 0.2%, and spatial tails are below 0.1%. These diagnostics cover the sampled horizon. They do not bound velocity truncation or establish exact continuum error. The first four diagnostic columns below are maxima across held-out cases and output times. Final ratios divide by each case's initial value and then take the case median.

| Family | Velocity gap | Time estimate | Spatial tail | Mass drift | Final wave ratio | Final field energy ratio | Energy ratio min, max |
|---|---|---|---|---|---|---|---|
| Landau | 9.4225e-05% | 0.0027668% | 7.33e-12 | 2.22e-16 | 1.2891 | 0.0044072 | 0.001836, 0.006016 |
| Two-stream | 1.1463e-06% | 0.0054023% | 4.97e-12 | 3.33e-16 | 55.934 | 79.645 | 72.851, 87.81 |

The perturbation $g=f-F$ can retain fine velocity structure even as the electric field damps. The reference records the following median histories of $\|g(t)\|_2/\|g(0)\|_2$ and $\langle |E(t)|^2\rangle/\langle |E(0)|^2\rangle$.

| Time | Landau wave | Landau field energy | Two-stream wave | Two-stream field energy |
|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 1 |
| 4 | 1.3604 | 0.025412 | 2.2243 | 0.66895 |
| 8 | 1.3179 | 0.0029402 | 5.0495 | 1.6263 |
| 12 | 1.2928 | 0.0088675 | 17.761 | 9.1198 |
| 16 | 1.2891 | 0.0044072 | 55.934 | 79.645 |

At 512 steps, space varies $N$ over 16, 32, 48 against the spectral solution at 64 on coincident $16^4$ samples. Time varies steps over 32, 64, 128, 256, 512 on $32^4$ against 1024 steps of the same operator on the same sample lattice. Half compares each step count to twice that count. Fit space against $1/N$ and time and half against $\Delta t$.

| Family | Solver | Axis | Median errors or distances | Slope [CI] | Adjacent slopes |
|---|---|---|---|---|---|
| Landau | fft | space | 132%, 0.0716%, 0.000317% | 11.6806 [11.3827, 11.8332] | 10.852, 13.368 |
| Landau | fft | time | 2.69%, 0.648%, 0.159%, 0.0377%, 0.00753% | 2.1067 [2.1053, 2.1076] | 2.056, 2.030, 2.074, 2.323 |
| Landau | fft | half | 2.05%, 0.489%, 0.121%, 0.0302%, 0.00753% | 2.0190 [2.0172, 2.0201] | 2.064, 2.016, 2.004, 2.001 |
| Landau | fd | space | 95.4%, 9.59%, 4.3% | 2.8745 [2.8112, 2.9259] | 3.314, 1.979 |
| Landau | fd | time | 2.46%, 0.592%, 0.145%, 0.0344%, 0.00688% | 2.1063 [2.1048, 2.1072] | 2.054, 2.030, 2.073, 2.323 |
| Landau | fd | half | 1.87%, 0.447%, 0.111%, 0.0276%, 0.00688% | 2.0184 [2.0167, 2.0196] | 2.062, 2.016, 2.004, 2.001 |
| Two-stream | fft | space | 5.93%, 0.0608%, 6.57e-05% | 9.9796 [9.5623, 10.2560] | 6.609, 16.844 |
| Two-stream | fft | time | 5.34%, 1.3%, 0.318%, 0.0757%, 0.0151% | 2.1025 [2.1019, 2.1036] | 2.042, 2.026, 2.073, 2.323 |
| Two-stream | fft | half | 4.04%, 0.978%, 0.243%, 0.0605%, 0.0151% | 2.0138 [2.0130, 2.0151] | 2.047, 2.012, 2.003, 2.001 |
| Two-stream | fd | space | 67.4%, 24.5%, 11.7% | 1.5774 [1.5713, 1.5810] | 1.462, 1.813 |
| Two-stream | fd | time | 5.2%, 1.26%, 0.31%, 0.0737%, 0.0147% | 2.1023 [2.1017, 2.1034] | 2.041, 2.026, 2.073, 2.322 |
| Two-stream | fd | half | 3.94%, 0.953%, 0.236%, 0.059%, 0.0147% | 2.0136 [2.0127, 2.0149] | 2.046, 2.011, 2.003, 2.001 |

Successive step differences support second order. The finite-reference time slopes are steeper because the last comparison is close to its reference. Coarse velocity aliasing affects both space ladders. The spectral slope describes only the measured range. The centred fits vary substantially by family.

## Q2 · Does the output grid affect accuracy?

Hold $R'=40$ and 2048 tight steps fixed. Decode at $N=16, 32, 64$, restricting the reference to every coincident node. The interval for the slope against $1/N$ must lie inside $[-0.1,0.1]$. Landau fails this flatness check. Its error grows as more velocity structure becomes visible. The two-stream interval passes.

| Family | Median peaks | Worst peaks | Above target | Slope [CI] | Flat |
|---|---|---|---|---|---|
| Landau | 0.19483%, 0.23494%, 0.23546% | 0.19695%, 0.23659%, 0.23599% | 0, 0, 0 | -0.1366 [-0.1454, -0.1296] | no |
| Two-stream | 0.14713%, 0.14874%, 0.14878% | 0.15463%, 0.15549%, 0.15553% | 0, 0, 0 | -0.0080 [-0.0085, -0.0051] | yes |

## Q3 · Time order of the learned span solve

Use 64, 128, 256, 512, 1024, 2048 steps. For each halving, $d$ is the peak distance between main solves and $s$ the peak change on tightening the tolerance. A pair is eligible when median $d$ reaches 10 times the larger endpoint median $s$. Repeat eligibility on each draw. Adjacent orders are medians of per-case $\log_2(d_i/d_{i+1})$.

| Family | $R'$ | Time order [CI] | Eligible | Insufficient | Adjacent case orders |
|---|---|---|---|---|---|
| Landau | 8 | 1.9967 [1.9954, 1.9987] | 5 | 0% | 1.988, 1.997, 1.999, 2.000 |
| Landau | 16 | 1.9952 [1.9950, 1.9952] | 5 | 0% | 1.983, 1.996, 1.999, 2.000 |
| Landau | 24 | 1.9952 [1.9948, 1.9953] | 5 | 0% | 1.983, 1.996, 1.999, 2.000 |
| Landau | 32 | 1.9953 [1.9949, 1.9953] | 5 | 0% | 1.983, 1.996, 1.999, 2.000 |
| Landau | 40 | 1.9952 [1.9949, 1.9953] | 5 | 0% | 1.983, 1.996, 1.999, 2.000 |
| Two-stream | 8 | 1.9879 [1.9876, 1.9885] | 5 | 0% | 1.959, 1.990, 1.997, 1.999 |
| Two-stream | 16 | 1.9873 [1.9871, 1.9878] | 5 | 0% | 1.957, 1.989, 1.997, 1.999 |
| Two-stream | 24 | 1.9873 [1.9871, 1.9878] | 5 | 0% | 1.957, 1.989, 1.997, 1.999 |
| Two-stream | 32 | 1.9873 [1.9871, 1.9878] | 5 | 0% | 1.957, 1.989, 1.997, 1.999 |
| Two-stream | 40 | 1.9873 [1.9870, 1.9878] | 5 | 0% | 1.957, 1.989, 1.997, 1.999 |

All pairs passed. The fitted orders are close to second order even when the total error levels off. [Endpoint medians, thresholds, masks and all bootstrap summaries](checks/fits-v2.json) are under each family's `time` object.

<details>
<summary>Step-halving distances and tolerance contamination</summary>

| Family | $R'$ | Median $d$ in step order | Median $s$ at every endpoint |
|---|---|---|---|
| Landau | 8 | 2.11e-02, 5.31e-03, 1.33e-03, 3.33e-04, 8.32e-05 | 1.28e-13, 0.00e+00, 0.00e+00, 0.00e+00, 7.45e-09, 1.47e-08 |
| Landau | 16 | 4.26e-02, 1.08e-02, 2.70e-03, 6.76e-04, 1.69e-04 | 7.75e-11, 2.03e-09, 1.45e-09, 3.60e-10, 9.40e-11, 0.00e+00 |
| Landau | 24 | 4.27e-02, 1.08e-02, 2.71e-03, 6.77e-04, 1.69e-04 | 4.22e-11, 2.89e-10, 3.90e-09, 1.45e-09, 3.61e-10, 7.91e-11 |
| Landau | 32 | 4.27e-02, 1.08e-02, 2.71e-03, 6.77e-04, 1.69e-04 | 2.07e-11, 1.98e-10, 3.85e-09, 2.17e-09, 5.39e-10, 1.22e-10 |
| Landau | 40 | 4.27e-02, 1.08e-02, 2.71e-03, 6.77e-04, 1.69e-04 | 1.73e-11, 1.32e-10, 3.82e-09, 2.18e-09, 5.56e-10, 1.27e-10 |
| Two-stream | 8 | 3.60e-02, 9.25e-03, 2.33e-03, 5.83e-04, 1.46e-04 | 1.73e-10, 1.05e-09, 1.79e-09, 4.52e-10, 1.03e-10, 3.12e-10 |
| Two-stream | 16 | 3.54e-02, 9.11e-03, 2.30e-03, 5.75e-04, 1.44e-04 | 1.98e-10, 5.24e-10, 1.05e-09, 4.14e-09, 8.00e-09, 3.24e-09 |
| Two-stream | 24 | 3.54e-02, 9.11e-03, 2.29e-03, 5.75e-04, 1.44e-04 | 2.28e-10, 5.63e-10, 8.42e-10, 3.26e-09, 8.68e-09, 3.66e-09 |
| Two-stream | 32 | 3.54e-02, 9.11e-03, 2.29e-03, 5.75e-04, 1.44e-04 | 2.10e-10, 5.35e-10, 7.64e-10, 2.83e-09, 7.83e-09, 3.47e-09 |
| Two-stream | 40 | 3.54e-02, 9.11e-03, 2.29e-03, 5.75e-04, 1.44e-04 | 2.08e-10, 5.60e-10, 7.79e-10, 2.68e-09, 7.35e-09, 3.54e-09 |

</details>

## Q4 · Error after step refinement

The width test compares tight solves at 1024, 2048 steps. Require the change in median peak errors and the median main-to-tight distance each below 1% of the fine median error. The time estimate divides the median trajectory gap by three and by the fine median error. It assumes second order. A pass concerns time and solver tolerance only. The quadrature and reference can still contribute.

| Family | $R'$ | $M$ | Seen | Median peak | Worst peak | Above | Distribution | Change | Tolerance gap | Time estimate | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Landau | 8 | 280 | 98.125% | 39.759% | 63.398% | 6 | 0.055272% | 0.00111% | 3.69e-06% | 0.00698% | yes |
| Landau | 16 | 824 | 98.02% | 0.2161% | 0.37084% | 0 | 0.00030142% | 1.15% | 0% | 2.61% | no |
| Landau | 24 | 1532 | 98.006% | 0.1957% | 0.20597% | 0 | 0.00026065% | 2.5% | 4.04e-06% | 2.88% | no |
| Landau | 32 | 2720 | 98.002% | 0.2263% | 0.24048% | 0 | 0.0003049% | 1.37% | 5.38e-06% | 2.49% | no |
| Landau | 40 | 2772 | 98.006% | 0.23546% | 0.23599% | 0 | 0.00030461% | 1.71% | 5.39e-06% | 2.4% | no |
| Two-stream | 8 | 400 | 98.079% | 4.1349% | 5.4549% | 6 | 0.095669% | 0.00174% | 7.55e-07% | 0.118% | yes |
| Two-stream | 16 | 1592 | 98.029% | 0.08545% | 0.10311% | 0 | 0.0016022% | 10.1% | 0.00038% | 5.61% | no |
| Two-stream | 24 | 1660 | 98.039% | 0.19959% | 0.21062% | 0 | 0.0045125% | 0.871% | 0.000183% | 2.4% | yes |
| Two-stream | 32 | 2060 | 98.026% | 0.22784% | 0.2332% | 0 | 0.00509% | 0.767% | 0.000152% | 2.1% | yes |
| Two-stream | 40 | 2416 | 98.004% | 0.14878% | 0.15553% | 0 | 0.0033239% | 1% | 0.000238% | 3.22% | no |

**A2, post-data.** The registered Landau slope has too few qualifying widths. Retesting at 8192, 16384 steps with the same bank and lattice qualifies every width on both families.

| Family | $R'$ | $M$ | Seen | Median peak | Worst peak | Above | Distribution | Change | Tolerance gap | Time estimate | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Landau | 8 | 280 | 98.125% | 39.759% | 63.398% | 6 | 0.055272% | 1.74e-05% | 6.77e-07% | 0.000109% | yes |
| Landau | 16 | 824 | 98.02% | 0.21545% | 0.37009% | 0 | 0.00030053% | 0.0133% | 0.00708% | 0.0409% | yes |
| Landau | 24 | 1532 | 98.006% | 0.19436% | 0.20456% | 0 | 0.00025882% | 0.0309% | 0.000843% | 0.0454% | yes |
| Landau | 32 | 2720 | 98.002% | 0.22555% | 0.23937% | 0 | 0.00030352% | 0.0144% | 0% | 0.0391% | yes |
| Landau | 40 | 2772 | 98.006% | 0.23433% | 0.23494% | 0 | 0.00030313% | 0.0216% | 0% | 0.0376% | yes |
| Two-stream | 8 | 400 | 98.079% | 4.1349% | 5.455% | 6 | 0.095674% | 2.75e-05% | 0.000341% | 0.00184% | yes |
| Two-stream | 16 | 1592 | 98.029% | 0.082998% | 0.1018% | 0 | 0.0015969% | 0.135% | 0.000697% | 0.0902% | yes |
| Two-stream | 24 | 1660 | 98.039% | 0.19902% | 0.21023% | 0 | 0.0045017% | 0.0136% | 0.000223% | 0.0376% | yes |
| Two-stream | 32 | 2060 | 98.026% | 0.22734% | 0.23265% | 0 | 0.0050771% | 0.0104% | 0.000192% | 0.0329% | yes |
| Two-stream | 40 | 2416 | 98.004% | 0.14825% | 0.15504% | 0 | 0.003312% | 0.017% | 0.000302% | 0.0505% | yes |

| Family | Panel | Qualified widths | Qualified slope [CI] | All widths, descriptive [CI] |
|---|---|---|---|---|
| Landau | Registered | 8 | unavailable | -3.0526 [-3.3099, -2.8643] |
| Two-stream | Registered | 8, 24, 32 | -2.2762 [-2.4279, -2.1788] | -1.7411 [-1.8955, -1.6275] |
| Landau | A2 | 8, 16, 24, 32, 40 | -3.0556 [-3.3133, -2.8665] | -3.0556 [-3.3133, -2.8665] |
| Two-stream | A2 | 8, 16, 24, 32, 40 | -1.7386 [-1.8941, -1.6297] | -1.7386 [-1.8941, -1.6297] |

Intervals here condition on the listed widths. The large drop after the narrowest bank dominates the all-width slope. More functions can increase the error. Each prefix also changes which tests enter the projection. These data support no monotone width law.

## Q5 · Accuracy-matched time on the full grid

Time each family in a single job per menu. Fix the model at 256 main-tolerance steps and score the returned field over **every** $64^4$ node. Each classical request includes initialization and periodic trigonometric interpolation in all refined axes. Each model request includes cold projection, evolution and dense final decode. Compilation, reusable geometry including sampled basis factors, offline training, operator assembly and transfers are excluded. Use 3 synchronized repetitions after warm-up and GPU burn-in, taking the median within each case and then across cases. Correctness and cost come from the same invocations.

For each width choose the lowest median time among solvers with no greater median error, no greater worst error, or both. Break ties by configuration identifier. A ratio is classical time divided by model time. A lower interval endpoint above unity is required for a speedup. Repeat the full selection in every resample. Intervals condition on finding a match.

### Registered menu

Use 72 classical candidates per family. Cross spectral (`fft`) and centred (`fd`) solvers with spatial × velocity sides 8×32, 12×48, 16×16, 16×64, 24×24, 32×32, 40×40, 48×48, 64×64 and step counts 32, 64, 128, 256. A winner is written as method $N_x\times N_v$ / steps, with two axes per side. The detailed tables include the cheapest configuration separately for every criterion.

| Family | $R'$ | Median error | Worst error | Above | Model ms | Median match [CI] | Worst match [CI] | Joint match [CI] |
|---|---|---|---|---|---|---|---|---|
| Landau | 8 | 39.768% | 63.396% | 6 | 27.8 | 0.255× [0.246, 0.262] | 0.253× [0.245, 0.258] | 0.255× [0.246, 0.262] |
| Landau | 16 | 0.44085% | 0.56059% | 0 | 27.3 | 0.860× [0.477, 0.923] | 0.479× [0.477, 0.862] | 0.860× [0.478, 0.923] |
| Landau | 24 | 0.44552% | 0.4713% | 0 | 25.4 | 0.924× [0.511, 1.006] | 0.515× [0.497, 0.939] | 0.924× [0.511, 1.006] |
| Landau | 32 | 0.44976% | 0.48398% | 0 | 29 | 0.811× [0.433, 0.892] | 0.452× [0.432, 0.822] | 0.811× [0.438, 0.892] |
| Landau | 40 | 0.46249% | 0.48264% | 0 | 29.4 | 0.446× [0.426, 0.821] | 0.446× [0.426, 0.785] | 0.446× [0.426, 0.821] |
| Landau | Fixed | 154.01% | 155.77% | 6 | 33.6 | 0.146× [0.145, 0.154] | 0.150× [0.150, 0.154] | 0.150× [0.150, 0.154] |
| Two-stream | 8 | 4.1336% | 4.8096% | 6 | 26.4 | 0.330× [0.322, 0.336] | 0.330× [0.322, 0.336] | 0.330× [0.322, 0.336] |
| Two-stream | 16 | 0.096813% | 0.11086% | 0 | 29.9 | 1.583× [1.528, 1.614] | 1.583× [1.528, 1.614] | 1.583× [1.528, 1.614] |
| Two-stream | 24 | 0.23643% | 0.23773% | 0 | 28.1 | 1.686× [1.622, 1.715] | 1.686× [1.622, 1.715] | 1.686× [1.622, 1.715] |
| Two-stream | 32 | 0.26447% | 0.26967% | 0 | 31.1 | 1.522× [1.507, 1.544] | 1.522× [1.507, 1.544] | 1.522× [1.507, 1.544] |
| Two-stream | 40 | 0.18173% | 0.18931% | 0 | 31.3 | 1.511× [1.489, 1.520] | 1.511× [1.489, 1.520] | 1.511× [1.489, 1.520] |
| Two-stream | Fixed | 9360.6% | 10781% | 6 | 46.7 | 0.101× [0.099, 0.103] | 0.101× [0.099, 0.103] | 0.101× [0.099, 0.103] |

<details>
<summary>Cheapest eligible solvers by error criterion, with selection counts</summary>

| Family | $R'$ | Criterion | Winner | Solver ms | Median error | Worst error | Reselected | Missing |
|---|---|---|---|---|---|---|---|---|
| Landau | 8 | median | fft 12×48 / 32 | 7.08 | 1.8615% | 1.9125% | 1191 | 0 |
| Landau | 8 | worst | fd 12×48 / 32 | 7.04 | 40.28% | 41.625% | 1796 | 0 |
| Landau | 8 | both | fft 12×48 / 32 | 7.08 | 1.8615% | 1.9125% | 1191 | 0 |
| Landau | 16 | median | fft 16×64 / 64 | 23.5 | 0.43716% | 0.44721% | 587 | 0 |
| Landau | 16 | worst | fft 12×48 / 64 | 13.1 | 0.45956% | 0.47056% | 1481 | 0 |
| Landau | 16 | both | fft 16×64 / 64 | 23.5 | 0.43716% | 0.44721% | 661 | 0 |
| Landau | 24 | median | fft 16×64 / 64 | 23.5 | 0.43716% | 0.44721% | 842 | 0 |
| Landau | 24 | worst | fft 12×48 / 64 | 13.1 | 0.45956% | 0.47056% | 1354 | 0 |
| Landau | 24 | both | fft 16×64 / 64 | 23.5 | 0.43716% | 0.44721% | 887 | 0 |
| Landau | 32 | median | fft 16×64 / 64 | 23.5 | 0.43716% | 0.44721% | 602 | 0 |
| Landau | 32 | worst | fft 12×48 / 64 | 13.1 | 0.45956% | 0.47056% | 1509 | 0 |
| Landau | 32 | both | fft 16×64 / 64 | 23.5 | 0.43716% | 0.44721% | 672 | 0 |
| Landau | 40 | median | fft 12×48 / 64 | 13.1 | 0.45956% | 0.47056% | 1200 | 0 |
| Landau | 40 | worst | fft 12×48 / 64 | 13.1 | 0.45956% | 0.47056% | 1857 | 0 |
| Landau | 40 | both | fft 12×48 / 64 | 13.1 | 0.45956% | 0.47056% | 1179 | 0 |
| Landau | Fixed | median | fd 16×16 / 32 | 4.89 | 152.32% | 160.59% | 1171 | 0 |
| Landau | Fixed | worst | fd 8×32 / 32 | 5.05 | 114.74% | 125.63% | 1414 | 0 |
| Landau | Fixed | both | fd 8×32 / 32 | 5.05 | 114.74% | 125.63% | 1414 | 0 |
| Two-stream | 8 | median | fft 8×32 / 64 | 8.72 | 1.38% | 1.5461% | 2000 | 0 |
| Two-stream | 8 | worst | fft 8×32 / 64 | 8.72 | 1.38% | 1.5461% | 2000 | 0 |
| Two-stream | 8 | both | fft 8×32 / 64 | 8.72 | 1.38% | 1.5461% | 2000 | 0 |
| Two-stream | 16 | median | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 16 | worst | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 16 | both | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 24 | median | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 24 | worst | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 24 | both | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 32 | median | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 32 | worst | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 32 | both | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 40 | median | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 40 | worst | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | 40 | both | fft 12×48 / 256 | 47.3 | 0.075326% | 0.081071% | 2000 | 0 |
| Two-stream | Fixed | median | fft 16×16 / 32 | 4.72 | 68.187% | 77.493% | 1860 | 0 |
| Two-stream | Fixed | worst | fft 16×16 / 32 | 4.72 | 68.187% | 77.493% | 1860 | 0 |
| Two-stream | Fixed | both | fft 16×16 / 32 | 4.72 | 68.187% | 77.493% | 1860 | 0 |

</details>

### A3 · Post-data challenge to the classical menu

Re-time the same banks against 110 candidates per family. Retain every point-estimate winner for the trained widths and add spectral grids crossing $N_x=4, 6, 8$ with $N_v=40, 48$ at 32, 48, 64, 68, 72, 80, 128, 144, 152, 160, 168, 176, 192, 224, 232, 240, 256 steps. The very small spatial grids exploit the weak fundamental waves. Full-grid scores still penalize omitted harmonics. This separate experiment tests the sensitivity to the candidate set. Clock readings never cross job boundaries.

**A3 erratum.** The enumerated menu omitted the registered fixed-feature two-stream winner (fft 16×16 / 32) in the post-data challenge. All trained-width winners were included. The fixed arm's challenge ratios apply only to the enumerated menu. The registered comparison for that arm remains available above.

| Family | $R'$ | Median error | Worst error | Above | Model ms | Median match [CI] | Worst match [CI] | Joint match [CI] |
|---|---|---|---|---|---|---|---|---|
| Landau | 8 | 39.768% | 63.396% | 6 | 26.9 | 0.174× [0.169, 0.182] | 0.174× [0.169, 0.182] | 0.174× [0.169, 0.182] |
| Landau | 16 | 0.44085% | 0.56059% | 0 | 26.3 | 0.351× [0.330, 0.370] | 0.332× [0.330, 0.354] | 0.351× [0.330, 0.370] |
| Landau | 24 | 0.44552% | 0.4713% | 0 | 24.9 | 0.370× [0.347, 0.379] | 0.370× [0.349, 0.377] | 0.370× [0.350, 0.379] |
| Landau | 32 | 0.44976% | 0.48398% | 0 | 28 | 0.329× [0.301, 0.337] | 0.311× [0.300, 0.332] | 0.329× [0.305, 0.337] |
| Landau | 40 | 0.46249% | 0.48264% | 0 | 28.2 | 0.310× [0.297, 0.338] | 0.310× [0.297, 0.331] | 0.310× [0.302, 0.338] |
| Landau | Fixed | 154.01% | 155.77% | 6 | 32.6 | 0.143× [0.141, 0.148] | 0.143× [0.141, 0.148] | 0.143× [0.141, 0.148] |
| Two-stream | 8 | 4.1336% | 4.8096% | 6 | 26.5 | 0.243× [0.238, 0.253] | 0.243× [0.238, 0.253] | 0.243× [0.238, 0.253] |
| Two-stream | 16 | 0.096813% | 0.11086% | 0 | 29.9 | 1.049× [0.987, 1.064] | 0.981× [0.953, 1.060] | 1.049× [0.987, 1.064] |
| Two-stream | 24 | 0.23643% | 0.23773% | 0 | 27.8 | 0.728× [0.707, 0.766] | 0.766× [0.714, 0.769] | 0.766× [0.714, 0.769] |
| Two-stream | 32 | 0.26447% | 0.26967% | 0 | 30.7 | 0.626× [0.599, 0.662] | 0.626× [0.599, 0.663] | 0.626× [0.599, 0.663] |
| Two-stream | 40 | 0.18173% | 0.18931% | 0 | 30.8 | 0.754× [0.706, 0.823] | 0.754× [0.712, 0.758] | 0.754× [0.714, 0.823] |
| Two-stream | Fixed | 9360.6% | 10781% | 6 | 46.6 | 0.099× [0.097, 0.100] | 0.099× [0.097, 0.100] | 0.099× [0.097, 0.100] |

<details>
<summary>Cheapest eligible solvers by error criterion, with selection counts</summary>

| Family | $R'$ | Criterion | Winner | Solver ms | Median error | Worst error | Reselected | Missing |
|---|---|---|---|---|---|---|---|---|
| Landau | 8 | median | fft 4×40 / 32 | 4.67 | 5.5766% | 10.559% | 1887 | 0 |
| Landau | 8 | worst | fft 4×40 / 32 | 4.67 | 5.5766% | 10.559% | 1887 | 0 |
| Landau | 8 | both | fft 4×40 / 32 | 4.67 | 5.5766% | 10.559% | 1887 | 0 |
| Landau | 16 | median | fft 4×48 / 68 | 9.22 | 0.41227% | 0.42775% | 1046 | 0 |
| Landau | 16 | worst | fft 4×48 / 64 | 8.72 | 0.46029% | 0.47615% | 1378 | 0 |
| Landau | 16 | both | fft 4×48 / 68 | 9.22 | 0.41227% | 0.42775% | 1148 | 0 |
| Landau | 24 | median | fft 4×48 / 68 | 9.22 | 0.41227% | 0.42775% | 1503 | 0 |
| Landau | 24 | worst | fft 4×48 / 68 | 9.22 | 0.41227% | 0.42775% | 1507 | 0 |
| Landau | 24 | both | fft 4×48 / 68 | 9.22 | 0.41227% | 0.42775% | 1752 | 0 |
| Landau | 32 | median | fft 4×48 / 68 | 9.22 | 0.41227% | 0.42775% | 1281 | 0 |
| Landau | 32 | worst | fft 4×48 / 64 | 8.72 | 0.46029% | 0.47615% | 1380 | 0 |
| Landau | 32 | both | fft 4×48 / 68 | 9.22 | 0.41227% | 0.42775% | 1386 | 0 |
| Landau | 40 | median | fft 4×48 / 64 | 8.72 | 0.46029% | 0.47615% | 1200 | 0 |
| Landau | 40 | worst | fft 4×48 / 64 | 8.72 | 0.46029% | 0.47615% | 1509 | 0 |
| Landau | 40 | both | fft 4×48 / 64 | 8.72 | 0.46029% | 0.47615% | 1036 | 0 |
| Landau | Fixed | median | fft 4×40 / 32 | 4.67 | 5.5766% | 10.559% | 1887 | 0 |
| Landau | Fixed | worst | fft 4×40 / 32 | 4.67 | 5.5766% | 10.559% | 1887 | 0 |
| Landau | Fixed | both | fft 4×40 / 32 | 4.67 | 5.5766% | 10.559% | 1887 | 0 |
| Two-stream | 8 | median | fft 4×40 / 48 | 6.43 | 2.9312% | 3.4166% | 1887 | 0 |
| Two-stream | 8 | worst | fft 4×40 / 48 | 6.43 | 2.9312% | 3.4166% | 1887 | 0 |
| Two-stream | 8 | both | fft 4×40 / 48 | 6.43 | 2.9312% | 3.4166% | 1887 | 0 |
| Two-stream | 16 | median | fft 6×40 / 240 | 31.3 | 0.094523% | 0.098354% | 1670 | 0 |
| Two-stream | 16 | worst | fft 6×40 / 224 | 29.3 | 0.10788% | 0.11025% | 1346 | 0 |
| Two-stream | 16 | both | fft 6×40 / 240 | 31.3 | 0.094523% | 0.098354% | 1681 | 0 |
| Two-stream | 24 | median | fft 6×40 / 152 | 20.2 | 0.22658% | 0.24136% | 1682 | 0 |
| Two-stream | 24 | worst | fft 6×40 / 160 | 21.3 | 0.20483% | 0.21752% | 1382 | 0 |
| Two-stream | 24 | both | fft 6×40 / 160 | 21.3 | 0.20483% | 0.21752% | 1390 | 0 |
| Two-stream | 32 | median | fft 6×40 / 144 | 19.2 | 0.25216% | 0.26933% | 1747 | 0 |
| Two-stream | 32 | worst | fft 6×40 / 144 | 19.2 | 0.25216% | 0.26933% | 1509 | 0 |
| Two-stream | 32 | both | fft 6×40 / 144 | 19.2 | 0.25216% | 0.26933% | 1390 | 0 |
| Two-stream | 40 | median | fft 6×40 / 176 | 23.2 | 0.17015% | 0.17931% | 953 | 0 |
| Two-stream | 40 | worst | fft 6×40 / 176 | 23.2 | 0.17015% | 0.17931% | 1828 | 0 |
| Two-stream | 40 | both | fft 6×40 / 176 | 23.2 | 0.17015% | 0.17931% | 1609 | 0 |
| Two-stream | Fixed | median | fft 4×40 / 32 | 4.6 | 5.7964% | 5.9355% | 1753 | 0 |
| Two-stream | Fixed | worst | fft 4×40 / 32 | 4.6 | 5.7964% | 5.9355% | 1753 | 0 |
| Two-stream | Fixed | both | fft 4×40 / 32 | 4.6 | 5.7964% | 5.9355% | 1753 | 0 |

</details>

Both menus are finite. Neither determines a globally optimal classical implementation. In particular, [dynamical low-rank Vlasov solvers](https://arxiv.org/abs/1801.01103) are a stronger structured comparator that was not timed. The symmetry and simple spatial spectra of these families may also benefit such methods.

### Scaling on a single NVIDIA H100 PCIe

Use the first held-out Landau case, 64 steps and width 40 throughout. Time materialization on the whole native grid. Intervals in this table are the minimum and maximum repetition, in milliseconds. They are descriptive.

| $N$ | $n$ | Spectral | Centred | Evolve | Decode | Complete model |
|---|---|---|---|---|---|---|
| 32 | 1,048,576 | 17.4 [17.3, 17.5] | 17.4 [17.3, 17.7] | 7.94 [7.9, 8.02] | 0.526 [0.511, 0.604] | 8.46 [8.41, 8.62] |
| 48 | 5,308,416 | 104 [104, 105] | 104 [104, 106] | 8.09 [8, 8.33] | 0.674 [0.66, 0.689] | 8.76 [8.66, 9.02] |
| 64 | 16,777,216 | 312 [311, 312] | 311 [311, 311] | 7.81 [7.77, 8.17] | 0.683 [0.671, 0.822] | 8.49 [8.44, 8.99] |
| 80 | 40,960,000 | 739 [739, 740] | 739 [739, 739] | 7.6 [7.54, 7.83] | 1.02 [1.01, 1.15] | 8.62 [8.55, 8.98] |
| 96 | 84,934,656 | 1.53e+03 [1.53e+03, 1.53e+03] | 1.53e+03 [1.52e+03, 1.53e+03] | 7.56 [7.49, 7.78] | 1.58 [1.56, 1.64] | 9.14 [9.05, 9.42] |
| 112 | 157,351,936 | 2.82e+03 [2.82e+03, 2.82e+03] | 2.82e+03 [2.82e+03, 2.82e+03] | 7.47 [7.44, 8.07] | 2.61 [2.54, 2.85] | 10.1 [9.98, 10.9] |
| 128 | 268,435,456 | 4.74e+03 [4.74e+03, 4.74e+03] | 4.74e+03 [4.74e+03, 4.74e+03] | 7.92 [7.88, 8.33] | 4.3 [4.25, 4.37] | 12.2 [12.2, 12.7] |

Fit $\mathrm{time}\propto n^\alpha$ against total points $n=N^4$ only on the contiguous largest sizes with at least three measurements, $N\ge 64$, whose time per point stays within a factor 1.5 of its minimum in that range. This empirical throughput plateau is a saturation proxy. We did not measure hardware occupancy. Evolution is grid-independent by construction. The complete model never met the fit condition.

| Path | Fitted $N$ | $\alpha$ |
|---|---|---|
| fft | 64, 80, 96, 112, 128 | 0.9840 |
| fd | 64, 80, 96, 112, 128 | 0.9843 |
| evolve | — | — |
| decode | 96, 112, 128 | 0.8686 |
| model | — | — |

The solver cost grows almost linearly in grid points. Decoding also grows because returning a dense field requires writing all points. The complete query includes both stages. No timing in this panel establishes a matched speedup. For consistency only, score the timed outputs on the common $16^4$ samples against the reference. The model uses a relatively large step here. Its sample error exceeds the target, so the scaling results describe a different accuracy regime from the matched timings.

| $N$ | Spectral sample error | Centred sample error | Model sample error |
|---|---|---|---|
| 32 | 0.34117% | 9.6965% | 4.647% |
| 48 | 0.33518% | 4.3421% | 4.647% |
| 64 | 0.33525% | 2.4507% | 4.647% |
| 80 | 0.33524% | 1.5791% | 4.647% |
| 96 | 0.33524% | 1.113% | 4.647% |
| 112 | 0.33524% | 0.84006% | 4.647% |
| 128 | 0.33524% | 0.67087% | 4.647% |

### Cost against step count

Within each registered matching job use 64, 128, 256 steps on the full output grid. These slopes describe dependence on steps at a fixed mesh. Each row includes the final errors from those same timed requests.

| Family | Path | Median ms | Median errors | Slope vs steps [CI] |
|---|---|---|---|---|
| Landau | fft | 410, 814, 1.62e+03 | 0.43716%, 0.10655%, 0.025285% | 0.9907 [0.9906, 0.9910] |
| Landau | fd | 410, 814, 1.62e+03 | 1.9956%, 2.0948%, 2.127% | 0.9908 [0.9907, 0.9913] |
| Landau | w40 | 9.62, 17.9, 29.4 | 5.7511%, 1.4983%, 0.46249% | 0.8050 [0.7833, 0.8425] |
| Two-stream | fft | 410, 813, 1.62e+03 | 1.2908%, 0.31687%, 0.075324% | 0.9908 [0.9905, 0.9910] |
| Two-stream | fd | 410, 813, 1.62e+03 | 5.5332%, 6.4031%, 6.6199% | 0.9908 [0.9904, 0.9912] |
| Two-stream | w40 | 9.69, 17.1, 31.3 | 0.81798%, 0.29689%, 0.18173% | 0.8459 [0.8408, 0.8562] |

![Grid cost and quadrature sensitivity](scaling-v2.svg)

Both axes are logarithmic in each panel. The right panel uses the registered lattice sweep. The failed Landau rule is omitted.

## Q6 · Off-mesh quadrature

At $R'=40$ and 512 tight steps, vary $m=49b^2$. Next and finest measure distances to other rules. Error compares with the reference solver. Each value is a median peak relative to the perturbation.

| $b$ | $m$ | L next | L finest | L error | L invalid | T next | T finest | T error | T invalid |
|---|---|---|---|---|---|---|---|---|---|
| 24 | 28,224 | — | — | — | 6 | 66.143% | 66.063% | 66.055% | 0 |
| 32 | 50,176 | 3.3262% | 3.2635% | 3.2356% | 0 | 0.16067% | 0.17995% | 0.29346% | 0 |
| 40 | 78,400 | 1.072% | 0.67459% | 0.68147% | 0 | 0.18375% | 0.10134% | 0.24317% | 0 |
| 48 | 112,896 | 0.71497% | 0.56314% | 0.48408% | 0 | 0.15181% | 0.18987% | 0.30605% | 0 |
| 64 | 200,704 | 0.62489% | 0.49391% | 0.56545% | 0 | 0.13427% | 0.10128% | 0.22159% | 0 |
| 80 | 313,600 | 0.43917% | 0.43917% | 0.4843% | 0 | 0.087635% | 0.087635% | 0.1344% | 0 |
| 96 | 451,584 | — | — | 0.26524% | 0 | — | — | 0.15626% | 0 |

The registered all-rule Landau slope is **unavailable**. The smallest lattice diverged on every case. A1 describes only complete rules. Two-stream's smallest lattice passed the solve check with a large error. Neither sequence decreases monotonically throughout.

**A2, post-data.** The extended ladder uses its own finest rule. These checks leave all deployed queries unchanged.

| $b$ | $m$ | L next | L finest | L error | L invalid | T next | T finest | T error | T invalid |
|---|---|---|---|---|---|---|---|---|---|
| 96 | 451,584 | 0.19182% | 0.19089% | 0.26524% | 0 | 0.025322% | 0.024306% | 0.15626% | 0 |
| 128 | 802,816 | 0.017871% | 0.019079% | 0.16996% | 0 | 0.0022165% | 0.0021204% | 0.14572% | 0 |
| 160 | 1,254,400 | 0.0027784% | 0.0030862% | 0.17321% | 0 | 0.00016023% | 0.00016405% | 0.14678% | 0 |
| 192 | 1,806,336 | 0.00057383% | 0.00057383% | 0.17346% | 0 | 1.0543e-05% | 1.0543e-05% | 0.14673% | 0 |
| 224 | 2,458,624 | — | — | 0.17352% | 0 | — | — | 0.14672% | 0 |

| Family | Panel | Finest $b$ | Range | Distance slope vs $m$ [CI] |
|---|---|---|---|---|
| Landau | A1, valid rules only | 96 | 5-point fit | -0.9163 [-0.9278, -0.9100] |
| Two-stream | Registered | 96 | 6-point fit | -2.1326 [-2.1544, -2.1299] |
| Landau | A2, post-data | 224 | 4-point fit | -4.1661 [-4.1927, -4.1265] |
| Two-stream | A2, post-data | 224 | 4-point fit | -5.5264 [-5.5453, -5.5000] |

At the deployed $b=96$, the distance to the extended finest rule was 0.19089% on Landau and 0.024306% on two-stream. Quadrature is a substantial source of Landau error. Consecutive differences eventually become small while error against the solver persists. Agreement with a finer rule alone cannot certify model accuracy.

## Provenance and failure record

The long-horizon study used 12 jobs including the failed attempt, 2,740 allocated GPU-seconds or 0.7611 of 40 GPU-hours. Each accepted job ran on Tufts `gpu` with JAX 0.10.2, `jax_backend=gpu`, `float64` and `highest` matmul precision. Each accepted result records configuration, seeds, cases, widths, meshes, full commit, hardware and precision, with repetition arrays for timed requests. Sibling files include coefficients, checksums, sources, scheduler accounting and logs. The failed attempt links to its error log.

| Panel | Attempt | Job | GPU | Seconds | Commit |
|---|---|---|---|---|---|
| refL | [r2l](runs/r2l/output/result.json) | 8411694 | NVIDIA A100-PCIE-40GB | 150 | 431f230fb6 |
| refT | [r2t](runs/r2t/output/result.json) | 8411695 | NVIDIA A100-PCIE-40GB | 148 | 431f230fb6 |
| learnL | [n2lb](runs/n2lb/output/result.json) | 8411792 | NVIDIA A100-PCIE-40GB | 135 | 7ea0aeb668 |
| learnT | [n2t](runs/n2t/output/result.json) | 8411735 | NVIDIA A100-PCIE-40GB | 135 | 7a3fd9f6fc |
| matchL | [m2l](runs/m2l/output/result.json) | 8411789 | NVIDIA A100-PCIE-40GB | 454 | 7ea0aeb668 |
| matchT | [m2t](runs/m2t/output/result.json) | 8411790 | NVIDIA A100-PCIE-40GB | 451 | 7ea0aeb668 |
| scaleL | [s2l](runs/s2l/output/result.json) | 8411791 | NVIDIA H100 PCIe | 133 | 7ea0aeb668 |
| extraL | [x2l](runs/x2l/output/result.json) | 8411821 | NVIDIA A100-PCIE-40GB | 197 | f224489c5b |
| extraT | [x2t](runs/x2t/output/result.json) | 8411822 | NVIDIA A100-PCIE-40GB | 204 | f224489c5b |
| challengeL | [c2l](runs/c2l/output/result.json) | 8411944 | NVIDIA A100-PCIE-40GB | 301 | c03295137d |
| challengeT | [c2t](runs/c2t/output/result.json) | 8411945 | NVIDIA A100-PCIE-40GB | 298 | c03295137d |
| failed | [n2l](runs/n2l/logs/8411734.err) | 8411734 | NVIDIA A100-PCIE-40GB | 134 | 7a3fd9f6fc |

**A1 failure.** Strict JSON serialization rejected a nonfinite score after the smallest Landau rule diverged. We exclude all scores from this failed attempt. The repeat used identical seeds and recorded invalid trajectories explicitly. Both archives independently show divergence on 6 cases. Frozen weights used for registered timing agreed with the repeat to 2.59e-14 in maximum absolute difference. CPU affinity warnings occurred in n2lb, x2l. GPU preflights passed and those jobs contributed no timings.

**Independent checks.** NumPy rebuilt the nonlinear features, ordered bank and dense-score norms using saved coefficients, reference projections and orthogonal remainder norms. The checks verified test coverage, prefix orthogonality and minimum test counts. Classical matched panels retained independent host sums of squared differences by spatial row from the timed dense fields. The scaling panel retained common samples only. A second implementation sorted by cost before filtering and reproduced the paired winners, counts, ratios and intervals. The largest discrepancy in shared reference statistics or samples across panels was 1.42e-14.

Across 40,100 checks, the largest scaled difference was 1.31e-13. Corruption checks flagged 32,874 of 32,880 comparisons. Controls use swapped cases, time shifts and swapped classical error rows. Every applicable control group broke agreement. Some individual corrupted scalars remained within threshold. The single-case scaling job has no swap or time control.

| Check | Compared | Max scaled difference | Controls rejected / tried |
|---|---|---|---|
| [r2l](checks/accept-r2l.json) | 1,152 | 3.38e-16 | 576 / 576 |
| [r2t](checks/accept-r2t.json) | 1,152 | 1.11e-16 | 576 / 576 |
| [n2lb](checks/accept-n2lb.json) | 4,917 | 1.31e-13 | 6,336 / 6,336 |
| [n2t](checks/accept-n2t.json) | 4,965 | 8.65e-14 | 6,432 / 6,432 |
| [m2l](checks/accept-m2l.json) | 4,629 | 5.96e-14 | 3,162 / 3,168 |
| [m2t](checks/accept-m2t.json) | 4,629 | 9.10e-15 | 3,168 / 3,168 |
| [s2l](checks/accept-s2l.json) | 1,748 | 3.66e-15 | 0 / 0 |
| [x2l](checks/accept-x2l.json) | 2,565 | 1.15e-13 | 1,920 / 1,920 |
| [x2t](checks/accept-x2t.json) | 2,565 | 6.29e-14 | 1,920 / 1,920 |
| [c2l](checks/accept-c2l.json) | 5,889 | 5.95e-14 | 4,392 / 4,392 |
| [c2t](checks/accept-c2t.json) | 5,889 | 7.22e-15 | 4,392 / 4,392 |

A scaled difference divides the absolute discrepancy by the larger of unity and the magnitude of the recorded value. The limit is 1.00e-08. [Reproduction steps](README.md) include the byte check and bootstrap tests.

## Glossary

- **Family, case, held-out, PCG64** refer to an equilibrium type, one draw of amplitude $a$ and wave number $k$, exclusion from training and the random generator. L and T in tables or job names stand for Landau and two-stream.
- **Landau damping and two-stream growth** describe electric oscillations fading through mixing of velocities and an instability fed by counterpropagating beams. $F$ is the uniform equilibrium. Wave means the perturbation $f-F$. Field energy measures the spatial mean of squared electric field up to a constant.
- **Filamentation, tail and Nyquist mode** mean increasingly fine velocity structure, the relative norm in high spatial frequencies and the highest representable frequency. A velocity gap compares resolutions at shared nodes. Drift is relative change from the initial value. A final ratio divides the final norm or energy by its initial value.
- **$N$, $N_x$, $N_v$, $n$** mean nodes per axis, per position axis, per velocity axis and total grid points. $T$ is end time, $\Delta t$ is time per step and $\Delta v$ is the velocity spacing.
- **Spectral or fft, centred or fd, Strang** describe Fourier differentiation, centred finite differences and symmetric splitting of position and velocity updates. A coarse solve uses fewer points. Interpolation fills the requested grid between its nodes.
- **Peak, distribution, above, worst** mean maximum over sampled times, error scaled by the whole field norm, count of cases over target and largest case error. Median is the central value. Distances and errors use the Euclidean norm.
- **Network, bank, width $R'$, prefix** denote a trainable map from coordinates, the resulting ordered basis functions, how many are used and the subset starting at the first function. Fixed is the pilot architecture refitted on the new data. A snapshot is a training field at one time. SiLU is a smooth activation. Adam updates weights from loss gradients.
- **Span, tests $M$, seen, QR** refer to linear combinations of the bank, the number of smooth functions used to average the equation, minimum captured energy across bank columns and a matrix factorization into orthogonal and triangular parts. Singular value decomposition ranks training directions by their contribution. The weak solve fits averages of the governing equation.
- **Quadrature, $m$, $b$, next, finest, invalid** are integration by weighted sampling, total points, nodes per velocity axis, distance to the following rule, distance to the largest rule in that table and the number of failed cases. Off-mesh rules are independent of output resolution.
- **Crank–Nicolson, tolerance, main and tight** mean the implicit time step averaging both endpoint derivatives, the relative residual limit and the two levels of solver accuracy. $d$ is the step-halving distance and $s$ is the tolerance distance. Eligible counts pairs above the contamination limit. Insufficient is the fraction of resamples with too few pairs.
- **Slope, adjacent, CI** mean a fitted power exponent, an exponent between neighbouring settings and the confidence interval from resampling whole cases with replacement. Registered settings preceded production. Post-data checks followed observed results. A dash denotes a missing comparison or unavailable fit.
- **Floor, change, tolerance gap, time estimate, pass** refer to error remaining after refinement, the relative shift of median error, the relative effect of tightening the solve, the remaining time error inferred from step halving and whether the width meets the refinement criteria.
- **Query, evolve, decode, complete** mean one request after warm-up, advancing coefficients including initialization, evaluating the final field and their combined time. A throughput plateau is a range with comparable cost per grid point. The model timing label starting with w gives its width.
- **Match, winner, reselected, missing** mean satisfying the stated error condition, the cheapest eligible configuration, how many draws select the point-estimate winner again and how many draws lack a match. A joint match satisfies both error conditions.
- **Panel, attempt, job, GPU, commit** identify the measurement, archive folder, scheduler allocation, graphics processor and source revision. Compared counts numeric checks. Controls rejected counts deliberately corrupted comparisons above the limit. GPU-hours sum device allocation time, including failed work.
