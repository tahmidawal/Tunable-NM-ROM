# When does the ordered bank beat classical Vlasov–Poisson solvers?

These are final results for two registered families. Registered V2 comes first, followed by its post-data fairness check. The original weak-wave study follows with its off-lattice failure and interpretation corrected.

## V2 · A weakly nonlinear cold-beam transient

**Registered V2. The bank was faster in the weakly nonlinear beam test.** At width 16, the bank returned 8 full distributions with 205,520,896 points each in 54.211 ms. Dense-time peak error was 0.22103% median and 0.23245% worst. The fastest classical method matching both, the nonlinear real FFT solver on 80×128 with 8 steps, took 401.37 ms. Classical time divided by bank time was **7.404× [7.355×, 7.451×]**.

**POST-DATA V2-A3.** The expanded menu gave **7.382× [7.331×, 7.445×]** for the dense joint match. The bank remained faster. The full-distribution solver (real 80×128 / 8) retained first place at 401.37 ms. The cheapest qualifying perturbation solver (delta 80×128 / 8) took 401.50 ms. The two were effectively tied. The perturbation solver won 38.15% of paired bootstrap draws. The retimed bank took 54.368 ms. The output subset gave 7.382× [7.331×, 7.445×] using the same dense timing.

The initial perturbation $g(0)=a\,\mathrm{wave}(z)\,F$ retains the narrow velocity profile of the beams. The beam width $\sigma=0.128$ is close to the velocity spacing of about 0.1. At $N_x=80$ and $N_v=112$, the median dense error was $2.66\times 10^{-3}$, above the bank’s matching threshold of $2.21\times 10^{-3}$. The smallest grids meeting both error thresholds used 116 and 120 points per velocity axis. Moving from 128 to 120 cuts the solve’s grid-point count by only 12%. In this implementation, interpolation cost more time than the solve saved. The expanded menu left the winner unchanged within the new allocation. The change in the headline ratio reflects retiming.

On the registered output subset the joint match was real 80×128 / 8, giving **7.404× [7.355×, 7.451×]**. Output-time scoring reuses the dense trajectory timing and supplies no independent time measurement. The bank exceeded 1% on 0 of 6 dense trajectories. Physics flags affected 0 bank and 0 matching classical trajectories.

![Registered V2 query costs and normalized scaling on accurate grids](v2/costs.svg)

The registered classical match reached 0.068807% median and 0.072063% worst. The tighter matching margin was 0.15223%. The largest combined refinement diagnostic was 0.1144%. The margin exceeds that diagnostic. The selection is relative to the discrete reference. Refinement gaps do not bound continuum error.

This is a **short, weakly nonlinear cold-beam transient**. It runs to $T=0.3$, about 5% of a plasma period, with no trapping or saturation. The parameter box is narrow, $a\in[0.030,0.034)$ and $k\in[0.49,0.51)$. The bank learned spatial functions from snapshots. The 4 prescribed initial waves enter through the family, cold projection and diagnostics. Generalization to broadband excitations, long-time dynamics and recovery of training costs remain open.

**Width was effectively inert here.** Widths 8–24 gave 0.2210–0.2212% median dense error. The learned axis factors and joint spatial compression set the error floor. Projecting the held-out fields onto that full product space before truncating the bank gives 0.22092% median peak error. The largest training reconstruction error was 0.254%.

The best linearized solver missed the 1% target by factors of 16.963 and 16.061 on the two development cases, above the required factor of 10. The smallest passing grid in the nonlinear pilot was 96×120, or 132,710,400 points. The wider, pre-registered test menu also included smaller grids. Its smallest passing nonlinear grid was real 64×128 / 8 (67,108,864 points), with 0.80492% worst dense error. That satisfies 1% but misses the bank’s error. The best linearized median on held-out dense frames was 15.967%.

### How the regime qualified

[Registration and amendments](DESIGN-v2.md) · [coordinator follow-up](BRIEF-v2.md) · [replay instructions](README.md). The family uses equal cold populations with velocity spread 0.128. The perturbation amplitude ranges from 0.03 to 0.034 per wave. The classical pilot fixed the regime before learning or timing.

Each error is the peak of $\|f-f_{\rm ref}\|_2/\|f_{\rm ref}-F\|_2$ over the specified times. The two bands below measure the signal outside smaller spatial or velocity Fourier spaces. The thresholds $|j_x|\geq 24$ and $|j_u|\geq 43$ require spatial and velocity sides of at least 48 and 86, respectively. This implies at least 17,040,384 points, above the registered 64-per-axis threshold of 16,777,216 points. Either missing band rules out the target on that case. The lower bound applies to uniform tensor grids. The independently refined solution includes both spatial and velocity refinement.

| Cohort | Case | Spatial band | Velocity band | Fine gap | Time estimate | Best linear dense | Best linear output |
|---|---|---|---|---|---|---|---|
| Pilot | 0 | 5.7923% | 2.0056% | 0.10464% | 0.0012481% | 16.963% | 16.963% |
| Pilot | 1 | 5.4879% | 2.0097% | 0.11076% | 0.0012441% | 16.061% | 16.061% |
| Test | 0 | 5.4311% | 2.0104% | 0.11197% | 0.0012435% | — | — |
| Test | 1 | 5.522% | 2.0096% | 0.11041% | 0.0012403% | — | — |
| Test | 2 | 5.2751% | 2.01% | 0.11313% | 0.001268% | — | — |
| Test | 3 | 5.484% | 2.0087% | 0.10982% | 0.0012562% | — | — |
| Test | 4 | 5.39% | 2.0082% | 0.11026% | 0.0012737% | — | — |
| Test | 5 | 5.5853% | 2.007% | 0.10742% | 0.0012613% | — | — |

The reference used 112×128 and 48 Strang steps. The finer mesh was 128×144. The time estimate uses one third of the half-step-count gap.

### Learning and the timed decode

The bank used 8 training cases and 9 snapshots per case. Two coordinate networks learned 48 spatial and 32 velocity directions per axis. Joint training data supplied 96 spatial factors. The largest normalized training reconstruction error was 0.25367%, including projection loss. This measures representation separately from rollout.

```mermaid
flowchart LR
    A[Training fields] --> B[Learned axis functions]
    B --> C[Ordered product basis]
    C --> D[Shifted weak integrals]
    D --> E[Coefficient solve]
    C --> F[Timed Fourier interpolation]
    E --> G[Full distribution]
    F --> G
    classDef offline fill:#e2edf9,stroke:#336699,color:#123047
    classDef online fill:#d7f7e8,stroke:#11835c,color:#13392e
    class A,B,C,D offline
    class E,F,G online
```

The timer includes interpolation of the native network values on both axes, spatial factor assembly, coefficient contraction and the analytic background. The weak integrals use an off-mesh tensor rule. Its full product node count is large. Factorization keeps assembly offline and avoids a dense quadrature array.

| Width | Order per axis | Product nodes | Tests | Coverage | Condition |
|---|---|---|---|---|---|
| 8 | 192 | 1,358,954,496 | 520 | 98.004% | 1.0109 |
| 12 | 192 | 1,358,954,496 | 1100 | 98.012% | 1.0113 |
| 16 | 192 | 1,358,954,496 | 1168 | 98.012% | 1.017 |
| 24 | 192 | 1,358,954,496 | 2012 | 98.009% | 1.0173 |
| 16 | 240 | 3,317,760,000 | 1168 | 98.012% | 1.017 |

Raising the order per axis from 192 to 240 at width 16 changed the distribution by at most 1.13e-08% of the reference perturbation. The largest measured relative solver residual was 5.6376e-11 at tolerance 1e-10.

### Matched times on the sealed cohort

The inclusive menu has 42 classical configurations. The nonlinear subset removes the 8 linearized entries. Each request produced 8 frames, with every fourth frame defining the output subset. Stage boundaries are synchronized. Each measurement follows warm-up and clock burn. We took medians over 3 repetitions and then over cases. Intervals cover 95% of the paired case bootstrap distribution, with 2,000 draws at seed 20261211. Each draw repeats selection. Ties use the label. Misses are excluded from intervals. The joint dense inclusive match is primary. Other comparisons are registered secondary analyses. The same trained bank is used in every draw. The intervals capture case variability for this cohort and conditional menu selection. They exclude training variation, new hardware and changes of family.

| Width | Time in ms and CI | Dense median and CI | Dense worst and CI | Output median and CI | Output worst and CI |
|---|---|---|---|---|---|
| 8 | 54.387 [54.092, 54.574] | 0.22122% [0.21204%, 0.2298%] | 0.23256% [0.22347%, 0.23256%] | 0.22122% [0.21204%, 0.2298%] | 0.23256% [0.22347%, 0.23256%] |
| 12 | 55.165 [54.506, 55.418] | 0.22102% [0.21097%, 0.2294%] | 0.23244% [0.22346%, 0.23244%] | 0.22102% [0.21097%, 0.2294%] | 0.23244% [0.22346%, 0.23244%] |
| 16 | 54.211 [53.934, 54.606] | 0.22103% [0.21096%, 0.22941%] | 0.23245% [0.22347%, 0.23245%] | 0.22103% [0.21096%, 0.22941%] | 0.23245% [0.22347%, 0.23245%] |
| 24 | 53.829 [53.579, 54.041] | 0.22106% [0.21098%, 0.22944%] | 0.23248% [0.2235%, 0.23248%] | 0.22106% [0.21098%, 0.22944%] | 0.23248% [0.2235%, 0.23248%] |

Both menus produced the same matches and intervals in every row.


| Both menus | Width | Median match and ratio | Worst match and ratio | Joint match and ratio | Misses in order | Joint near gap |
|---|---|---|---|---|---|---|
| dense | 8 | real 80×128 / 8 · 7.38× [7.348×, 7.43×] | real 80×128 / 8 · 7.38× [7.348×, 7.43×] | real 80×128 / 8 · 7.38× [7.348×, 7.43×] | 0, 0, 0 | no |
| dense | 12 | real 80×128 / 8 · 7.276× [7.249×, 7.354×] | real 80×128 / 8 · 7.276× [7.249×, 7.354×] | real 80×128 / 8 · 7.276× [7.249×, 7.354×] | 0, 0, 0 | no |
| dense | 16 | real 80×128 / 8 · 7.404× [7.355×, 7.451×] | real 80×128 / 8 · 7.404× [7.355×, 7.451×] | real 80×128 / 8 · 7.404× [7.355×, 7.451×] | 0, 0, 0 | no |
| dense | 24 | real 80×128 / 8 · 7.456× [7.418×, 7.503×] | real 80×128 / 8 · 7.456× [7.418×, 7.503×] | real 80×128 / 8 · 7.456× [7.418×, 7.503×] | 0, 0, 0 | no |
| output | 8 | real 80×128 / 8 · 7.38× [7.348×, 7.43×] | real 80×128 / 8 · 7.38× [7.348×, 7.43×] | real 80×128 / 8 · 7.38× [7.348×, 7.43×] | 0, 0, 0 | no |
| output | 12 | real 80×128 / 8 · 7.276× [7.249×, 7.354×] | real 80×128 / 8 · 7.276× [7.249×, 7.354×] | real 80×128 / 8 · 7.276× [7.249×, 7.354×] | 0, 0, 0 | no |
| output | 16 | real 80×128 / 8 · 7.404× [7.355×, 7.451×] | real 80×128 / 8 · 7.404× [7.355×, 7.451×] | real 80×128 / 8 · 7.404× [7.355×, 7.451×] | 0, 0, 0 | no |
| output | 24 | real 80×128 / 8 · 7.456× [7.418×, 7.503×] | real 80×128 / 8 · 7.456× [7.418×, 7.503×] | real 80×128 / 8 · 7.456× [7.418×, 7.503×] | 0, 0, 0 | no |

### What the clock measured

At width 16 decoding and interpolation took 46.972 ms of 54.211 ms. Native full-order solves return fields directly. Their decode column counts only extra interpolation. The stage medians are computed separately and need not sum to total time.

| Method | Total ms | Encode ms | Solve ms | Decode ms | Outliers |
|---|---|---|---|---|---|
| Bank 24 | 53.829 | 0.06456 | 6.7164 | 47.08 | 0 |
| Bank 16 | 54.211 | 0.065132 | 7.1367 | 46.972 | 0 |
| Bank 8 | 54.387 | 0.066565 | 7.3231 | 47.011 | 0 |
| Bank 12 | 55.165 | 0.067754 | 7.877 | 47.124 | 0 |
| real 80×128 / 8 | 401.37 | 12.785 | 297.03 | 91.694 | 0 |

### Density decay and conservation

Median early density slopes were -0.50947 for the reference, -0.50937 for the bank and -0.50953 for its classical match. Maximum bank drifts in mass, total energy and distribution norm were 3.1492e-08, 5.736e-08, 3.4515e-07, respectively.

The slope fits the log absolute amplitude of the first prescribed density wave against time. It describes the initial transient. Each rate gap is the largest absolute discrepancy from the corresponding nonlinear reference. Drifts are fractions of the initial values. Flags apply the registered sign, rate and drift limits independently of the speed comparison.

| Method | Median slope | Rate gap | Mass drift | Energy drift | Norm drift | Flags |
|---|---|---|---|---|---|---|
| Reference | -0.50947 | — | 4.1078e-15 | 2.0332e-08 | 1.5543e-15 | — |
| Bank 24 | -0.50943 | 4.5946e-05 | 2.9707e-08 | 3.5678e-08 | 7.4844e-07 | 0 |
| Bank 16 | -0.50937 | 0.0001031 | 3.1492e-08 | 5.736e-08 | 3.4515e-07 | 0 |
| Bank 8 | -0.50962 | 0.00080238 | 3.1039e-08 | 7.2826e-07 | 2.5494e-06 | 0 |
| Bank 12 | -0.50945 | 3.5994e-05 | 3.1353e-08 | 6.7332e-08 | 4.1074e-07 | 0 |
| real 80×128 / 8 | -0.50953 | 6.203e-05 | 6.6613e-15 | 1.3307e-07 | 3.2779e-10 | 0 |
| fourth / 8 | -0.50947 | 2.7303e-06 | 0 | 0.00012693 | 0.011173 | 6 |

### Fixed-step scaling on accurate grids

Both methods met 1% at 5 of 5 scaling sizes. The worst bank error over all sizes was 0.22947%. The total exponents were 0.62759 [0.61951, 0.63849] for the bank and 0.90425 [0.90425, 0.90668] for the nonlinear real FFT. The low total exponent comes from the fixed-cost coefficient solve. Timed decoding alone scales with exponent 1.0168 [1.0032, 1.0187].

On a separate allocation the first 3 cases returned 2 frames per request. Real FFT used 16 steps and the bank used 48. The bank computed every coefficient frame. Fit $\log t=b+\alpha\log(N_x^2 N_v^2)$ across the common passing sizes, with the same sizes in every resample. The rate reflects the fixed solve and grid-dependent output together. These are finite-range fits. The linearized solver failed development accuracy, so no scaling fit was registered for it.

| Grid | Points | Used | Path | Median | Worst | Above | Total ms | Encode ms | Solve ms | Decode ms | Outliers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 96×120 | 132,710,400 | yes | real | 0.097933% | 0.098696% | 0 | 543.67 | 17.42 | 526.25 | 0 | 0 |
| 96×120 | 132,710,400 | yes | w16 | 0.22192% | 0.22947% | 0 | 15.211 | 0.072051 | 7.3765 | 7.6993 | 0 |
| 100×120 | 144,000,000 | yes | real | 0.09792% | 0.098685% | 0 | 534.32 | 16.444 | 518.01 | 0 | 0 |
| 100×120 | 144,000,000 | yes | w16 | 0.22192% | 0.22947% | 0 | 15.791 | 0.070427 | 7.4665 | 8.2713 | 0 |
| 108×128 | 191,102,976 | yes | real | 0.010359% | 0.01044% | 0 | 700.8 | 21.524 | 679.3 | 0 | 0 |
| 108×128 | 191,102,976 | yes | w16 | 0.2186% | 0.22637% | 0 | 18.738 | 0.074005 | 7.4244 | 11.261 | 0 |
| 120×128 | 235,929,600 | yes | real | 0.010348% | 0.010432% | 0 | 866.46 | 26.482 | 839.89 | 0 | 0 |
| 120×128 | 235,929,600 | yes | w16 | 0.2186% | 0.22637% | 0 | 21.107 | 0.072401 | 7.4688 | 13.534 | 0 |
| 128×144 | 339,738,624 | yes | real | 0.065143% | 0.066489% | 0 | 1225.3 | 37.56 | 1187.6 | 0 | 0 |
| 128×144 | 339,738,624 | yes | w16 | 0.22143% | 0.22901% | 0 | 27.502 | 0.070587 | 7.4442 | 20.044 | 0 |


| Path | Total exponent | Encode exponent | Solve exponent | Decode exponent |
|---|---|---|---|---|
| real | 0.90425 [0.90425, 0.90668] | 0.87145 [0.86715, 0.87975] | 0.90504 [0.90504, 0.90783] | — |
| w16 | 0.62759 [0.61951, 0.63849] | -0.0068648 [-0.023402, 0.028703] | 0.0057013 [-0.023622, 0.038151] | 1.0168 [1.0032, 1.0187] |

A native real FFT has no separate decode stage. The bank’s full-field output cost grows approximately in proportion to grid points. A fixed coefficient solve lowers the observed total exponent. The two jobs use different frame counts. All time comparisons stay within their own allocation.

<details>
<summary>All frozen matching configurations and physical checks</summary>

| Method | Time ms | Dense median | Dense worst | Dense above | Output median | Output worst | Output above | Slope | Rate gap | Mass drift | Energy drift | Norm drift | Flags | Outliers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear / 8 | 32.273 | 15.972% | 16.343% | 6 | 15.972% | 16.343% | 6 | -0.50953 | 6.1203e-05 | 0 | 0.00012694 | 0.011183 | 6 | 0 |
| fourth / 8 | 32.407 | 15.967% | 16.338% | 6 | 15.967% | 16.338% | 6 | -0.50947 | 2.7303e-06 | 0 | 0.00012693 | 0.011173 | 6 | 0 |
| linear / 16 | 32.532 | 15.968% | 16.339% | 6 | 15.968% | 16.339% | 6 | -0.50948 | 1.3361e-05 | 0 | 0.00012693 | 0.011175 | 6 | 0 |
| fourth / 16 | 32.733 | 15.967% | 16.338% | 6 | 15.967% | 16.338% | 6 | -0.50947 | 2.6066e-06 | 0 | 0.00012693 | 0.011173 | 6 | 0 |
| linear / 32 | 32.905 | 15.967% | 16.338% | 6 | 15.967% | 16.338% | 6 | -0.50947 | 1.4309e-06 | 0 | 0.00012693 | 0.011174 | 6 | 0 |
| fourth / 32 | 33.35 | 15.967% | 16.338% | 6 | 15.967% | 16.338% | 6 | -0.50947 | 2.5988e-06 | 0 | 0.00012693 | 0.011173 | 6 | 0 |
| linear / 48 | 33.421 | 15.967% | 16.338% | 6 | 15.967% | 16.338% | 6 | -0.50947 | 8.5504e-07 | 0 | 0.00012693 | 0.011173 | 6 | 0 |
| fourth / 48 | 33.81 | 15.967% | 16.338% | 6 | 15.967% | 16.338% | 6 | -0.50947 | 2.5984e-06 | 0 | 0.00012693 | 0.011173 | 6 | 0 |
| Bank 24 | 53.829 | 0.22106% | 0.23248% | 0 | 0.22106% | 0.23248% | 0 | -0.50943 | 4.5946e-05 | 2.9707e-08 | 3.5678e-08 | 7.4844e-07 | 0 | 0 |
| Bank 16 | 54.211 | 0.22103% | 0.23245% | 0 | 0.22103% | 0.23245% | 0 | -0.50937 | 0.0001031 | 3.1492e-08 | 5.736e-08 | 3.4515e-07 | 0 | 0 |
| Bank 8 | 54.387 | 0.22122% | 0.23256% | 0 | 0.22122% | 0.23256% | 0 | -0.50962 | 0.00080238 | 3.1039e-08 | 7.2826e-07 | 2.5494e-06 | 0 | 0 |
| Bank 12 | 55.165 | 0.22102% | 0.23244% | 0 | 0.22102% | 0.23244% | 0 | -0.50945 | 3.5994e-05 | 3.1353e-08 | 6.7332e-08 | 4.1074e-07 | 0 | 0 |
| real 64×128 / 8 | 271.53 | 0.76853% | 0.80492% | 0 | 0.76853% | 0.80492% | 0 | -0.50953 | 6.203e-05 | 1.7764e-15 | 1.3307e-07 | 1.7508e-13 | 0 | 0 |
| fft 48×80 / 48 | 319.8 | 41.041% | 42.088% | 6 | 23.551% | 24.172% | 6 | -0.51003 | 0.00056536 | 2.2891e-06 | 3.6761e-06 | 0.0013985 | 6 | 0 |
| fft 40×96 / 48 | 329.37 | 11.189% | 11.425% | 6 | 11.189% | 11.425% | 6 | -0.50956 | 9.1594e-05 | 4.1021e-09 | 5.2551e-07 | 5.9183e-05 | 0 | 0 |
| real 72×128 / 8 | 332.72 | 0.74291% | 0.77793% | 0 | 0.74291% | 0.77793% | 0 | -0.50953 | 6.203e-05 | 1.7764e-15 | 1.3307e-07 | 1.4094e-08 | 0 | 0 |
| fft 64×64 / 48 | 342.8 | 173.68% | 178.13% | 6 | 96.515% | 99.398% | 6 | -0.51217 | 0.0027034 | 0.00040455 | 0.00039708 | 0.018591 | 6 | 0 |
| real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 0 | 0.068807% | 0.072063% | 0 | -0.50953 | 6.203e-05 | 6.6613e-15 | 1.3307e-07 | 3.2779e-10 | 0 | 0 |
| real 80×120 / 8 | 406.39 | 0.38378% | 0.39353% | 0 | 0.22378% | 0.22982% | 0 | -0.50953 | 6.477e-05 | 3.3973e-14 | 1.6123e-07 | 1.5501e-07 | 0 | 0 |
| fft 48×96 / 48 | 437.49 | 10.306% | 10.518% | 6 | 10.306% | 10.518% | 6 | -0.50956 | 9.1969e-05 | 4.1021e-09 | 5.2588e-07 | 5.917e-05 | 0 | 0 |
| fft 80×112 / 8 | 459.06 | 1.0672% | 1.0944% | 6 | 0.61% | 0.62712% | 0 | -0.50954 | 7.2976e-05 | 2.3179e-12 | 2.271e-07 | 1.3899e-06 | 0 | 0 |
| real 96×120 / 8 | 560.05 | 0.38378% | 0.39353% | 0 | 0.22375% | 0.2298% | 0 | -0.50953 | 6.477e-05 | 3.7303e-14 | 1.6123e-07 | 1.5501e-07 | 0 | 0 |
| real 96×128 / 8 | 577.06 | 0.065297% | 0.068183% | 0 | 0.065297% | 0.068183% | 0 | -0.50953 | 6.203e-05 | 3.6637e-15 | 1.3307e-07 | 2.1413e-11 | 0 | 0 |
| real 80×128 / 16 | 580.55 | 0.053988% | 0.057789% | 0 | 0.053988% | 0.057789% | 0 | -0.50948 | 1.4174e-05 | 6.6613e-15 | 4.6081e-08 | 3.2709e-10 | 0 | 0 |
| real 112×128 / 8 | 594.76 | 0.044082% | 0.044607% | 0 | 0.044082% | 0.044607% | 0 | -0.50953 | 6.203e-05 | 1.1102e-15 | 1.3307e-07 | 4.4409e-16 | 0 | 0 |
| fft 80×112 / 16 | 652.81 | 1.0671% | 1.0943% | 6 | 0.60874% | 0.62588% | 0 | -0.50949 | 2.5118e-05 | 2.3179e-12 | 1.3999e-07 | 1.3899e-06 | 0 | 0 |
| fft 96×120 / 8 | 707.04 | 0.38378% | 0.39353% | 0 | 0.22375% | 0.2298% | 0 | -0.50953 | 6.477e-05 | 3.7526e-14 | 1.6123e-07 | 1.5501e-07 | 0 | 0 |
| fft 64×96 / 48 | 713.28 | 7.4725% | 7.6633% | 6 | 4.2193% | 4.3402% | 6 | -0.50956 | 9.3481e-05 | 4.1021e-09 | 5.2415e-07 | 5.9183e-05 | 0 | 0 |
| fft 96×128 / 8 | 744.07 | 0.065297% | 0.068183% | 0 | 0.065297% | 0.068183% | 0 | -0.50953 | 6.203e-05 | 3.1086e-15 | 1.3307e-07 | 2.1413e-11 | 0 | 0 |
| real 96×128 / 16 | 849.07 | 0.049437% | 0.05287% | 0 | 0.049437% | 0.05287% | 0 | -0.50948 | 1.4174e-05 | 4.5519e-15 | 4.6081e-08 | 2.1372e-11 | 0 | 0 |
| fft 112×128 / 8 | 864.86 | 0.044082% | 0.044607% | 0 | 0.044082% | 0.044607% | 0 | -0.50953 | 6.203e-05 | 7.7716e-16 | 1.3307e-07 | 2.2204e-16 | 0 | 0 |
| real 112×128 / 16 | 940.79 | 0.010071% | 0.010191% | 0 | 0.010071% | 0.010191% | 0 | -0.50948 | 1.4174e-05 | 1.9984e-15 | 4.6081e-08 | 4.4409e-16 | 0 | 0 |
| real 80×128 / 32 | 941.04 | 0.053068% | 0.056914% | 0 | 0.053068% | 0.056914% | 0 | -0.50947 | 2.2144e-06 | 6.3283e-15 | 2.4354e-08 | 3.2692e-10 | 0 | 0 |
| fft 96×120 / 16 | 1034.4 | 0.38336% | 0.39311% | 0 | 0.2203% | 0.2264% | 0 | -0.50949 | 1.6913e-05 | 3.7526e-14 | 7.4201e-08 | 1.5501e-07 | 0 | 0 |
| fd 96×120 / 16 | 1036.1 | 16.704% | 16.733% | 6 | 16.704% | 16.733% | 6 | -0.4268 | 0.084496 | 3.7526e-14 | 1.2724e-05 | 1.5501e-07 | 6 | 0 |
| fft 96×128 / 16 | 1115.1 | 0.049437% | 0.05287% | 0 | 0.049437% | 0.05287% | 0 | -0.50948 | 1.4174e-05 | 3.5527e-15 | 4.6081e-08 | 2.1371e-11 | 0 | 0 |
| fd 112×128 / 16 | 1360.6 | 14.867% | 14.893% | 6 | 14.867% | 14.893% | 6 | -0.44749 | 0.063354 | 1.4433e-15 | 9.5922e-06 | 6.6613e-16 | 6 | 0 |
| fft 112×128 / 16 | 1361.5 | 0.010071% | 0.010191% | 0 | 0.010071% | 0.010191% | 0 | -0.50948 | 1.4174e-05 | 1.5543e-15 | 4.6081e-08 | 6.6613e-16 | 0 | 0 |
| real 96×128 / 32 | 1393.5 | 0.04843% | 0.051911% | 0 | 0.04843% | 0.051911% | 0 | -0.50947 | 2.2144e-06 | 6.2172e-15 | 2.4354e-08 | 2.1361e-11 | 0 | 0 |
| fft 80×112 / 48 | 1429 | 1.0671% | 1.0942% | 6 | 0.60867% | 0.62581% | 0 | -0.50948 | 1.0967e-05 | 2.3177e-12 | 1.142e-07 | 1.3899e-06 | 0 | 0 |
| real 112×128 / 32 | 1629.5 | 0.0015734% | 0.0015921% | 0 | 0.0015734% | 0.0015921% | 0 | -0.50947 | 2.2144e-06 | 3.8858e-15 | 2.4354e-08 | 4.4409e-16 | 0 | 0 |
| real 112×128 / 48 | 2318.9 | 3.8896e-12% | 4.0415e-12% | 0 | 3.8896e-12% | 4.0415e-12% | 0 | -0.50947 | 4.3632e-14 | 5.5511e-15 | 2.0332e-08 | 4.4409e-16 | 0 | 0 |
| fft 96×120 / 48 | 2338.5 | 0.38333% | 0.39309% | 0 | 0.22011% | 0.22621% | 0 | -0.50947 | 2.7461e-06 | 3.7303e-14 | 4.844e-08 | 1.5501e-07 | 0 | 0 |
| fft 112×128 / 32 | 2352 | 0.0015734% | 0.0015921% | 0 | 0.0015734% | 0.0015921% | 0 | -0.50947 | 2.2144e-06 | 2.6645e-15 | 2.4354e-08 | 1.1102e-15 | 0 | 0 |
| fft 112×120 / 48 | 3042 | 0.38333% | 0.39309% | 0 | 0.21998% | 0.2261% | 0 | -0.50947 | 2.7461e-06 | 3.9524e-14 | 4.844e-08 | 1.5501e-07 | 0 | 0 |
| fft 112×128 / 48 | 3343.5 | 0% | 0% | 0 | 0% | 0% | 0 | -0.50947 | 2.8866e-15 | 3.9968e-15 | 2.0332e-08 | 1.5543e-15 | 0 | 0 |

</details>

### V2-A3 · POST-DATA check of the classical background treatment

The registered nonlinear methods carried the full distribution to the output lattice. The bank added the analytic equilibrium $F$ at the output points. The additional solver evolves $g=f-F$ and retains nonlinear feedback from the field generated by $g$. Each electric kick shifts $g$ spectrally and adds the analytic difference $F(w+hE)-F(w)$. The final spatial transform is shared with the drift. Both axes of each enlarged coordinate pair use FFT zero padding with split Nyquist modes. The timer includes inverse transforms, interpolation and adding $F$ on the output grid.

The A100 validation job 8475870 preceded timing. On 128×144, the largest relative difference from full-distribution evolution was 0.0025784%. Both methods passed the physics checks. The independent interpolation comparison used 80×112 to 112×128.

| Pilot | Fine discrepancy | Padding gap | Full slope | Delta slope | Slope gap | Delta mass drift | Delta energy drift | Delta norm drift |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0025664% | 1.2056e-14 | -0.50274 | -0.50274 | 8.9314e-08 | 2.1316e-14 | 1.2168e-07 | 7.1611e-11 |
| 1 | 0.0025784% | 1.2055e-14 | -0.5009 | -0.5009 | 8.9982e-08 | 2.1316e-14 | 1.0832e-07 | 6.4855e-11 |

We retimed all 46 original configurations and 35 new candidates on one NVIDIA A100 80GB PCIe in job 8475893. The same cases, weights, output grid, score windows, repetition protocol and 2,000 paired resamples apply. We had already seen these cases. The comparison is a sensitivity analysis. No timing from the registered allocation enters these ratios.

Within this job, restricting the menu to the original methods gave real 80×128 / 8 at 401.37 ms and a dense joint ratio of 7.382× [7.331×, 7.445×]. The cheapest qualifying perturbation method was delta 80×128 / 8 at 401.5 ms, with a ratio of 7.385× [7.336×, 7.455×].

The amended joint match clears both error thresholds by more than the largest observed refinement diagnostic (0.1144%).

| Window | Menu | Rule | Fastest match | Time ms | Median | Worst | Ratio and CI | Misses |
|---|---|---|---|---|---|---|---|---|
| dense | inclusive | median | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | inclusive | worst | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | inclusive | joint | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | nonlinear | median | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | nonlinear | worst | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | nonlinear | joint | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | original | median | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | original | worst | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | original | joint | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| dense | delta | median | delta 80×128 / 8 | 401.5 | 0.074797% | 0.077777% | 7.385× [7.336×, 7.455×] | 0 |
| dense | delta | worst | delta 80×128 / 8 | 401.5 | 0.074797% | 0.077777% | 7.385× [7.336×, 7.455×] | 0 |
| dense | delta | joint | delta 80×128 / 8 | 401.5 | 0.074797% | 0.077777% | 7.385× [7.336×, 7.455×] | 0 |
| output | inclusive | median | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | inclusive | worst | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | inclusive | joint | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | nonlinear | median | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | nonlinear | worst | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | nonlinear | joint | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | original | median | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | original | worst | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | original | joint | real 80×128 / 8 | 401.37 | 0.068807% | 0.072063% | 7.382× [7.331×, 7.445×] | 0 |
| output | delta | median | delta 80×128 / 8 | 401.5 | 0.074797% | 0.077777% | 7.385× [7.336×, 7.455×] | 0 |
| output | delta | worst | delta 80×128 / 8 | 401.5 | 0.074797% | 0.077777% | 7.385× [7.336×, 7.455×] | 0 |
| output | delta | joint | delta 80×128 / 8 | 401.5 | 0.074797% | 0.077777% | 7.385× [7.336×, 7.455×] | 0 |


The fastest method can change across case resamples. The counts below use the expanded menu and include reselection in each draw. They measure sensitivity to the cases, with the recorded timings fixed. Small time differences alone give weak evidence of a general ordering.

| Dense joint winner | Draws | Share of matched draws |
|---|---|---|
| real 80×128 / 8 | 1237 | 61.85% |
| delta 80×128 / 8 | 763 | 38.15% |

For Bank 16, inclusive admits the entire expanded menu. Nonlinear drops the linearized entries. Original restricts selection to the retimed registered configurations. Delta restricts it to the new perturbation method. Every ratio uses the same retimed bank. The uncertainty intervals condition on the tested methods and observed cases.

| Method | Total ms | Encode ms | Solve ms | Decode ms | Median slope | Rate gap | Mass drift | Energy drift | Norm drift | Flags |
|---|---|---|---|---|---|---|---|---|---|---|
| Bank 16 | 54.368 | 0.081161 | 8.3879 | 45.957 | -0.50937 | 0.0001031 | 3.1492e-08 | 5.736e-08 | 3.4515e-07 | 0 |
| real 80×128 / 8 | 401.37 | 12.982 | 296.66 | 91.588 | -0.50953 | 6.203e-05 | 6.6613e-15 | 1.3307e-07 | 3.2779e-10 | 0 |
| delta 80×128 / 8 | 401.5 | 13.006 | 216.07 | 172.55 | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 7.2952e-09 | 0 |

#### How much of the error came from the background?

The background column measures $\|I F_{\rm coarse}-F_{\rm output}\|_2/\|g(0)\|_2$, taking the median across the same initial conditions. The other columns are measured trajectory errors or times from the new job. The background term alone is diagnostic. It cannot be subtracted from the full error norm. The two methods also differ in their velocity kick and interpolation cost.

| Full method | Background only | Full ms | Full median | Full worst | Delta method | Delta ms | Delta median | Delta worst |
|---|---|---|---|---|---|---|---|---|
| fft 80×112 / 8 | 1.1582% | 458.36 | 1.0672% | 1.0944% | delta 80×112 / 8 | 454.54 | 0.2655% | 0.26581% |
| real 80×120 / 8 | 0.41589% | 405.44 | 0.38378% | 0.39353% | delta 80×120 / 8 | 496.08 | 0.12083% | 0.1225% |
| real 80×128 / 8 | 0% | 401.37 | 0.068807% | 0.072063% | delta 80×128 / 8 | 401.5 | 0.074797% | 0.077777% |

The smallest velocity side in a qualifying delta configuration was 116. At that side delta 80×116 / 8 took 526.84 ms including 314.06 ms to reconstruct the output. This grid limit applies only to the tested delta configurations under the dense joint rule.

#### Why the smaller velocity grid was slower

**Measured.** At $N_x=80$, reducing $N_v$ from 128 to 120 cut the perturbation solve from 216.07 to 191.72 ms. Decode time rose from 172.55 to 292.77 ms. The complete trajectory took 496.08 ms on the smaller grid. The [decoder](v2/delta.py) pads velocity after spatial interpolation, so it processes the full $112^2$ spatial grid and performs two transposes and one concatenation per frame.

**Coordinator estimates · unmeasured.** The coordinator attributes roughly 140–180 ms of extra time per trajectory to velocity interpolation, about 4× the cost they consider necessary. Reducing that stage to 20–40 ms would make 80×120 the projected best perturbation grid at about 375–395 ms, giving a bank speedup of roughly 6.9–7.3×. The coordinator projects about 300 ms (5.5×) only if all leading-axis FFTs reach the memory-bandwidth limit. That optimization would benefit the full-distribution solver equally. These scenarios are excluded from the measured ratios and bootstrap intervals.

The stage boundary moves with the implementation. The full solver finishes drift in the solve stage. Delta passes the spatial spectrum to its decoder, which finishes that drift while interpolating. The total includes all work in both cases.

<details>
<summary>Post-data matches across bank widths and every added solver</summary>

| Window | Method | Median joint limit | Worst joint limit | Winner | Joint ratio and CI | Misses |
|---|---|---|---|---|---|---|
| dense | Bank 8 | 0.22122% | 0.23256% | real 80×128 / 8 | 7.408× [7.333×, 7.498×] | 0 |
| dense | Bank 12 | 0.22102% | 0.23244% | real 80×128 / 8 | 7.431× [7.388×, 7.502×] | 0 |
| dense | Bank 16 | 0.22103% | 0.23245% | real 80×128 / 8 | 7.382× [7.331×, 7.445×] | 0 |
| dense | Bank 24 | 0.22106% | 0.23248% | real 80×128 / 8 | 7.531× [7.485×, 7.541×] | 0 |
| output | Bank 8 | 0.22122% | 0.23256% | real 80×128 / 8 | 7.408× [7.333×, 7.498×] | 0 |
| output | Bank 12 | 0.22102% | 0.23244% | real 80×128 / 8 | 7.431× [7.388×, 7.502×] | 0 |
| output | Bank 16 | 0.22103% | 0.23245% | real 80×128 / 8 | 7.382× [7.331×, 7.445×] | 0 |
| output | Bank 24 | 0.22106% | 0.23248% | real 80×128 / 8 | 7.531× [7.485×, 7.541×] | 0 |


| Method | Time ms | Dense median | Dense worst | Output median | Output worst | Slope | Rate gap | Mass drift | Energy drift | Norm drift | Flags | Outliers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| delta 64×128 / 8 | 312.79 | 0.76908% | 0.80544% | 0.76908% | 0.80544% | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 6.9678e-09 | 0 | 0 |
| delta 80×80 / 8 | 314.31 | 6.8628% | 6.8697% | 6.8628% | 6.8697% | -0.50952 | 5.0621e-05 | 9.3764e-08 | 3.1686e-07 | 0.00010805 | 5 | 0 |
| delta 80×88 / 8 | 330.96 | 3.3566% | 3.3598% | 3.3566% | 3.3598% | -0.50953 | 5.8129e-05 | 5.5429e-09 | 2.8374e-07 | 3.0141e-05 | 0 | 0 |
| delta 72×128 / 8 | 353.23 | 0.74348% | 0.77847% | 0.74348% | 0.77847% | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 2.1061e-08 | 0 | 0 |
| delta 80×96 / 8 | 380.77 | 1.5252% | 1.5266% | 1.5252% | 1.5266% | -0.50953 | 5.9717e-05 | 2.4175e-10 | 2.0944e-07 | 7.0736e-06 | 0 | 0 |
| delta 80×100 / 8 | 384.56 | 1.0016% | 1.0024% | 1.0016% | 1.0024% | -0.50953 | 6.1578e-05 | 4.5057e-11 | 4.9127e-08 | 3.2182e-06 | 0 | 0 |
| delta 76×128 / 8 | 399.65 | 0.31382% | 0.32898% | 0.31382% | 0.32898% | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 8.9682e-08 | 0 | 0 |
| delta 80×128 / 8 | 401.5 | 0.074797% | 0.077777% | 0.074797% | 0.077777% | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 7.2952e-09 | 0 | 0 |
| delta 78×128 / 8 | 416.07 | 0.11509% | 0.12047% | 0.11509% | 0.12047% | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 1.5377e-08 | 0 | 0 |
| delta 72×112 / 8 | 416.61 | 0.78574% | 0.81872% | 0.78574% | 0.81872% | -0.50953 | 6.0653e-05 | 1.3223e-13 | 1.3729e-07 | 2.5221e-07 | 0 | 0 |
| delta 84×128 / 8 | 423.65 | 0.072269% | 0.074968% | 0.072269% | 0.074968% | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 6.9684e-09 | 0 | 0 |
| delta 80×108 / 8 | 425.95 | 0.41442% | 0.41486% | 0.41442% | 0.41486% | -0.50953 | 6.1149e-05 | 1.2554e-12 | 8.4075e-08 | 5.899e-07 | 0 | 0 |
| delta 80×104 / 8 | 450.03 | 0.6477% | 0.64828% | 0.6477% | 0.64828% | -0.50953 | 6.0364e-05 | 7.7982e-12 | 1.6249e-07 | 1.4055e-06 | 0 | 0 |
| delta 76×112 / 8 | 453 | 0.40417% | 0.41567% | 0.40417% | 0.41567% | -0.50953 | 6.0653e-05 | 1.3223e-13 | 1.3729e-07 | 3.2078e-07 | 0 | 0 |
| delta 72×120 / 8 | 453.01 | 0.74948% | 0.78417% | 0.74948% | 0.78417% | -0.50953 | 6.0773e-05 | 3.4195e-14 | 1.2502e-07 | 4.9983e-08 | 0 | 0 |
| delta 80×112 / 8 | 454.54 | 0.2655% | 0.26581% | 0.2655% | 0.26581% | -0.50953 | 6.0653e-05 | 1.3234e-13 | 1.3729e-07 | 2.3846e-07 | 0 | 0 |
| delta 78×112 / 8 | 465.67 | 0.27954% | 0.28125% | 0.27954% | 0.28125% | -0.50953 | 6.0653e-05 | 1.3234e-13 | 1.3729e-07 | 2.4653e-07 | 0 | 0 |
| delta 84×112 / 8 | 471.76 | 0.2648% | 0.26506% | 0.2648% | 0.26506% | -0.50953 | 6.0653e-05 | 1.3223e-13 | 1.3729e-07 | 2.3813e-07 | 0 | 0 |
| delta 76×120 / 8 | 494.45 | 0.32785% | 0.34231% | 0.32785% | 0.34231% | -0.50953 | 6.0773e-05 | 3.4195e-14 | 1.2502e-07 | 1.186e-07 | 0 | 0 |
| delta 80×120 / 8 | 496.08 | 0.12083% | 0.1225% | 0.12083% | 0.1225% | -0.50953 | 6.0773e-05 | 3.4195e-14 | 1.2502e-07 | 3.6218e-08 | 0 | 0 |
| delta 78×120 / 8 | 508.4 | 0.14917% | 0.1532% | 0.14917% | 0.1532% | -0.50953 | 6.0773e-05 | 3.4195e-14 | 1.2502e-07 | 4.4299e-08 | 0 | 0 |
| delta 84×120 / 8 | 514.41 | 0.11928% | 0.12074% | 0.11928% | 0.12074% | -0.50953 | 6.0773e-05 | 3.4195e-14 | 1.2502e-07 | 3.5891e-08 | 0 | 0 |
| delta 96×128 / 8 | 523.17 | 0.071582% | 0.074196% | 0.071582% | 0.074196% | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 6.9888e-09 | 0 | 0 |
| delta 80×116 / 8 | 526.84 | 0.17398% | 0.17494% | 0.17398% | 0.17494% | -0.50953 | 6.0961e-05 | 4.3743e-14 | 1.0186e-07 | 9.3432e-08 | 0 | 0 |
| delta 96×112 / 8 | 548.94 | 0.26462% | 0.26487% | 0.26462% | 0.26487% | -0.50953 | 6.0653e-05 | 1.3223e-13 | 1.3729e-07 | 2.3815e-07 | 0 | 0 |
| delta 80×128 / 16 | 580.96 | 0.061452% | 0.064784% | 0.061452% | 0.064784% | -0.50948 | 1.2971e-05 | 4.6629e-15 | 3.2988e-08 | 6.6947e-09 | 0 | 0 |
| delta 80×124 / 8 | 589.19 | 0.091343% | 0.09371% | 0.091343% | 0.09371% | -0.50953 | 6.0885e-05 | 1.5321e-14 | 1.1015e-07 | 1.4779e-08 | 0 | 0 |
| delta 96×120 / 8 | 603.51 | 0.11887% | 0.12026% | 0.11887% | 0.12026% | -0.50953 | 6.0773e-05 | 3.4195e-14 | 1.2502e-07 | 3.5912e-08 | 0 | 0 |
| delta 112×128 / 8 | 614.11 | 0.052924% | 0.053366% | 0.052924% | 0.053366% | -0.50953 | 6.082e-05 | 2.4425e-15 | 1.1953e-07 | 6.9674e-09 | 0 | 0 |
| delta 96×128 / 16 | 795.11 | 0.057494% | 0.060437% | 0.057494% | 0.060437% | -0.50948 | 1.2971e-05 | 4.6629e-15 | 3.2988e-08 | 6.389e-09 | 0 | 0 |
| delta 80×128 / 32 | 940.03 | 0.060647% | 0.064005% | 0.060647% | 0.064005% | -0.50947 | 1.0171e-06 | 9.3259e-15 | 1.149e-08 | 6.3894e-09 | 0 | 0 |
| delta 112×128 / 16 | 960.33 | 0.031011% | 0.031071% | 0.031011% | 0.031071% | -0.50948 | 1.2971e-05 | 4.6629e-15 | 3.2988e-08 | 6.3677e-09 | 0 | 0 |
| delta 96×128 / 32 | 1341.1 | 0.056633% | 0.059601% | 0.056633% | 0.059601% | -0.50947 | 1.0171e-06 | 9.3259e-15 | 1.149e-08 | 6.0839e-09 | 0 | 0 |
| delta 112×128 / 32 | 1651.5 | 0.029389% | 0.029423% | 0.029389% | 0.029423% | -0.50947 | 1.0171e-06 | 9.3259e-15 | 1.149e-08 | 6.0625e-09 | 0 | 0 |
| delta 112×128 / 48 | 2344.3 | 0.029347% | 0.029382% | 0.029347% | 0.029382% | -0.50947 | 1.1986e-06 | 1.3989e-14 | 7.5442e-09 | 5.9601e-09 | 0 | 0 |

</details>

Independent replay reproduced 192,096 paired selections including resamples. [All post-data fits](v2/checks/a3fits.json) · [Validation](v2/checks/validate.json) · [Timing checks](v2/checks/a3.json) · [Coordinator V2 check](coordination/verify-v2/) · [Coordinator A3 check](coordination/verify-a3/) · [Coordinator estimates](coordination/a3-estimates.json).

### Verification, amendments and accounting

Independent V2 replay reproduced 2,957 comparisons, rejected all 888 case swaps and 888 time shifts, and reproduced 288,144 selections and 14,007 slope calculations including resamples. The largest scaled discrepancy was 1.3722e-13.

Independent code rebuilt network values and linearized fields, interpolated them separately and checked direct physical samples. Orthogonal projection and the remaining reference norm allow full-field scoring without keeping each dense array. Spatial block reductions check every measured score. Full-order controls also check signed density to detect wrong pairings even for a reference copy with zero error.

| Panel | Comparisons | Largest gap | Swaps rejected | Shifts rejected |
|---|---|---|---|---|
| [pilot](v2/checks/pilot.json) | 58 | 3.9384e-16 | 52 | 52 |
| [train](v2/checks/train.json) | 38 | 1.3722e-13 | 16 | 16 |
| [ref](v2/checks/ref.json) | 30 | 3.9384e-16 | 12 | 12 |
| [scale](v2/checks/scale.json) | 165 | 1.1768e-14 | 30 | 30 |
| [match](v2/checks/match.json) | 1014 | 1.1768e-14 | 282 | 282 |
| [validate](v2/checks/validate.json) | 8 | 4.4409e-16 | 4 | 4 |
| [a3](v2/checks/a3.json) | 1644 | 1.1768e-14 | 492 | 492 |

V2-A1 excluded job 8475180 in full after GPU memory allocation failures. Job 8475227 repeated the entire menu after moving the scoring reference off device during timing and changing the allocator settings. V2-A2 corrected the offline checker. Direct downsampling had discarded high frequencies, so the checker now upsamples to a common lattice and takes the requested nodes. The original Gram check failed and the corrected replay passed at the original tolerance. A1 and A2 left the solver menu, cohort, target and match rule intact. A3 expands the menu after data review.

The following [partial log values](v2/checks/rejected.json) are **invalid and excluded**. The stopped job never produced a complete result or a matched ratio. No timings were pooled with its replacement.

| Job | Case | Invalid partial method | Invalid printed ms | Invalid printed peak |
|---|---|---|---|---|
| 8475180 | 0 | fft 80×112 / 48 | 1420.2 | 1.0829% |
| 8475180 | 0 | Bank 24 | 54.32 | 0.21863% |
| 8475180 | 0 | real 112×128 / 16 | 937.97 | 0.0099489% |
| 8475180 | 0 | real 112×128 / 48 | 2315.1 | 3.9204e-12% |

V2 used 13 Tufts jobs and 7,269 GPU-seconds (2.0192 GPU-hours), including the excluded attempt. V2-A3 used 4,098 GPU-seconds (1.1383 GPU-hours) of that total. Across both studies the lane used 23 jobs and 3.2739 GPU-hours.

All V2 jobs used the Tufts gpu partition, JAX backend gpu, float64 and highest matmul precision. The original configuration, source, seed records, repetition arrays, logs and checksums are in the linked folders. The rejected attempt has no final JSON. The velocity network uses the next seed after the spatial network. The following seeds apply throughout V2.

pilot 2026121850, train 2026121851, test 2026121852, net 2026121853, shuffle 2026121854, bootstrap 20261211.

| Panel | Job | GPU | Seconds | Commit |
|---|---|---|---|---|
| [pilot](v2/runs/v2p/output/result.json) | 8475129 | NVIDIA A100 80GB PCIe | 150 | 31524c599aaa |
| [train](v2/runs/v2t/output/result.json) | 8475154 | NVIDIA A100 80GB PCIe | 91 | 36cade009322 |
| [match excluded](v2/runs/v2m/) | 8475180 | NVIDIA A100 80GB PCIe | 113 | 85316b56e46e |
| [scale](v2/runs/v2s/output/result.json) | 8475181 | NVIDIA A100 80GB PCIe | 221 | 85316b56e46e |
| [ref0](v2/runs/v2r0/output/result.json) | 8475182 | NVIDIA A100 80GB PCIe | 40 | 85316b56e46e |
| [ref1](v2/runs/v2r1/output/result.json) | 8475183 | NVIDIA A100 80GB PCIe | 37 | 85316b56e46e |
| [ref2](v2/runs/v2r2/output/result.json) | 8475184 | NVIDIA A100 80GB PCIe | 32 | 85316b56e46e |
| [ref3](v2/runs/v2r3/output/result.json) | 8475185 | NVIDIA A100 80GB PCIe | 32 | 85316b56e46e |
| [ref4](v2/runs/v2r4/output/result.json) | 8475186 | NVIDIA A100 80GB PCIe | 32 | 85316b56e46e |
| [ref5](v2/runs/v2r5/output/result.json) | 8475187 | NVIDIA H200 | 42 | 85316b56e46e |
| [match](v2/runs/v2ma/output/result.json) | 8475227 | NVIDIA A100 80GB PCIe | 2381 | 299d4c60962b |
| [validate](v2/runs/a3val/output/result.json) | 8475870 | NVIDIA A100 80GB PCIe | 46 | 75cfb02e918a |
| [a3](v2/runs/a3time/output/result.json) | 8475893 | NVIDIA A100 80GB PCIe | 4052 | 74ff27ea6175 |

[Complete paired fits and selection frequencies](v2/checks/fits.json) · [Independent bootstrap replay](v2/checks/replay.json) · [Checkpoint](v2/runs/v2t/output/weights.npz)

## V1 · Effectively linear Landau waves

These results are final for the [registered Landau wave packet](DESIGN.md), one frozen bank and 6 held-out cases. The primary comparison uses all 24 evolved frames and requires the classical solver to match both median and worst error.

**No bank width beat the strongest eligible classical method** at either sampling frequency. Against nonlinear uniform grids alone, the bank was 25.11–30.11 times as fast at matched dense-time accuracy. A linearized solver exploited the small set of excited waves and won the full comparison.

**Direct off-lattice decoding failed at 3 of 5 scaling sizes.** At sides 72, 80, 112, median errors were 2.1806%, 2.2015%, 2.2199%, respectively. The untimed A1 interpolation kept median errors at or below 0.23817%. The matched comparison uses the training velocity nodes.

**This regime is effectively linear.** A linearized solution matched the nonlinear reference to 0.0078306% median dense-time error. V1 exercises the larger-grid part of the brief and does not test the harder nonlinear regime. The 25.11× gain over uniform grids relies on prior knowledge of the sparse spectrum. The bank hard-codes the same 4 input wave vectors exploited by the linearized solver.

At width 64, the bank took **126.7 ms** for the full trajectory. Dense-time peak error was **0.23941% median and 0.24285% worst**. The bank met the 1% target in 6 of 6 cases and passed the physics checks in 6 of 6.

The fastest classical match was the **fourth-order linearized solver** with 144 steps. It took 34.243 ms and reached 0.088683% median and 0.092202% worst error. Classical time divided by bank time was **0.2703× [0.2662×, 0.2723×]**. The classical solver was 3.70 times as fast as the bank.

The fastest uniform-grid match was the **nonlinear spectral solver on 64×88** with 288 steps. It took 3180.8 ms and reached 0.18856% median and 0.191% worst error. Classical time divided by bank time was **25.11× [24.53×, 25.39×]**. The bank was faster.

A large uniform Fourier grid and a small number of excited waves can occur together. The linearized solvers use that sparsity and neglect nonlinear coupling. Their eligibility is measured against the same nonlinear reference. This experiment does not cover strong wave coupling, two-stream saturation or other initial spectra.

### Which grids are necessary?

We solve $\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0$ with $E=-\nabla_x\phi$ and $-\Delta_x\phi=1-\int f\,dv$. The neutralizing background is fixed. The initial Maxwellian $F$ carries oblique cosine waves in the two periodic spatial coordinates. Velocity translations are periodic on the truncated box. The [design](DESIGN.md) gives the waves, parameter draws and all settings.

The score at each time is $\|\widehat f-f_{\rm ref}\|_2/\|f_{\rm ref}-F\|_2$ over the entire requested grid. Each case contributes its largest sampled error. A grid label $X$×$V$ means $X^2 V^2$ values, with the first side for each spatial axis and the second for each velocity axis.

The first passing sampled pilot grid was 64×80, or 26,214,400 points. Peak perturbation errors were 0.37029% and 0.26181%. Every uniform tensor Fourier grid below $64^4$ points misses a measured spatial or velocity band. This Fourier bound is relative to the finite reference. Sparse wave representations are outside the bound.

| Pilot grid | Points | Case A peak | Case B peak |
|---|---|---|---|
| 48×64 | 9,437,184 | 187.01% | 188.49% |
| 64×64 | 16,777,216 | 138.73% | 138.2% |
| 64×72 | 21,233,664 | 43.559% | 37.864% |
| 64×80 | 26,214,400 | 0.37029% | 0.26181% |
| 64×88 | 31,719,424 | 0.0076074% | 0.0091152% |
| 64×96 | 37,748,736 | 0.0071352% | 0.0088501% |
| 72×96 | 47,775,744 | 0.0077965% | 0.0097074% |

The pilot qualification applied to the pilot cohort. At the largest step count timed on that grid (fft 64×80 / 576), the held-out worst error was 1.5442%. This is a different step count from the qualification solve.

The 80×96 reference used 1152 spectral Strang steps through $T=36$. The fine check evaluated its Fourier interpolant on 128×112. The time estimate divides the step-halving gap by three under second-order convergence. The table reports the smallest final band norms and largest refinement discrepancies. These diagnostics do not bound velocity truncation.

| Cohort | Cases | Space band | Velocity band | Fine gap | Time estimate |
|---|---|---|---|---|---|
| Pilot | 2 | 50.069% | 63.161% | 0.0084261% | 0.012819% |
| Held out | 6 | 50.057% | 65.931% | 0.0099126% | 0.01269% |

### What the bank learns

Each of 8 separate training cases contributed 49 normalized snapshots. The shared velocity network has layer sizes 72 → 192 → 192 → 64. Products of its two velocity evaluations mix with spatial harmonics in a fitted output layer. Singular value decomposition orders the columns by training energy. The weak Galerkin equations advance coefficients with Crank–Nicolson. All widths use the same [checkpoint](runs/train/output/weights.npz).

```mermaid
flowchart LR
  A[Training fields] --> B[Learn velocity layers and ordered readout]
  B --> C[Freeze bank and select tests]
  C --> D[Assemble weak operators off mesh]
  D --> E[Project input and advance coefficients]
  E --> F[Decode dense fields]
  C --> F
  classDef trained fill:#d6ebff,stroke:#266297,color:#102e4d
  classDef frozen fill:#fff4d5,stroke:#976329,color:#573814
  classDef online fill:#d2f3df,stroke:#327055,color:#133c2c
  class A,B trained
  class C,D frozen
  class E,F online
```

The velocity objective went from 1.4161 to 1.9925e-11. The joint objective went from 7.0332e-11 to 1.3947e-11. They use different normalizations. The integration rule is a shifted, factorized tensor lattice. Its contractions are computed offline, including the projection of the unit-amplitude input. The product rule has more nominal points than the output mesh. Its tensor factors are integrated separately. These timings therefore test preassembled weak operators and do not establish an advantage for a learned sparse quadrature rule.

| Width | Velocity order $b$ | Tests $M$ | Coverage | Nodes $m$ | Condition |
|---|---|---|---|---|---|
| 32 | 256 | 3504 | 98.011% | 668,532,736 | 1.0304 |
| 48 | 256 | 3644 | 98% | 668,532,736 | 1.0364 |
| 64 | 256 | 6264 | 98.006% | 668,532,736 | 1.0204 |
| 64 | 320 | 6264 | 98.006% | 1,044,582,400 | 1.0203 |

At width 64, changing velocity order from 256 to 320 gave 0.0086518% median and 0.0088428% worst peak difference. This checks the integration rule at fixed weights and steps.

### Matched query times

Each call returns the same 24 physical fields at intervals of 1.5 through 36. The output subset takes every fourth frame. Both windows use the same timing. A match has no greater error under the indicated criterion. Joint matches satisfy both thresholds. The least median time wins, breaking ties by identifier. Brackets give 95% percentile intervals from 2,000 paired case resamples, seed 20261211. Each draw selects its own winner. Intervals condition on a match, these weights and these repetitions. The observed worst case is a sample maximum.

Warm timings use 3 synchronized repetitions per case after compilation and GPU burn-in. We take medians first across repetitions and then across cases. All candidates include input handling and the requested dense fields, including coarse-grid interpolation. Training, reusable tables, offline integration, transfers and scoring are excluded.

| Window | Width | Median peak [CI] | Worst peak [CI] | Above target | Bank ms [CI] |
|---|---|---|---|---|---|
| dense | Bank 32 | 0.21809% [0.21116%, 0.23175%] | 0.24323% [0.21953%, 0.24323%] | 0 | 105.72 [105.35, 106.97] |
| dense | Bank 48 | 0.22361% [0.22004%, 0.22557%] | 0.22584% [0.22451%, 0.22584%] | 0 | 105.63 [104.93, 107.59] |
| dense | Bank 64 | 0.23941% [0.23311%, 0.2425%] | 0.24285% [0.24097%, 0.24285%] | 0 | 126.7 [125.59, 129.65] |
| output | Bank 32 | 0.21809% [0.21116%, 0.23175%] | 0.24323% [0.21953%, 0.24323%] | 0 | 105.72 [105.35, 106.97] |
| output | Bank 48 | 0.22361% [0.22004%, 0.22557%] | 0.22584% [0.22451%, 0.22584%] | 0 | 105.63 [104.93, 107.59] |
| output | Bank 64 | 0.23941% [0.23311%, 0.2425%] | 0.24285% [0.24097%, 0.24285%] | 0 | 126.7 [125.59, 129.65] |

![Joint speed ratios by menu and window](joint.svg)

Each ratio is classical time divided by bank time. A lower interval endpoint above unity establishes a speedup for that menu. The inclusive menu is primary. Secondary comparisons are unadjusted for multiplicity. A dagger marks a qualifying error margin no larger than 0.022484%, the largest combined mesh and time diagnostic on an evaluation case. Such selections may be sensitive to the reference.

#### All classical methods


| Window | Bank | Match | Fastest eligible | Classical ms | Ratio [CI] | Misses |
|---|---|---|---|---|---|---|
| dense | Bank 32 | median | fourth / 144 | 34.243 | 0.3239× [0.3217×, 0.3245×] | 0 |
| dense | Bank 32 | worst | fourth / 144 | 34.243 | 0.3239× [0.3217×, 0.3245×] | 0 |
| dense | Bank 32 | joint | fourth / 144 | 34.243 | 0.3239× [0.3217×, 0.3245×] | 0 |
| dense | Bank 48 | median | fourth / 144 | 34.243 | 0.3242× [0.3208×, 0.3253×] | 0 |
| dense | Bank 48 | worst | fourth / 144 | 34.243 | 0.3242× [0.3208×, 0.3253×] | 0 |
| dense | Bank 48 | joint | fourth / 144 | 34.243 | 0.3242× [0.3208×, 0.3253×] | 0 |
| dense | Bank 64 | median | fourth / 144 | 34.243 | 0.2703× [0.2662×, 0.2723×] | 0 |
| dense | Bank 64 | worst | fourth / 144 | 34.243 | 0.2703× [0.2662×, 0.2723×] | 0 |
| dense | Bank 64 | joint | fourth / 144 | 34.243 | 0.2703× [0.2662×, 0.2723×] | 0 |
| output | Bank 32 | median | fourth / 144 | 34.243 | 0.3239× [0.3217×, 0.3245×] | 0 |
| output | Bank 32 | worst | fourth / 144 | 34.243 | 0.3239× [0.3217×, 0.3245×] | 0 |
| output | Bank 32 | joint | fourth / 144 | 34.243 | 0.3239× [0.3217×, 0.3245×] | 0 |
| output | Bank 48 | median | fourth / 144 | 34.243 | 0.3242× [0.3208×, 0.3253×] | 0 |
| output | Bank 48 | worst | fourth / 144 | 34.243 | 0.3242× [0.3208×, 0.3253×] | 0 |
| output | Bank 48 | joint | fourth / 144 | 34.243 | 0.3242× [0.3208×, 0.3253×] | 0 |
| output | Bank 64 | median | fourth / 144 | 34.243 | 0.2703× [0.2662×, 0.2723×] | 0 |
| output | Bank 64 | worst | fourth / 144 | 34.243 | 0.2703× [0.2662×, 0.2723×] | 0 |
| output | Bank 64 | joint | fourth / 144 | 34.243 | 0.2703× [0.2662×, 0.2723×] | 0 |

#### Nonlinear uniform grids only


| Window | Bank | Match | Fastest eligible | Classical ms | Ratio [CI] | Misses |
|---|---|---|---|---|---|---|
| dense | Bank 32 | median | fft 64×88 / 288 | 3180.8 | 30.09× [29.73×, 30.35×] | 0 |
| dense | Bank 32 | worst | fft 64×88 / 288 | 3180.8 | 30.09× [29.73×, 30.35×] | 0 |
| dense | Bank 32 | joint | fft 64×88 / 288 | 3180.8 | 30.09× [29.73×, 30.35×] | 0 |
| dense | Bank 48 | median | fft 64×88 / 288 | 3180.8 | 30.11× [29.56×, 30.4×] | 0 |
| dense | Bank 48 | worst | fft 64×88 / 288 | 3180.8 | 30.11× [29.56×, 30.4×] | 0 |
| dense | Bank 48 | joint | fft 64×88 / 288 | 3180.8 | 30.11× [29.56×, 30.4×] | 0 |
| dense | Bank 64 | median | fft 64×88 / 288 | 3180.8 | 25.11× [24.53×, 25.39×] | 0 |
| dense | Bank 64 | worst | fft 64×88 / 288 | 3180.8 | 25.11× [24.53×, 25.39×] | 0 |
| dense | Bank 64 | joint | fft 64×88 / 288 | 3180.8 | 25.11× [24.53×, 25.39×] | 0 |
| output | Bank 32 | median | fft 64×96 / 240 † | 3148.1 | 29.78× [29.42×, 30.16×] | 0 |
| output | Bank 32 | worst | fft 64×96 / 240 † | 3148.1 | 29.78× [29.42×, 30.24×] | 0 |
| output | Bank 32 | joint | fft 64×96 / 240 † | 3148.1 | 29.78× [29.42×, 30.24×] | 0 |
| output | Bank 48 | median | fft 64×96 / 240 † | 3148.1 | 29.8× [29.25×, 30.26×] | 0 |
| output | Bank 48 | worst | fft 64×96 / 240 † | 3148.1 | 29.8× [29.28×, 30.29×] | 0 |
| output | Bank 48 | joint | fft 64×96 / 240 † | 3148.1 | 29.8× [29.28×, 30.29×] | 0 |
| output | Bank 64 | median | fft 64×96 / 240 | 3148.1 | 24.85× [24.28×, 25.16×] | 0 |
| output | Bank 64 | worst | fft 64×96 / 240 † | 3148.1 | 24.85× [24.28×, 25.16×] | 0 |
| output | Bank 64 | joint | fft 64×96 / 240 † | 3148.1 | 24.85× [24.28×, 25.16×] | 0 |

### Where time goes

The matched panel below includes every point-estimate winner. Stages are medians in milliseconds, so they need not sum to the median total. The full grid solver produces native frames during the solve. Its decode column counts only extra interpolation. All repetition arrays appear in the matched job archive.

| Query | Total | Encode | Solve | Decode | Outliers |
|---|---|---|---|---|---|
| fft 64×88 / 288 | 3180.8 | 5.7885 | 3062.2 | 112.92 | 0 |
| fft 64×96 / 240 | 3148.1 | 6.7095 | 3057.2 | 84.164 | 0 |
| fourth / 144 | 34.243 | 0.50243 | 4.8772 | 28.907 | 0 |
| Bank 32 | 105.72 | 0.065305 | 75.546 | 30.191 | 0 |
| Bank 48 | 105.63 | 0.064187 | 75.126 | 30.473 | 0 |
| Bank 64 | 126.7 | 0.065024 | 95.966 | 30.675 | 0 |

The width-64 bank spent 95.966 ms advancing the coefficients and 30.675 ms decoding. The primary classical match spent 4.8772 ms advancing its state and 28.907 ms producing the requested fields.
A small cost exponent describes growth with mesh size. The measured query time also depends on the cost of each step and the number of steps.

### Damping and conservation

Fit $e^{\gamma t}(A\cos(\omega t)+B\sin(\omega t))$ to the signed density amplitude of the first input wave, divided by its initial amplitude, over the registered late-time window. The table gives case medians for damping and frequency, largest absolute discrepancies from the reference, and peak relative drifts from the sampled initial mass, total energy and distribution norm. Weak perturbations can make total invariants very insensitive to a poor wave solution. Flags use the [registered physics checks](DESIGN.md#physics-and-verification).

| Query | $\gamma$ | $\omega$ | Gap $\gamma$ | Gap $\omega$ | Mass | Energy | Norm | Flags |
|---|---|---|---|---|---|---|---|---|
| Reference | -0.15612 | 1.4189 | — | — | 4.0856e-14 | 2.0832e-12 | 2.9299e-13 | — |
| fft 64×88 / 288 | -0.15591 | 1.4194 | 0.00021834 | 0.00046768 | 3.5425e-11 | 6.4328e-10 | 1.5987e-14 | 0 |
| fft 64×96 / 240 | -0.1558 | 1.4196 | 0.00032102 | 0.00068806 | 1.4433e-14 | 8.9637e-12 | 6.7057e-14 | 0 |
| fourth / 144 | -0.15624 | 1.4186 | 0.0001176 | 0.00033843 | 2.2204e-16 | 1.5633e-09 | 8.1602e-10 | 0 |
| Bank 32 | -0.15599 | 1.4188 | 0.00014784 | 0.00012314 | 9.8033e-14 | 4.2211e-10 | 1.9568e-10 | 0 |
| Bank 48 | -0.15588 | 1.4187 | 0.00025088 | 0.00023414 | 1.0414e-13 | 3.2781e-10 | 1.1975e-10 | 0 |
| Bank 64 | -0.15584 | 1.4189 | 0.00031739 | 7.3718e-05 | 2.0672e-13 | 7.6063e-09 | 4.4815e-09 | 0 |

### Fixed-step cost on larger grids

This separate job uses 3 cases, 6 output fields, 192 steps for both classical paths and 1152 for the bank. It does not establish a matched speed ratio. Scores here use the reference Fourier series evaluated on each requested grid. All stages are in milliseconds. The bank computes all coefficient frames and decodes only requested frames. No clock readings cross jobs.

| Path | Side | Points | Total | Encode | Solve | Decode | Median | Worst | Above | Outliers |
|---|---|---|---|---|---|---|---|---|---|---|
| fft | 64 | 16,777,216 | 1036.2 | 3.1574 | 1033 | 0 | 0.34707% | 0.35843% | 0 | 0 |
| fft | 72 | 26,873,856 | 1650.3 | 4.8331 | 1645.5 | 0 | 0.34707% | 0.35843% | 0 | 0 |
| fft | 80 | 40,960,000 | 2466.9 | 7.0623 | 2459.9 | 0 | 0.34698% | 0.35838% | 0 | 0 |
| fft | 96 | 84,934,656 | 5238.7 | 14.451 | 5224.3 | 0 | 0.34707% | 0.35843% | 0 | 0 |
| fft | 112 | 157,351,936 | 9397.9 | 25.861 | 9372.2 | 0 | 0.34709% | 0.35844% | 0 | 0 |
| linear | 64 | 16,777,216 | 7.945 | 0.45548 | 5.3596 | 2.0573 | 0.34705% | 0.35842% | 0 | 0 |
| linear | 72 | 26,873,856 | 9.112 | 0.57539 | 5.351 | 3.1689 | 0.34705% | 0.35842% | 0 | 0 |
| linear | 80 | 40,960,000 | 10.685 | 0.53664 | 5.3771 | 4.7916 | 0.34704% | 0.35842% | 0 | 0 |
| linear | 96 | 84,934,656 | 15.823 | 0.41236 | 5.385 | 9.843 | 0.34704% | 0.35841% | 0 | 0 |
| linear | 112 | 157,351,936 | 24.261 | 0.54015 | 5.2954 | 18.301 | 0.34704% | 0.35842% | 0 | 0 |
| w64 | 64 | 16,777,216 | 100.6 | 0.067296 | 98.039 | 2.4966 | 0.23754% | 0.2426% | 0 | 0 |
| w64 | 72 | 26,873,856 | 101.44 | 0.066478 | 97.731 | 3.7195 | 2.1806% | 2.2018% | 3 | 0 |
| w64 | 80 | 40,960,000 | 103.29 | 0.067757 | 97.893 | 5.3177 | 2.2015% | 2.2189% | 3 | 0 |
| w64 | 96 | 84,934,656 | 108.85 | 0.067502 | 97.953 | 10.915 | 0.23786% | 0.24285% | 0 | 0 |
| w64 | 112 | 157,351,936 | 118.06 | 0.068535 | 98.556 | 19.404 | 2.2199% | 2.2279% | 3 | 0 |

Ordinary least squares fits $\log t=\beta+\alpha\log n$ on all measured sides, $n=N^4$. The secondary suffix uses contiguous largest sizes within a factor of 1.5 of best time per point on the path, at least three sizes. Tiny stage measurements include dispatch and synchronization. A missing suffix indicates insufficient qualifying points. A zero-cost stage has no log fit.

| Path | Stage | All sizes $\alpha$ [CI] | Suffix sides | Suffix $\alpha$ |
|---|---|---|---|---|
| fft | total | 0.98948 [0.98681, 0.98996] | 64, 72, 80, 96, 112 | 0.98948 |
| fft | encode | 0.9436 [0.9329, 0.94895] | 64, 72, 80, 96, 112 | 0.9436 |
| fft | solve | 0.98962 [0.98696, 0.99013] | 64, 72, 80, 96, 112 | 0.98962 |
| linear | total | 0.50171 [0.4977, 0.51731] | — | — |
| linear | encode | -0.0040268 [-0.0040268, 0.090613] | — | — |
| linear | solve | -0.0035083 [-0.0096979, 0.0017523] | — | — |
| linear | decode | 0.97935 [0.97905, 0.98591] | 64, 72, 80, 96, 112 | 0.97935 |
| w64 | total | 0.071117 [0.070453, 0.071543] | — | — |
| w64 | encode | 0.0092189 [0.0080993, 0.01866] | — | — |
| w64 | solve | 0.0024359 [0.0012489, 0.0024359] | — | — |
| w64 | decode | 0.92298 [0.92169, 0.92621] | 64, 72, 80, 96, 112 | 0.92298 |

The bank's total exponent 0.071117 includes inaccurate sizes. The fixed 1152-step coefficient solve dominates. Decode alone scales with exponent 0.92298. The accurate interpolated decode was untimed.

#### A1 · Velocity evaluation between training nodes

This post-data diagnostic uses the saved coefficients from the scaling job. The coefficient sequences agreed exactly across grids for each case. Direct evaluation samples the learned velocity functions at the requested nodes. The untimed alternative reconstructs on the training velocity nodes first and then evaluates the periodic Fourier interpolant. Both include the equilibrium. Each column reports the median and worst peak relative to the same reference perturbation. Distance compares the two fields directly. No timing, menu or matching threshold was changed.

| Side | Direct median | Direct worst | Interpolated median | Interpolated worst | Distance median | Distance worst |
|---|---|---|---|---|---|---|
| 64 | 0.23754% | 0.2426% | 0.23771% | 0.2428% | 0.003885% | 0.0041238% |
| 72 | 2.1806% | 2.2018% | 0.23817% | 0.24343% | 2.1896% | 2.1998% |
| 80 | 2.2015% | 2.2189% | 0.23786% | 0.24288% | 2.2045% | 2.2313% |
| 96 | 0.23786% | 0.24285% | 0.23786% | 0.24285% | 2.8544e-08% | 3.2757e-08% |
| 112 | 2.2199% | 2.2279% | 0.23786% | 0.24285% | 2.2094% | 2.2154% |

The change isolates evaluation of the learned velocity functions at fixed dynamics. It does not establish a runtime for the interpolated alternative. The [independent Fourier checks](checks/offgrid.json) passed all 48 comparisons and rejected all 15 case swaps and 15 time shifts.

### Verification and failure record

All 1,312 registered independent comparisons passed with maximum scaled discrepancy 1.74e-13. All 353 swapped-case and 353 shifted-time trajectories broke agreement.

A [second implementation](checks/replay.json) reproduced 72,036 selections and 22,011 scaling fits including the original samples and resamples, with the same point estimates, confidence limits and unmatched counts.

Independent NumPy code reconstructed the trained velocity functions, checked their ordered readout, rebuilt coefficient and linearized fields, and combined their projected differences with the orthogonal reference remainder. Spatial block sums supplied a separate score for the actual timed outputs. Moment sums and Fourier energy checked the physical diagnostics. Repetitions with identical scores, statistics, samples and coefficients share one stored array.

The original local job counter included the agents’ own prompts. The coordinator replaced it with a shared scope-based launcher. The initial synthetic reversal test caught a nonzero mean in the sampled analytic derivative. Periodic spectral differentiation fixed the kick. A synthetic scoring test caught an axis reversal in the independent reduction. Both fixes preceded use of those checks for scientific results. The first report build stopped because the outlier reduction grouped scaling timings by case. The corrected reduction groups by grid size. It left timings, speed ratios and exponents unchanged. No pilot or production estimate was retracted.

Tufts accounting covers 10 jobs, 4,517 allocated GPU-seconds (1.2547 GPU-hours). Every accepted job used the GPU backend, float64 and highest matmul precision. Each job link gives the full commit, seeds, configuration, device and scores. Sibling files contain the sources, logs and checksums. The [protocol](DESIGN.md) and [bootstrap selections](checks/fits.json) document the fixed analysis.

| Archive | Job | GPU | Seconds | Commit |
|---|---|---|---|---|
| [pilot](runs/pilot/output/result.json) | 8471467 | NVIDIA A100 80GB PCIe | 425 | 36f86261b485 |
| [train](runs/train/output/result.json) | 8471568 | NVIDIA A100 80GB PCIe | 209 | 31d2c4146062 |
| [ref0](runs/ref0/output/result.json) | 8471774 | NVIDIA A100 80GB PCIe | 128 | aa4c904e7c46 |
| [ref1](runs/ref1/output/result.json) | 8471775 | NVIDIA A100 80GB PCIe | 124 | aa4c904e7c46 |
| [ref2](runs/ref2/output/result.json) | 8471777 | NVIDIA A100 80GB PCIe | 129 | aa4c904e7c46 |
| [ref3](runs/ref3/output/result.json) | 8471779 | NVIDIA A100 80GB PCIe | 123 | aa4c904e7c46 |
| [ref4](runs/ref4/output/result.json) | 8471780 | NVIDIA A100 80GB PCIe | 125 | aa4c904e7c46 |
| [ref5](runs/ref5/output/result.json) | 8471781 | NVIDIA A100 80GB PCIe | 123 | aa4c904e7c46 |
| [scale](runs/scale/output/result.json) | 8471773 | NVIDIA A100 80GB PCIe | 415 | aa4c904e7c46 |
| [match](runs/match/output/result.json) | 8471717 | NVIDIA A100 80GB PCIe | 2716 | aa4c904e7c46 |


| Audit | Comparisons | Largest gap | Swaps rejected | Shifts rejected |
|---|---|---|---|---|
| [pilot](checks/pilot.json) | 24 | 6.2612e-14 | 18 | 18 |
| [train](checks/train.json) | 13 | 8.8485e-14 | 8 | 8 |
| [ref](checks/ref.json) | 30 | 8.0521e-14 | 12 | 12 |
| [scale](checks/scale.json) | 225 | 4.2093e-14 | 45 | 45 |
| [match](checks/match.json) | 1020 | 1.7395e-13 | 270 | 270 |

<details>
<summary>All matched-panel candidates, including failed accuracy and physics checks</summary>


| Query | Total ms | Dense median | Dense worst | Output median | Output worst | Flags | Outliers |
|---|---|---|---|---|---|---|---|
| fd 64×80 / 192 | 1838.2 | 432.33% | 437.53% | 397.96% | 400.5% | 6 | 0 |
| fd 80×96 / 192 | 3863.1 | 203.98% | 206.11% | 197.87% | 199.33% | 6 | 0 |
| fft 48×64 / 192 | 717.06 | 184.33% | 186.47% | 182.85% | 186.47% | 6 | 0 |
| fft 64×64 / 192 | 1203.2 | 139.42% | 139.59% | 139.42% | 139.59% | 0 | 0 |
| fft 64×72 / 192 | 1513.1 | 62.369% | 73.156% | 62.369% | 73.156% | 0 | 0 |
| fft 64×72 / 384 | 2824.8 | 62.357% | 73.139% | 62.357% | 73.139% | 0 | 0 |
| fft 64×80 / 144 | 1437.6 | 1.0432% | 1.5846% | 1.0432% | 1.5846% | 0 | 0 |
| fft 64×80 / 192 | 1838 | 0.99834% | 1.5566% | 0.99834% | 1.5566% | 0 | 0 |
| fft 64×80 / 240 | 2238 | 0.986% | 1.549% | 0.986% | 1.549% | 0 | 0 |
| fft 64×80 / 288 | 2638.4 | 0.98164% | 1.5464% | 0.98164% | 1.5464% | 0 | 0 |
| fft 64×80 / 384 | 3438.6 | 0.97894% | 1.5448% | 0.97894% | 1.5448% | 0 | 0 |
| fft 64×80 / 576 | 5040.4 | 0.97803% | 1.5442% | 0.97803% | 1.5442% | 0 | 0 |
| fft 64×80 / 96 | 1038.8 | 1.8573% | 1.8816% | 1.4833% | 1.7481% | 0 | 0 |
| fft 64×88 / 192 | 2212.6 | 0.44205% | 0.44782% | 0.34281% | 0.35843% | 0 | 0 |
| fft 64×88 / 288 | 3180.8 | 0.18856% | 0.191% | 0.14664% | 0.15325% | 0 | 0 |
| fft 64×88 / 384 | 4147.5 | 0.10052% | 0.10178% | 0.078373% | 0.081816% | 0 | 0 |
| fft 64×96 / 144 | 2001.1 | 0.80138% | 0.81185% | 0.61947% | 0.64781% | 0 | 0 |
| fft 64×96 / 192 | 2574.5 | 0.44204% | 0.44781% | 0.3428% | 0.35842% | 0 | 0 |
| fft 64×96 / 240 | 3148.1 | 0.27748% | 0.28109% | 0.21553% | 0.22531% | 0 | 0 |
| fft 64×96 / 288 | 3721.3 | 0.18856% | 0.19099% | 0.14663% | 0.15324% | 0 | 0 |
| fft 64×96 / 384 | 4868.8 | 0.1005% | 0.10175% | 0.078352% | 0.081785% | 0 | 0 |
| fft 64×96 / 576 | 7162.4 | 0.038021% | 0.038425% | 0.030083% | 0.031185% | 0 | 0 |
| fft 72×96 / 192 | 3244.9 | 0.44204% | 0.44781% | 0.34281% | 0.35842% | 0 | 0 |
| fft 72×96 / 384 | 6146.1 | 0.10048% | 0.10174% | 0.07836% | 0.081791% | 0 | 0 |
| fft 80×96 / 192 | 3862.8 | 0.44201% | 0.44779% | 0.34273% | 0.35838% | 0 | 0 |
| fft 80×96 / 384 | 7420.1 | 0.10034% | 0.10165% | 0.078032% | 0.081585% | 0 | 0 |
| fft 80×96 / 576 | 10979 | 0.037579% | 0.03807% | 0.029241% | 0.030571% | 0 | 0 |
| fourth / 144 | 34.243 | 0.088683% | 0.092202% | 0.076831% | 0.081071% | 0 | 0 |
| fourth / 192 | 35.711 | 0.035963% | 0.03714% | 0.030996% | 0.032396% | 0 | 0 |
| fourth / 288 | 38.502 | 0.017166% | 0.017532% | 0.014774% | 0.015519% | 0 | 0 |
| fourth / 48 | 31.394 | 6.6209% | 6.8705% | 5.7145% | 5.9945% | 6 | 0 |
| fourth / 72 | 32.073 | 1.2792% | 1.3313% | 1.1141% | 1.1765% | 0 | 0 |
| fourth / 96 | 32.886 | 0.40722% | 0.42397% | 0.35475% | 0.37502% | 0 | 0 |
| linear / 1152 | 60.355 | 0.0078306% | 0.0093393% | 0.007136% | 0.0085511% | 0 | 0 |
| linear / 144 | 33.814 | 0.80137% | 0.81185% | 0.61946% | 0.6478% | 0 | 0 |
| linear / 192 | 35.195 | 0.44203% | 0.44781% | 0.34279% | 0.35841% | 0 | 0 |
| linear / 240 | 36.324 | 0.27746% | 0.28107% | 0.21551% | 0.22529% | 0 | 0 |
| linear / 288 | 37.648 | 0.18853% | 0.19097% | 0.14659% | 0.15321% | 0 | 0 |
| linear / 384 | 40.261 | 0.10045% | 0.10172% | 0.078275% | 0.081737% | 0 | 0 |
| linear / 576 | 45.469 | 0.037887% | 0.038296% | 0.029883% | 0.030994% | 0 | 0 |
| linear / 96 | 32.489 | 1.8573% | 1.8816% | 1.4224% | 1.488% | 0 | 0 |
| Bank 32 | 105.72 | 0.21809% | 0.24323% | 0.21809% | 0.24323% | 0 | 0 |
| Bank 48 | 105.63 | 0.22361% | 0.22584% | 0.22361% | 0.22584% | 0 | 0 |
| Bank 64 | 126.7 | 0.23941% | 0.24285% | 0.23941% | 0.24285% | 0 | 0 |

</details>

## Glossary

- **Vlasov–Poisson and Landau damping.** An electron distribution moves through two position and two velocity coordinates under its own electric field. The field can weaken while fine velocity oscillations develop.
- **Perturbation and peak.** The perturbation is the departure from the unperturbed Gaussian distribution. Peak is the largest relative error over the indicated frames. Dense means every sampled frame. Output means the less frequent requested subset.
- **Grid, side and points.** Each pair of sides gives position and velocity samples per axis. Points count every combination. A single side applies to all four axes. A band is a set of Fourier frequencies, measured here by its relative norm. Fourier interpolation evaluates a periodic trigonometric expansion between samples.
- **Reference, fine gap and time estimate.** The reference is the more resolved nonlinear solution used for scoring. The fine gap checks another mesh. The time estimate uses a second-order assumption and a coarser step. Neither is a rigorous error bound.
- **Bank, width and readout.** A neural network maps coordinates to shared features. A fitted linear combination of feature products gives an ordered basis. Width counts retained functions. The readout mixes features, and the unknown coefficients set the state.
- **Weak Galerkin, tests and coverage.** The solver averages the equation against smooth functions. Tests count those functions. Coverage is the smallest retained energy fraction across basis columns. Condition measures numerical sensitivity of the tested basis. Quadrature approximates integrals by weighted samples. Velocity order counts nodes per velocity axis and nodes count the full product lattice.
- **Query and stages.** Total is the elapsed warm query time. Encode prepares the initial state and reusable per-call factors. Solve advances the state. Decode returns physical values or interpolates a coarse result. An outlier is a repetition above three times its case median. None were dropped.
- **Classical methods.** fft denotes nonlinear Fourier transport and fd denotes a centred transport symbol. Both use Strang splitting, which alternates drift and electric kicks. Linear and fourth advance the first-order perturbation on the excited waves with second- and fourth-order compositions. Numbers after a slash count steps. The w prefix denotes a bank width.
- **Case, cohort, held out and CI.** Each case has a distinct amplitude and wave number. A cohort groups cases. Held-out cases were unused in training. A confidence interval (CI) resamples whole cases with replacement. It does not cover training randomness.
- **Median, worst, above and match.** Median is the middle case value and worst is the observed maximum. Above counts errors exceeding the 1% target. A match meets the bank’s stated error thresholds. Misses count draws without a match. Each ratio divides the fastest eligible classical median time by the bank median time.
- **Physics.** $\gamma$ is the exponential rate, negative for damping. $\omega$ is angular frequency. Gaps are absolute parameter differences. Mass measures particle count, energy combines particle motion and electric field, and norm measures distribution size. Flags count cases missing any physical diagnostic threshold.
- **Scaling.** A path is a solver implementation. The exponent $\alpha$ estimates time growth with the number of points. A suffix is the high-throughput upper end of the grid sequence.
- **Archive and audit.** Job identifies an allocation and seconds its billed duration. GPU identifies the processor. Commit fixes the code. Comparisons test numerical agreement, with gaps divided by at least unity. Swaps substitute another case and shifts rotate the time sequence to test whether a wrong pairing is detected.
- **Perturbation solver (delta).** The background is the known equilibrium distribution. The delta method evolves deviations from it, adding the background back at the output points. Zero padding expands the frequency array to evaluate the same waves on a finer lattice.
- **Factor-space floor.** The smallest possible error using the entire learned product space, even if the coefficients are chosen with knowledge of the answer.
- **Cold beams and linearization.** Narrow velocity populations move in opposite directions. Linearization drops the product of the perturbation and its own electric field. The full solver retains it.
- **Order, projection and Gram check.** Order per axis counts shifted integration nodes. Projection keeps the part represented in a chosen span. A Gram check compares pairwise inner products of the basis.
- **Real FFT, path and grid.** Real uses Fourier transforms specialized to real input. Each grid label gives the spatial side and the velocity side. Points count all space and velocity combinations. Used identifies grids included in both scaling fits.
- **Joint near gap and misses in order.** A near match has at least one error margin within the observed refinement diagnostic. Misses are shown in median, worst, joint order. Joint requires both thresholds.
- **Slope.** In the nonlinear study, the slope tracks early logarithmic change in density amplitude. The weak-wave study fits a damped sinusoid over a longer interval.
