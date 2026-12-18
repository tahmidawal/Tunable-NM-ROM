# Does a larger Vlasov–Poisson grid make the ordered bank faster?

These results are final for the [registered Landau wave packet](DESIGN.md), one frozen bank and 6 held-out cases. The primary comparison uses all 24 evolved frames and requires the classical solver to match both median and worst error.

**No bank width beat the strongest eligible classical method** at either sampling frequency. Against nonlinear uniform grids alone, the bank was 25.11–30.11 times as fast at matched dense-time accuracy. A linearized solver exploited the small set of excited waves and won the full comparison.

**Direct off-lattice decoding failed at 3 of 5 scaling sizes.** At sides 72, 80, 112, median errors were 2.1806%, 2.2015%, 2.2199%, respectively. The untimed A1 interpolation kept median errors at or below 0.23817%. The matched comparison uses the training velocity nodes.

**This regime is effectively linear.** A linearized solution matched the nonlinear reference to 0.0078306% median dense-time error. V1 exercises the larger-grid part of the brief and leaves the harder nonlinear test open. The 25.11× gain over uniform grids relies on prior knowledge of the sparse spectrum. The bank hard-codes the same 4 input wave vectors exploited by the linearized solver.

At width 64, the bank took **126.7 ms** for the full trajectory. Dense-time peak error was **0.23941% median and 0.24285% worst**. The bank met the 1% target in 6 of 6 cases and passed the physics checks in 6 of 6.

The fastest classical match was the **fourth-order linearized solver** with 144 steps. It took 34.243 ms and reached 0.088683% median and 0.092202% worst error. Classical time divided by bank time was **0.2703× [0.2662×, 0.2723×]**. The classical solver was 3.70 times as fast as the bank.

The fastest uniform-grid match was the **nonlinear spectral solver on 64×88** with 288 steps. It took 3180.8 ms and reached 0.18856% median and 0.191% worst error. Classical time divided by bank time was **25.11× [24.53×, 25.39×]**. The bank was faster.

A large uniform Fourier grid and a small number of excited waves can occur together. The linearized solvers use that sparsity and neglect nonlinear coupling. Their eligibility is measured against the same nonlinear reference. This experiment does not cover strong wave coupling, two-stream saturation or other initial spectra.

## Which grids are necessary?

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

## What the bank learns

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

## Matched query times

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

### All classical methods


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

### Nonlinear uniform grids only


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

## Where time goes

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

## Damping and conservation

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

## Fixed-step cost on larger grids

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

### A1 · Velocity evaluation between training nodes

This post-data diagnostic uses the saved coefficients from the scaling job. The coefficient sequences agreed exactly across grids for each case. Direct evaluation samples the learned velocity functions at the requested nodes. The untimed alternative reconstructs on the training velocity nodes first and then evaluates the periodic Fourier interpolant. Both include the equilibrium. Each column reports the median and worst peak relative to the same reference perturbation. Distance compares the two fields directly. No timing, menu or matching threshold was changed.

| Side | Direct median | Direct worst | Interpolated median | Interpolated worst | Distance median | Distance worst |
|---|---|---|---|---|---|---|
| 64 | 0.23754% | 0.2426% | 0.23771% | 0.2428% | 0.003885% | 0.0041238% |
| 72 | 2.1806% | 2.2018% | 0.23817% | 0.24343% | 2.1896% | 2.1998% |
| 80 | 2.2015% | 2.2189% | 0.23786% | 0.24288% | 2.2045% | 2.2313% |
| 96 | 0.23786% | 0.24285% | 0.23786% | 0.24285% | 2.8544e-08% | 3.2757e-08% |
| 112 | 2.2199% | 2.2279% | 0.23786% | 0.24285% | 2.2094% | 2.2154% |

The change isolates evaluation of the learned velocity functions at fixed dynamics. It does not establish a runtime for the interpolated alternative. The [independent Fourier checks](checks/offgrid.json) passed all 48 comparisons and rejected all 15 case swaps and 15 time shifts.

## Verification and failure record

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
