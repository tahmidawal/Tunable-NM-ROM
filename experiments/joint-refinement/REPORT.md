# Which solver costs less at the same trajectory error?

**The full solver was faster at the tighter shared error target in 6 of 6 eligible panels**, including the provisional Burgers 3D comparison. The model was faster at the looser target in 3 of 6. The original shear bank did not span a halving.

## Absolute time at shared targets

The arrows run from the looser target to half that error. Each time is the lowest measured median in milliseconds for a complete configuration meeting that target on the same GPU, including field decoding. Results are final for these menus except where flagged. The ratios show how much each solver’s measured cost changed. Brackets show the middle 95% of eligible case-bootstrap draws.

| Family | Shared targets | Model ms | Full ms | Cheaper solver | Model ratio | Full ratio | Missing draws |
|---|---|---|---|---|---|---|---|
| Burgers 2D | 0.279% → 0.139% | 41.7 → 175 | 47 → 91.7 | Model → Full | 4.19× [3.81, 4.44] | 1.95× [1, 1.93] | 0 |
| Burgers 3D | 0.334% → 0.167% · provisional | 64.1 → 779 | 98.4 → 159 | Model → Full | 12.2× [12.1, 12.2] | 1.62× [1, 2.48] | 0 |
| NS 2D vortex pair v2 | 0.0549% → 0.0275% | 30 → 65.9 | 3.26 → 3.26 | Full → Full | 2.19× [1.96, 2.31] | 1× [1, 1.85] | 0 |
| NS 3D hard B v2 | 1.16% → 0.579% | 20.7 → 190 | 30.5 → 64.9 | Model → Full | 9.19× [2.97, 9.23] | 2.13× [1.29, 2.74] | 446 |
| NS 2D shear v3 (descriptive) | No shared halving | — | — | — | — | — | 2000 |
| Vlasov 4D Landau | 7.25% → 3.63% | 24.6 → 24.6 | 5.27 → 6 | Full → Full | 1× [1, 1] | 1.14× [1.11, 1.57] | 0 |
| Vlasov 4D two-stream | 4.39% → 2.19% | 15 → 29.1 | 7.09 → 9.46 | Full → Full | 1.94× [1.92, 1.98] | 1.33× [1.06, 1.35] | 0 |

**NS 3D barely supports a halving.** The observed model error range is 2.16×. 446 of 2,000 bootstrap draws lacked a twofold range. The model’s halving intervals are conditional percentile ranges over the remaining 1,554 draws. They should not be read as confidence intervals. For Burgers 3D, 5 of 8 cases at the widest level are within ten times the estimated reference uncertainty. The fitted time factors are provisional.

![Absolute times at the tighter shared target and descriptive multipliers over each solver’s own range](figures/overview.svg)

We start at the looser endpoint of the shared range. An unchanged cost means the same configuration already met the tighter target. Each bootstrap draw recalculates both targets. Because the cheapest qualifying configuration can change between draws, a percentile range can miss the original estimate, as in the Burgers 2D full ratio. A separate search over all valid settings reproduced the prices.

## Descriptive slopes over each solver’s own range

These halving multipliers summarize descriptive slopes fitted over each solver’s own observed error range. The ranges differ, so the factors do not give a like-for-like comparison of costs. Use the shared-target times above to compare solvers. Brackets show the middle 95% of eligible case-bootstrap draws. A dash means a halving was unsupported or the solver performs no nonlinear updates.

| Family | Width order $p$ | Model time factor | Full time factor | Model update factor | Full update factor |
|---|---|---|---|---|---|
| Burgers 2D | 1.69 [1.12, 1.78] | 2.22× [2.09, 3.05] | 1.39× [1.37, 1.43] | 1.26× [1.23, 1.37] | 1.29× [1.26, 1.33] |
| Burgers 3D | 1.33 [0.959, 1.5] · provisional | 7.47× [6.35, 13.3] · provisional | 1.83× [1.67, 1.85] · provisional | 1.89× [1.77, 2.3] · provisional | 1.32× [1.3, 1.42] · provisional |
| NS 2D vortex pair v2 | 1.35 [1.08, 2.35] | 1.73× [1.54, 2.1] | 1.62× [1.36, 1.64] | 1.77× [1.56, 2.02] | — |
| NS 3D hard B v2 | 0.685 [0.567, 0.996] | 7.77× [3.7, 9.43] | 1.87× [1.56, 2] | 6.62× [3.6, 7.94] | — |
| NS 2D shear v3 (descriptive) | -0.516 [-0.626, -0.41] | — | 1.19× [1.19, 1.21] | — | — |
| Vlasov 4D Landau | 3.52 [3.21, 3.63] | 1.28× [1.27, 1.32] | 1.49× [1.47, 1.52] | 1.32× [1.31, 1.36] | — |
| Vlasov 4D two-stream | 2.01 [1.94, 2.12] | 1.55× [1.52, 1.56] | 1.39× [1.38, 1.39] | 1.61× [1.58, 1.62] | — |

**Landau illustrates why the distinction matters.** The first increase in width drops median error from 49.4% to 0.588%. This jump helps explain the model’s 1.28× fitted multiplier. At the shared 3.63% target the model takes 24.6 ms and the full solver 6 ms. Across both pairs of shared targets, including the descriptive comparison at higher accuracy below, the model takes 3.17× to 4.98× as long.

Between targets the gap can be larger. The 18.7 ms full-solver setting used in that second pair actually reaches 0.18015% error. The cheapest model setting meeting that error takes 182 ms, or 9.72× as long. This is a descriptive example from the plotted configurations.

## Where does more resolution stop helping?

| Family | First valid peak | Best peak at width | Last peak | Plateau widths | Step change | Rule change |
|---|---|---|---|---|---|---|
| Burgers 2D | 0.279% | 0.0225% at 384 | 0.0336% | 512 | 3.99% | 0.0217% |
| Burgers 3D · provisional | 0.334% | 0.0565% at 1024 | 0.0565% | none | 0.794% | 0.029% |
| NS 2D vortex pair v2 | 0.0549% | 0.00895% at 96 | 0.00904% | 128 | 2.21% | 3.14e-08% |
| NS 3D hard B v2 | 1.16% | 0.537% at 192 | 0.537% | none | 0.272% | 1.03e-10% |
| NS 2D shear v3 (descriptive) | 0.131% | 0.131% at 32 | 0.268% | 64, 96, 128 | 3.11% | 1.1e-11% |
| Vlasov 4D Landau | 49.4% | 0.118% at 40 | 0.118% | none | 3.66% | 15.2% |
| Vlasov 4D two-stream | 4.39% | 0.137% at 40 | 0.137% | none | 2.72% | 1.6% |

A plateau width gave less than 5% improvement over the preceding level, including reversals. The last columns show the change in the widest trajectory relative to its error after doubling the steps or increasing quadrature alone. The vortex pair flattens at the top. Shear gets worse with every width increase for the original learned bank. Neither individual refinement explains these reversals. The separate shear study found nearly flat errors at larger widths with a replacement bank. Counts of individual cases that worsened are descriptive additions under amendment A4. The provisional Burgers 3D plateau classification changes under the reference check in amendment A5.

## What the fits measure

Each panel has 2 development and 8 sealed test cases. [The registration](DESIGN.md) and [the menus](plan.json) fix the choices before production. A common step multiplier comes from development errors only. No bank was retrained. The output mesh is fixed. The exponent measures joint refinement along this particular path, with width as its horizontal axis.

For scalar fields and velocity, $e=\max_{i>0}\|u_i-u_i^*\|_2/\|u_0^*\|_2$. For Vlasov, $e=\max_i\|f_i-f_i^*\|_2/\|f_i^*-F\|_2$. The asterisk denotes the reference. The registered log–log least-squares fits are

$$e\propto (R')^{-p},\qquad C\propto e^{-s},\qquad C(e/2)/C(e)=2^s.$$

The width fit uses every eligible level. Each cost fit uses the nondominated points for its own cost. We resampled paired cases 2000 times with seed 20261211, recomputing both fronts on each draw. A factor requires an observed error range of at least twofold. No forecast extends past a measured floor.

Each same-GPU comparison uses 3 synchronized repetitions per case in randomized configuration order after warm-up and a 0.15 s minimum burn before each block. Cost and error come from the same invocation. We take the median within case and then across cases. Projection, stepping, interpolation and field evaluation count. Compilation, reusable operators, scoring and host transfers do not. Burgers starts from exact initial samples at each method’s native mesh. Each other panel shares device inputs. Compare clocks only within a panel.

Burgers uses the rotated weak span and central finite differences for the full solver. NS uses spectral full solvers, including the periodic strip for shear. In hard NS the bank and head change together, while the head code stays eight-dimensional. Its twelve initial iterations count in time, with three fixed updates per step in the iteration column. Vlasov uses a neural perturbation span and spectral Strang splitting. For NS and Vlasov the weak quadrature operators are assembled offline. Only the Burgers full solver performs nonlinear iterations.

A configuration leaves the fronts if any case has nonfinite output, fails solver checks or exceeds unit peak error. The plateau flag means less than 5% improvement or a reversal. The widest-bank probes report the median across cases of the peak trajectory change divided by the original case error. Changes below 10% count as small. These probes never enter the fits.

The per-family plots use logarithmic axes. Connected points on the right form the measured time fronts. The model tables include all levels, the full tables the time fronts. [Fitted JSON](checks/fits.json) retains all configurations, including excluded ones.

## Burgers 2D

Output side 256, horizon 0.25, 5 evolved frames. Development seed 20261218101, held-out seed 20261218201. The step multiplier was 2×. Base and doubled schedules had 0 and 0 invalid development trajectories, with a geometric error ratio of 0.555 over 8 pairs.

Reference checks failed on 0 cases. Median and maximum estimated uncertainty were 0.00143% and 0.00248%. Diagnostic ranges in raw units were order 1.99 to 2.03.

![Joint refinement and the time needed for a given error in Burgers 2D](figures/b2.svg)

| Level | $R'$ | $M$ | $m$ | Steps | Peak | Worst | ms | Updates | Local $p$ | Error / time ratios | Outliers | Failed | Close | Time status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 128 | 512 | 4181 | 50 | 0.279% | 3.68% | 41.7 | 83.5 | — | —/— | 2/0 | 0 | 0 | front |
| 1 | 256 | 1024 | 9216 | 100 | 0.0461% | 0.988% | 175 | 120.5 | 2.6 | 0.165/4.19 | 2/0 | 0 | 0 | front |
| 2 | 384 | 1536 | 16384 | 200 | 0.0225% | 0.652% | 940 | 208 | 1.77 | 0.488/5.38 | 2/0 | 0 | 0 | front |
| 3 | 512 | 2048 | 36864 | 400 | 0.0336% | 1.03% | 6,360 | 407 | -1.4 | 1.49/6.76 | 2/0 | 0 | 0 | dominated |

The lowest model median was 0.0225% at $R'=384$. The plateau rule flagged $R'=512$ (1.49× the preceding median, 7 cases worsened). At the widest bank, doubling to 800 steps changed the trajectory by 3.99% of its error (new median 0.0337%). The finer rule `gauss224` changed it by 0.0217% (new median 0.0336%). Neither change moved the trajectory much. The span or head, projection and nonlinear stopping rule remain possible limits. The [earlier Burgers study](../conv-complexity/REPORT.md) found the same reversal with a finer time schedule. Adding columns changes the projected evolution and its tests. A nested span can still produce a worse trajectory.

| Cost | Points | Peak range | Cost range | Descriptive $s$ | Fitted factor | Missing slope / factor |
|---|---|---|---|---|---|---|
| model time | 3 | 0.279% → 0.0225% | 41.7 → 940 | 1.15 [1.06, 1.61] | 2.22× [2.09, 3.05] | 0/0 |
| model iterations | 3 | 0.279% → 0.0225% | 83.5 → 208 | 0.332 [0.295, 0.457] | 1.26× [1.23, 1.37] | 0/0 |
| model steps | 3 | 0.279% → 0.0225% | 50 → 200 | 0.519 [0.48, 0.73] | 1.43× [1.39, 1.66] | 0/0 |
| full time | 14 | 2.64% → 0.0346% | 22.2 → 484 | 0.48 [0.455, 0.511] | 1.39× [1.37, 1.43] | 0/0 |
| full iterations | 6 | 2.64% → 0.0346% | 31.5 → 164 | 0.37 [0.336, 0.416] | 1.29× [1.26, 1.33] | 0/0 |
| full steps | 4 | 2.49% → 0.0346% | 10 → 80 | 0.487 [0.484, 0.511] | 1.4× [1.4, 1.42] | 0/0 |

Unavailable bootstrap draws for the width fit numbered 0. Of 24 full configurations, 0 failed on at least one case.

| Full time front | Peak | Worst | ms | Updates | Outliers | Close |
|---|---|---|---|---|---|---|
| cnr_32_10 | 2.64% | 4.51% | 22.2 | 31.5 | 0/0 | 0 |
| cnr_64_10 | 2.53% | 3.5% | 23.8 | 32 | 0/0 | 0 |
| cnr_128_10 | 2.5% | 3.31% | 27.5 | 32 | 0/0 | 0 |
| cnr_32_20 | 1.04% | 2.91% | 29 | 46.5 | 0/0 | 0 |
| cnr_64_20 | 0.64% | 1.3% | 31.4 | 47 | 0/0 | 0 |
| cnr_128_20 | 0.597% | 0.975% | 36.5 | 47.5 | 0/0 | 0 |
| cnr_256_20 | 0.586% | 0.908% | 39.4 | 47 | 0/0 | 0 |
| cnr_64_40 | 0.263% | 0.747% | 47 | 84 | 0/0 | 0 |
| cnr_128_40 | 0.158% | 0.338% | 55 | 84 | 0/0 | 0 |
| cnr_256_40 | 0.147% | 0.252% | 59.5 | 84 | 0/0 | 0 |
| cnr_128_80 | 0.0651% | 0.189% | 91.7 | 164 | 0/0 | 0 |
| cnr_256_80 | 0.0382% | 0.0844% | 99.2 | 164 | 0/0 | 0 |
| cnr_512_80 | 0.0353% | 0.0625% | 170 | 164 | 0/0 | 0 |
| cnr_1024_80 | 0.0346% | 0.0579% | 484 | 164 | 0/0 | 0 |

Job [8471554](runs/b2_1/archive/output/result.json) used NVIDIA A100 80GB PCIe, commit `304d63637fda`. [Frozen decision](runs/b2_1/archive/output/decision.json) · [Source hashes](runs/b2_1/MANIFEST.sha256) · [Output hashes](runs/b2_1/archive/OUTPUTS.sha256).

## Burgers 3D

Output side 64, horizon 0.25, 5 evolved frames. Development seed 20261218102, held-out seed 20261218202. The step multiplier was 2×. Base and doubled schedules had 0 and 0 invalid development trajectories, with a geometric error ratio of 0.84 over 8 pairs.

Reference checks failed on 0 cases. Median and maximum estimated uncertainty were 0.00904% and 0.0249%. Diagnostic ranges in raw units were order 1.99 to 2.03.

![Joint refinement and the time needed for a given error in Burgers 3D](figures/b3.svg)

| Level | $R'$ | $M$ | $m$ | Steps | Peak | Worst | ms | Updates | Local $p$ | Error / time ratios | Outliers | Failed | Close | Time status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 256 | 1027 | 13824 | 30 | 0.334% | 2.8% | 64.1 | 31 | — | —/— | 3/0 | 0 | 0 | front |
| 1 | 512 | 2052 | 32768 | 60 | 0.0977% · provisional | 1.09% | 779 | 61 | 1.77 | 0.293/12.2 | 3/0 | 0 | 1 | front |
| 2 | 768 | 3076 | 64000 | 120 | 0.0614% · provisional | 0.659% | 5,620 | 120 | 1.15 | 0.628/7.21 | 3/0 | 0 | 5 | front |
| 3 | 1024 | 4097 | 65536 | 240 | 0.0565% · provisional | 0.61% | 17,700 | 195.5 | 0.291 | 0.92/3.16 | 3/0 | 0 | 5 | front |

The lowest model median was 0.0565% at $R'=1024$ · provisional. Every adjacent increase reduced median error beyond the plateau threshold. The final point is an observed limit, with no established floor. At the widest bank, doubling to 480 steps changed the trajectory by 0.794% of its error (new median 0.0565%) · provisional. The finer rule `lat131072` changed it by 0.029% (new median 0.0565%) · provisional. Neither change moved the trajectory much. The span or head, projection and nonlinear stopping rule remain possible limits.

| Cost | Points | Peak range | Cost range | Descriptive $s$ | Fitted factor | Missing slope / factor |
|---|---|---|---|---|---|---|
| model time | 4 | 0.334% → 0.0565% | 64.1 → 17,700 | 2.9 [2.67, 3.73] · provisional | 7.47× [6.35, 13.3] | 0/0 |
| model iterations | 4 | 0.334% → 0.0565% | 31 → 195.5 | 0.918 [0.824, 1.2] · provisional | 1.89× [1.77, 2.3] | 0/0 |
| model steps | 4 | 0.334% → 0.0565% | 30 → 240 | 0.998 [0.937, 1.27] · provisional | 2× [1.91, 2.41] | 0/0 |
| full time | 9 | 2.72% → 0.0371% | 23.1 → 943 | 0.871 [0.736, 0.888] · provisional | 1.83× [1.67, 1.85] | 0/0 |
| full iterations | 5 | 2.72% → 0.0371% | 28 → 164 | 0.406 [0.374, 0.51] · provisional | 1.32× [1.3, 1.42] | 0/0 |
| full steps | 4 | 1.18% → 0.0371% | 10 → 80 | 0.585 [0.529, 0.633] · provisional | 1.5× [1.44, 1.55] | 0/0 |

Unavailable bootstrap draws for the width fit numbered 0. Of 16 full configurations, 0 failed on at least one case.

| Full time front | Peak | Worst | ms | Updates | Outliers | Close |
|---|---|---|---|---|---|---|
| cnr_16_10 | 2.72% | 6.43% | 23.1 | 28 | 0/0 | 0 |
| cnr_32_10 | 1.36% | 3.33% | 29.4 | 29 | 0/0 | 0 |
| cnr_32_20 | 0.712% | 1.71% | 38.8 | 44 | 0/0 | 0 |
| cnr_32_40 | 0.407% | 1.57% | 60.3 | 84 | 2/0 | 0 |
| cnr_64_20 | 0.336% | 0.987% | 64.1 | 44 | 0/0 | 0 |
| cnr_64_40 | 0.175% | 0.406% | 98.4 | 84 | 0/0 | 0 |
| cnr_64_80 | 0.0967% · provisional | 0.362% | 159 | 164 | 2/0 | 1 |
| cnr_128_40 | 0.0803% · provisional | 0.251% | 587 | 84 | 1/0 | 3 |
| cnr_128_80 | 0.0371% · provisional | 0.0838% | 943 | 164 | 0/0 | 8 |

Job [8471561](runs/b3_1/archive/output/result.json) used NVIDIA A100 80GB PCIe, commit `cf1032e76c8d`. [Frozen decision](runs/b3_1/archive/output/decision.json) · [Source hashes](runs/b3_1/MANIFEST.sha256) · [Output hashes](runs/b3_1/archive/OUTPUTS.sha256).

## NS 2D vortex pair v2

Output side 128, horizon 0.2, 20 evolved frames. Development seed 20261218103, held-out seed 20261218203. The step multiplier was 1×. Base and doubled schedules had 0 and 0 invalid development trajectories, with a geometric error ratio of 0.965 over 8 pairs.

Reference checks failed on 0 cases. Median and maximum estimated uncertainty were 1.14e-05% and 2.53e-05%. Diagnostic ranges in raw units were space 3.6e-16 to 7.53e-12, time 9.42e-08 to 2.53e-07.

![Joint refinement and the time needed for a given error in NS 2D vortex pair v2](figures/n2.svg)

| Level | $R'$ | $M$ | $m$ | Steps | Peak | Worst | ms | Updates | Local $p$ | Error / time ratios | Outliers | Failed | Close | Time status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 32 | 392 | 2304 | 20 | 0.0549% | 0.267% | 30 | 65.5 | — | —/— | 1/0 | 0 | 0 | front |
| 1 | 64 | 516 | 4096 | 40 | 0.0114% | 0.0924% | 65.9 | 167 | 2.27 | 0.208/2.19 | 1/0 | 0 | 0 | front |
| 2 | 96 | 628 | 6400 | 80 | 0.00895% | 0.0931% | 168 | 370.5 | 0.598 | 0.785/2.56 | 1/0 | 0 | 0 | front |
| 3 | 128 | 628 | 9216 | 160 | 0.00904% | 0.0952% | 469 | 846.5 | -0.0352 | 1.01/2.78 | 1/0 | 0 | 0 | dominated |

The lowest model median was 0.00895% at $R'=96$. The plateau rule flagged $R'=128$ (1.01× the preceding median, 4 cases worsened). At the widest bank, doubling to 320 steps changed the trajectory by 2.21% of its error (new median 0.00906%). The finer rule `128` changed it by 3.14e-08% (new median 0.00904%). Neither change moved the trajectory much. The span or head, projection and nonlinear stopping rule remain possible limits. The [earlier vortex study](../conv-ns2d/REPORT-v2.md) also found that projection errors on training snapshots flattened at high width. Limited improvement in the learned basis is a plausible contributor.

| Cost | Points | Peak range | Cost range | Descriptive $s$ | Fitted factor | Missing slope / factor |
|---|---|---|---|---|---|---|
| model time | 3 | 0.0549% → 0.00895% | 30 → 168 | 0.788 [0.627, 1.07] | 1.73× [1.54, 2.1] | 0/0 |
| model iterations | 3 | 0.0549% → 0.00895% | 65.5 → 370.5 | 0.826 [0.64, 1.02] | 1.77× [1.56, 2.02] | 0/0 |
| model steps | 3 | 0.0549% → 0.00895% | 20 → 80 | 0.648 [0.524, 0.825] | 1.57× [1.44, 1.77] | 0/0 |
| full time | 7 | 0.1% → 0.000364% | 1.78 → 219 | 0.698 [0.442, 0.71] | 1.62× [1.36, 1.64] | 0/0 |
| full steps | 5 | 0.1% → 0.000364% | 20 → 320 | 0.494 [0.492, 0.494] | 1.41× [1.41, 1.41] | 0/0 |

Unavailable bootstrap draws for the width fit numbered 0. Of 50 full configurations, 0 failed on at least one case.

| Full time front | Peak | Worst | ms | Updates | Outliers | Close |
|---|---|---|---|---|---|---|
| cnab2_128_20 | 0.1% | 0.276% | 1.78 | 0 | 0/0 | 0 |
| cnab2_128_40 | 0.0249% | 0.0545% | 3.26 | 0 | 0/0 | 0 |
| cnab2_128_80 | 0.00611% | 0.0135% | 5.99 | 0 | 0/0 | 0 |
| cnab2_128_160 | 0.00151% | 0.00334% | 11.2 | 0 | 0/0 | 0 |
| cnab2_128_320 | 0.000364% | 0.000809% | 21.5 | 0 | 0/0 | 0 |
| cnab2_64_320 | 0.000364% | 0.000857% | 106 | 0 | 0/0 | 0 |
| cnab2_96_320 | 0.000364% | 0.000809% | 219 | 0 | 0/0 | 0 |

Job [8471546](runs/n2_1/archive/output/result.json) used NVIDIA A100-PCIE-40GB, commit `304d63637fda`. [Frozen decision](runs/n2_1/archive/output/decision.json) · [Source hashes](runs/n2_1/MANIFEST.sha256) · [Output hashes](runs/n2_1/archive/OUTPUTS.sha256).

## NS 3D hard B v2

Output side 64, horizon 0.2, 20 evolved frames. Development seed 20261218105, held-out seed 20261218205. The step multiplier was 1×. Base and doubled schedules had 0 and 0 invalid development trajectories, with a geometric error ratio of 0.989 over 8 pairs.

Reference checks failed on 0 cases. Median and maximum estimated uncertainty were 0.000298% and 0.00048%. Diagnostic ranges in raw units were space 2.65e-14 to 1.09e-06, time 1.25e-06 to 4.8e-06.

![Joint refinement and the time needed for a given error in NS 3D hard B v2](figures/n3.svg)

| Level | $R'$ | $M$ | $m$ | Steps | Peak | Worst | ms | Updates | Local $p$ | Error / time ratios | Outliers | Failed | Close | Time status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 64 | 1168 | 32768 | 20 | 1.16% | 1.44% | 20.7 | 60 | — | —/— | 0/0 | 0 | 0 | front |
| 1 | 96 | 584 | 64000 | 40 | 0.907% | 1.17% | 33.5 | 120 | 0.603 | 0.783/1.62 | 0/0 | 0 | 0 | front |
| 2 | 128 | 584 | 175616 | 80 | 0.795% | 1.03% | 61.3 | 240 | 0.459 | 0.876/1.83 | 0/0 | 0 | 0 | front |
| 3 | 192 | 1168 | 373248 | 160 | 0.537% | 0.723% | 190 | 480 | 0.968 | 0.675/3.11 | 0/0 | 0 | 0 | front |

The lowest model median was 0.537% at $R'=192$. Every adjacent increase reduced median error beyond the plateau threshold. The final point is an observed limit, with no established floor. At the widest bank, doubling to 320 steps changed the trajectory by 0.272% of its error (new median 0.537%). The finer rule `80` changed it by 1.03e-10% (new median 0.537%). Neither change moved the trajectory much. The span or head, projection and nonlinear stopping rule remain possible limits. As in the [earlier hard study](../conv-ns3d/REPORT.md), changing width also changes the learned coefficient map and tests. The width fit compares whole packages.

**NS 3D barely supports a halving.** The observed model error range is 2.16×. 446 of 2,000 bootstrap draws lacked a twofold range. The model’s halving intervals are conditional percentile ranges over the remaining 1,554 draws. They should not be read as confidence intervals. The full solver’s step-slope interval [0.67, 356] is **uninformative**. In some draws, increasing the step count barely changes error, so fitting the slope against that tiny change makes the exponent unstable.

| Cost | Points | Peak range | Cost range | Descriptive $s$ | Fitted factor | Missing slope / factor |
|---|---|---|---|---|---|---|
| model time | 4 | 1.16% → 0.537% | 20.7 → 190 | 2.96 [1.93, 3.52] | 7.77× [3.7, 9.43] | 0/446 |
| model iterations | 4 | 1.16% → 0.537% | 60 → 480 | 2.73 [1.87, 3.19] | 6.62× [3.6, 7.94] | 0/446 |
| model steps | 4 | 1.16% → 0.537% | 20 → 160 | 2.73 [1.87, 3.19] | 6.62× [3.6, 7.94] | 0/446 |
| full time | 20 | 9.49% → 0.0695% | 5.44 → 878 | 0.905 [0.645, 1] | 1.87× [1.56, 2] | 0/0 |
| full steps | 5 | 0.236% → 0.0695% | 20 → 120 | 1.02 [0.673, 356] · uninformative | 2.02× [1.59, 3.19] | 0/533 |

Unavailable bootstrap draws for the width fit numbered 0. Of 84 full configurations, 9 failed on at least one case. Exclusions with failed case counts were `cnab2_48_20` (4), `cnab2_56_20` (6), `cnab2_64_20` (7), `cnab2_64_40` (2), `cnab2_80_20` (8), `cnab2_80_40` (5), `cnab2_96_20` (8), `cnab2_96_40` (6), `cnab2_96_60` (3).

| Full time front | Peak | Worst | ms | Updates | Outliers | Close |
|---|---|---|---|---|---|---|
| cnab2_32_20 | 9.49% | 16.6% | 5.44 | 0 | 0/0 | 0 |
| cnab2_40_20 | 6.95% | 30.3% | 6.49 | 0 | 2/0 | 0 |
| cnab2_40_40 | 4.54% | 8.51% | 9.81 | 0 | 0/0 | 0 |
| rk4_40_20 | 4.47% | 8.28% | 12.5 | 0 | 0/0 | 0 |
| cnab2_48_40 | 2.96% | 6.17% | 13 | 0 | 0/0 | 0 |
| cnab2_56_40 | 1.62% | 4% | 17.2 | 0 | 0/0 | 0 |
| cnab2_56_60 | 1.53% | 3.84% | 23.2 | 0 | 0/0 | 0 |
| rk4_56_20 | 1.51% | 3.77% | 24.9 | 0 | 0/0 | 0 |
| cnab2_64_60 | 0.854% | 2.41% | 30.5 | 0 | 0/0 | 0 |
| rk4_64_20 | 0.819% | 2.35% | 36.1 | 0 | 0/0 | 0 |
| cnab2_80_60 | 0.393% | 2.01% | 64.9 | 0 | 2/0 | 0 |
| cnab2_80_80 | 0.328% | 1.1% | 83.5 | 0 | 1/0 | 0 |
| rk4_80_20 | 0.299% | 1.08% | 84.8 | 0 | 1/0 | 0 |
| cnab2_96_80 | 0.16% | 0.415% | 156 | 0 | 0/0 | 0 |
| cnab2_96_120 | 0.0978% | 0.374% | 226 | 0 | 1/0 | 0 |
| cnab2_96_160 | 0.0799% | 0.365% | 296 | 0 | 1/0 | 0 |
| rk4_96_40 | 0.0696% | 0.36% | 302 | 0 | 1/0 | 0 |
| rk4_96_60 | 0.0696% | 0.36% | 446 | 0 | 1/0 | 0 |
| rk4_96_80 | 0.0695% | 0.36% | 590 | 0 | 1/0 | 0 |
| rk4_96_120 | 0.0695% | 0.36% | 878 | 0 | 1/0 | 0 |

Job [8471791](runs/n3_2/archive/output/result.json) used NVIDIA A100 80GB PCIe, commit `480378fa3d2c`. [Frozen decision](runs/n3_2/archive/output/decision.json) · [Source hashes](runs/n3_2/MANIFEST.sha256) · [Output hashes](runs/n3_2/archive/OUTPUTS.sha256).

## NS 2D shear v3 (descriptive)

Output side 1024, horizon 0.04, 20 evolved frames. Development seed 20261218104, held-out seed 20261218204. The step multiplier was 1×. Base and doubled schedules had 0 and 0 invalid development trajectories, with a geometric error ratio of 1.01 over 8 pairs.

Reference checks failed on 0 cases. Median and maximum estimated uncertainty were 2.08e-05% and 2.83e-05%. Diagnostic ranges in raw units were space 1.38e-12 to 2.09e-09, time 1.21e-07 to 2.83e-07.

![Joint refinement and the time needed for a given error in NS 2D shear v3](figures/sh.svg)

| Level | $R'$ | $M$ | $m$ | Steps | Peak | Worst | ms | Updates | Local $p$ | Error / time ratios | Outliers | Failed | Close | Time status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 32 | 13348 | 25600 | 20 | 0.131% · descriptive | 0.148% | 11 | 41.5 | — | —/— | 0/0 | 0 | 0 | front |
| 1 | 64 | 13852 | 36864 | 40 | 0.166% · descriptive | 0.18% | 23.3 | 80 | -0.341 | 1.27/2.12 | 0/0 | 0 | 0 | dominated |
| 2 | 96 | 14168 | 50176 | 80 | 0.222% · descriptive | 0.239% | 62.6 | 160 | -0.722 | 1.34/2.68 | 0/0 | 0 | 0 | dominated |
| 3 | 128 | 14348 | 65536 | 160 | 0.268% · descriptive | 0.303% | 157 | 320 | -0.645 | 1.2/2.51 | 0/0 | 0 | 0 | dominated |

The lowest model median was 0.131% at $R'=32$ · descriptive. The plateau rule flagged $R'=64$ (1.27× the preceding median, 8 cases worsened), $R'=96$ (1.34× the preceding median, 8 cases worsened), $R'=128$ (1.2× the preceding median, 8 cases worsened). At the widest bank, doubling to 320 steps changed the trajectory by 3.11% of its error (new median 0.273%) · descriptive. The finer rule `1152` changed it by 1.1e-11% (new median 0.268%) · descriptive. Neither change moved the trajectory much. The span or head, projection and nonlinear stopping rule remain possible limits. In the [earlier shear study](../conv-ns2d/REPORT.md), the best aligned projection error stayed nearly flat as the evolved error rose. That points to an evolution problem on top of a representation limit.

**Separate shear study.** This lane used the original learned bank. On its own 12 held-out cases, `exp/2026-12-18-ns2d-width` replaced that bank with a training-data POD bank. At width 128 the median peak projection error fell from 0.1274% to 0.0108% (11.81× lower). The median peak LSPG rollout error fell by a factor of 24.38 at that width. The pronounced increase with width disappeared. At widths 32, 64, 96, 128, the replacement bank’s rollout medians were 0.0207%, 0.0113%, 0.0114%, 0.0117%. They were nearly flat after the minimum at width 64. The classical strip solver was faster in all 24 matches in that study. Source — `experiments/ns2d-width/REPORT.md` at commit `f8cccd3db6` and the [extract of its committed JSON](checks/ns2d-width.json).

| Cost | Points | Peak range | Cost range | Descriptive $s$ | Fitted factor | Missing slope / factor |
|---|---|---|---|---|---|---|
| model time | 1 | 0.131% | 11 | — · descriptive | — | 2000/2000 |
| model iterations | 1 | 0.131% | 41.5 | — · descriptive | — | 2000/2000 |
| model steps | 1 | 0.131% | 20 | — · descriptive | — | 2000/2000 |
| full time | 11 | 6.01% → 0.00537% | 5.72 → 66.9 | 0.257 [0.254, 0.269] · descriptive | 1.19× [1.19, 1.21] | 0/0 |
| full steps | 4 | 0.0156% → 0.00537% | 80 → 640 | 1.35 [1.15, 1.35] · descriptive | 2.55× [2.22, 2.56] | 0/0 |

Unavailable bootstrap draws for the width fit numbered 0. Of 32 full configurations, 0 failed on at least one case.

| Full time front | Peak | Worst | ms | Updates | Outliers | Close |
|---|---|---|---|---|---|---|
| cnab2_128_80 | 6.01% · descriptive | 6.53% | 5.72 | 0 | 0/0 | 0 |
| cnab2_256_80 | 1.97% · descriptive | 2% | 5.9 | 0 | 0/0 | 0 |
| cnab2_384_80 | 0.754% · descriptive | 0.761% | 6.38 | 0 | 0/0 | 0 |
| cnab2_512_80 | 0.289% · descriptive | 0.364% | 6.69 | 0 | 0/0 | 0 |
| cnab2_640_80 | 0.105% · descriptive | 0.123% | 7.35 | 0 | 0/0 | 0 |
| cnab2_768_80 | 0.04% · descriptive | 0.0549% | 7.93 | 0 | 0/0 | 0 |
| cnab2_896_80 | 0.0156% · descriptive | 0.0291% | 9.26 | 0 | 0/0 | 0 |
| cnab2_896_160 | 0.015% · descriptive | 0.025% | 16.7 | 0 | 0/0 | 0 |
| cnab2_1024_160 | 0.00558% · descriptive | 0.011% | 18.3 | 0 | 0/0 | 0 |
| cnab2_1024_320 | 0.00537% · descriptive | 0.0103% | 34.4 | 0 | 0/0 | 0 |
| cnab2_1024_640 | 0.00537% · descriptive | 0.0103% | 66.9 | 0 | 0/0 | 0 |

Job [8471562](runs/sh_1/archive/output/result.json) used NVIDIA A100 80GB PCIe, commit `cf1032e76c8d`. [Frozen decision](runs/sh_1/archive/output/decision.json) · [Source hashes](runs/sh_1/MANIFEST.sha256) · [Output hashes](runs/sh_1/archive/OUTPUTS.sha256).

## Vlasov 4D Landau

Output side 64, horizon 16, 4 evolved frames. Development seed 20261218106, held-out seed 20261218206. The step multiplier was 2×. Base and doubled schedules had 0 and 0 invalid development trajectories, with a geometric error ratio of 0.766 over 10 pairs.

Reference checks failed on 0 cases. Median and maximum estimated uncertainty were 0.00235% and 0.00277%. Diagnostic ranges in raw units were tail 5.27e-12 to 7.58e-12, time 2.17e-05 to 2.77e-05, velocity 4.7e-07 to 1.02e-06.

![Joint refinement and the time needed for a given error in Vlasov 4D Landau](figures/vl.svg)

| Level | $R'$ | $M$ | $m$ | Steps | Peak | Worst | ms | Updates | Local $p$ | Error / time ratios | Outliers | Failed | Close | Time status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 | 280 | 112896 | 128 | 49.4% | 60.7% | 14.4 | 256 | — | —/— | 0/0 | 0 | 0 | front |
| 1 | 16 | 824 | 200704 | 256 | 0.588% | 0.592% | 24.6 | 512 | 6.39 | 0.0119/1.7 | 0/0 | 0 | 0 | front |
| 2 | 24 | 1532 | 313600 | 512 | 0.546% | 0.553% | 44.3 | 1024 | 0.184 | 0.928/1.8 | 0/0 | 0 | 0 | front |
| 3 | 32 | 2720 | 451584 | 1024 | 0.236% | 0.244% | 93.2 | 2048 | 2.92 | 0.432/2.1 | 0/0 | 0 | 0 | front |
| 4 | 40 | 2772 | 802816 | 2048 | 0.118% | 0.136% | 182 | 4096 | 3.1 | 0.501/1.95 | 0/0 | 0 | 0 | front |

The lowest model median was 0.118% at $R'=40$. Every adjacent increase reduced median error beyond the plateau threshold. The final point is an observed limit, with no established floor. At the widest bank, doubling to 4096 steps changed the trajectory by 3.66% of its error (new median 0.117%). The finer rule `160` changed it by 15.2% (new median 0.123%). The final solution remains sensitive to quadrature. This prevents isolating a representation floor.

| Cost | Points | Peak range | Cost range | Descriptive $s$ | Fitted factor | Missing slope / factor |
|---|---|---|---|---|---|---|
| model time | 5 | 49.4% → 0.118% | 14.4 → 182 | 0.361 [0.35, 0.401] | 1.28× [1.27, 1.32] | 0/0 |
| model iterations | 5 | 49.4% → 0.118% | 256 → 4096 | 0.402 [0.389, 0.446] | 1.32× [1.31, 1.36] | 0/0 |
| model steps | 5 | 49.4% → 0.118% | 128 → 2048 | 0.402 [0.389, 0.446] | 1.32× [1.31, 1.36] | 0/0 |
| full time | 17 | 7.25% → 0.0352% | 5.27 → 90.8 | 0.574 [0.552, 0.603] | 1.49× [1.47, 1.52] | 0/0 |
| full steps | 8 | 2.51% → 0.0352% | 32 → 256 | 0.489 [0.489, 0.489] | 1.4× [1.4, 1.4] | 0/0 |

Unavailable bootstrap draws for the width fit numbered 0. Of 56 full configurations, 8 failed on at least one case. Exclusions with failed case counts were `strang_8x32_128` (8), `strang_8x32_160` (8), `strang_8x32_192` (8), `strang_8x32_256` (8), `strang_8x32_32` (8), `strang_8x32_48` (8), `strang_8x32_64` (8), `strang_8x32_96` (8).

| Full time front | Peak | Worst | ms | Updates | Outliers | Close |
|---|---|---|---|---|---|---|
| strang_4x40_32 | 7.25% | 9.83% | 5.27 | 0 | 0/0 | 0 |
| strang_6x48_32 | 2.51% | 2.98% | 6 | 0 | 0/0 | 0 |
| strang_8x48_32 | 2.51% | 2.98% | 6.33 | 0 | 0/0 | 0 |
| strang_6x48_48 | 1.09% | 1.29% | 8.14 | 0 | 0/0 | 0 |
| strang_8x48_48 | 1.09% | 1.29% | 8.63 | 0 | 0/0 | 0 |
| strang_6x48_64 | 0.605% | 0.716% | 10.4 | 0 | 0/0 | 0 |
| strang_8x48_64 | 0.605% | 0.716% | 11.1 | 0 | 0/0 | 0 |
| strang_12x48_64 | 0.605% | 0.716% | 13.7 | 0 | 0/0 | 0 |
| strang_6x48_96 | 0.266% | 0.314% | 14.5 | 0 | 0/0 | 0 |
| strang_8x48_96 | 0.266% | 0.314% | 15.4 | 0 | 0/0 | 0 |
| strang_6x48_128 | 0.18% | 0.189% | 18.7 | 0 | 0/0 | 0 |
| strang_6x48_160 | 0.16% | 0.172% | 23 | 0 | 0/0 | 0 |
| strang_6x48_192 | 0.152% | 0.165% | 27.1 | 0 | 0/0 | 0 |
| strang_6x48_256 | 0.146% | 0.161% | 35.5 | 0 | 0/0 | 0 |
| strang_16x64_160 | 0.0939% | 0.111% | 57.3 | 0 | 0/0 | 0 |
| strang_16x64_192 | 0.0644% | 0.0762% | 67.9 | 0 | 0/0 | 0 |
| strang_16x64_256 | 0.0352% | 0.0416% | 90.8 | 0 | 0/0 | 0 |

Job [8471566](runs/vl_1/archive/output/result.json) used NVIDIA A100 80GB PCIe, commit `cf1032e76c8d`. [Frozen decision](runs/vl_1/archive/output/decision.json) · [Source hashes](runs/vl_1/MANIFEST.sha256) · [Output hashes](runs/vl_1/archive/OUTPUTS.sha256).

## Vlasov 4D two-stream

Output side 64, horizon 16, 4 evolved frames. Development seed 20261218107, held-out seed 20261218207. The step multiplier was 2×. Base and doubled schedules had 0 and 0 invalid development trajectories, with a geometric error ratio of 0.728 over 10 pairs.

Reference checks failed on 0 cases. Median and maximum estimated uncertainty were 0.00519% and 0.0054%. Diagnostic ranges in raw units were tail 2.83e-12 to 5.42e-12, time 4.58e-05 to 5.4e-05, velocity 1.12e-08 to 1.15e-08.

![Joint refinement and the time needed for a given error in Vlasov 4D two-stream](figures/vt.svg)

| Level | $R'$ | $M$ | $m$ | Steps | Peak | Worst | ms | Updates | Local $p$ | Error / time ratios | Outliers | Failed | Close | Time status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 | 400 | 112896 | 128 | 4.39% | 5.34% | 15 | 288 | — | —/— | 0/0 | 0 | 0 | front |
| 1 | 16 | 1592 | 200704 | 256 | 0.368% | 0.397% | 29.1 | 679 | 3.57 | 0.084/1.94 | 0/0 | 0 | 0 | front |
| 2 | 24 | 1660 | 313600 | 512 | 0.303% | 0.315% | 48.5 | 1225.5 | 0.484 | 0.822/1.67 | 0/0 | 0 | 0 | front |
| 3 | 32 | 2060 | 451584 | 1024 | 0.229% | 0.234% | 96.1 | 2147.5 | 0.968 | 0.757/1.98 | 0/0 | 0 | 0 | front |
| 4 | 40 | 2416 | 802816 | 2048 | 0.137% | 0.146% | 183 | 4096 | 2.31 | 0.597/1.9 | 0/0 | 0 | 0 | front |

The lowest model median was 0.137% at $R'=40$. Every adjacent increase reduced median error beyond the plateau threshold. The final point is an observed limit, with no established floor. At the widest bank, doubling to 4096 steps changed the trajectory by 2.72% of its error (new median 0.137%). The finer rule `160` changed it by 1.6% (new median 0.138%). Neither change moved the trajectory much. The span or head, projection and nonlinear stopping rule remain possible limits.

| Cost | Points | Peak range | Cost range | Descriptive $s$ | Fitted factor | Missing slope / factor |
|---|---|---|---|---|---|---|
| model time | 5 | 4.39% → 0.137% | 15 → 183 | 0.634 [0.608, 0.644] | 1.55× [1.52, 1.56] | 0/0 |
| model iterations | 5 | 4.39% → 0.137% | 288 → 4096 | 0.691 [0.66, 0.699] | 1.61× [1.58, 1.62] | 0/0 |
| model steps | 5 | 4.39% → 0.137% | 128 → 2048 | 0.709 [0.677, 0.717] | 1.63× [1.6, 1.64] | 0/0 |
| full time | 33 | 5.81% → 0.0779% | 5.32 → 89.5 | 0.47 [0.469, 0.477] | 1.39× [1.38, 1.39] | 0/0 |
| full steps | 8 | 5.51% → 0.0779% | 32 → 256 | 0.49 [0.49, 0.49] | 1.4× [1.4, 1.4] | 0/0 |

Unavailable bootstrap draws for the width fit numbered 0. Of 56 full configurations, 0 failed on at least one case.

| Full time front | Peak | Worst | ms | Updates | Outliers | Close |
|---|---|---|---|---|---|---|
| strang_4x40_32 | 5.81% | 5.96% | 5.32 | 0 | 0/0 | 0 |
| strang_8x32_32 | 5.54% | 5.78% | 5.35 | 0 | 0/0 | 0 |
| strang_6x40_32 | 5.51% | 5.74% | 5.67 | 0 | 0/0 | 0 |
| strang_6x48_32 | 5.51% | 5.74% | 5.9 | 0 | 0/0 | 0 |
| strang_8x48_32 | 5.51% | 5.74% | 6.42 | 0 | 0/0 | 0 |
| strang_4x40_48 | 3.12% | 3.4% | 7.09 | 0 | 0/0 | 0 |
| strang_8x32_48 | 2.46% | 2.58% | 7.38 | 0 | 0/0 | 0 |
| strang_6x40_48 | 2.4% | 2.49% | 7.74 | 0 | 0/0 | 0 |
| strang_6x48_48 | 2.4% | 2.49% | 7.99 | 0 | 0/0 | 0 |
| strang_8x48_48 | 2.4% | 2.49% | 8.67 | 0 | 0/0 | 0 |
| strang_4x40_64 | 2.37% | 2.86% | 8.99 | 0 | 0/0 | 0 |
| strang_8x32_64 | 1.45% | 1.55% | 9.46 | 0 | 0/0 | 0 |
| strang_6x40_64 | 1.34% | 1.39% | 9.85 | 0 | 0/0 | 0 |
| strang_6x48_64 | 1.34% | 1.39% | 10.4 | 0 | 0/0 | 0 |
| strang_8x48_64 | 1.34% | 1.39% | 11.2 | 0 | 0/0 | 0 |
| strang_8x32_96 | 0.82% | 0.912% | 13.5 | 0 | 0/0 | 0 |
| strang_6x40_96 | 0.589% | 0.612% | 13.8 | 0 | 0/0 | 0 |
| strang_6x48_96 | 0.589% | 0.612% | 14.5 | 0 | 0/0 | 0 |
| strang_8x48_96 | 0.588% | 0.612% | 15.6 | 0 | 0/0 | 0 |
| strang_6x40_128 | 0.329% | 0.342% | 17.8 | 0 | 0/0 | 0 |
| strang_6x48_128 | 0.329% | 0.342% | 18.7 | 0 | 0/0 | 0 |
| strang_8x48_128 | 0.328% | 0.341% | 20.1 | 0 | 0/0 | 0 |
| strang_6x40_160 | 0.21% | 0.218% | 21.8 | 0 | 0/0 | 0 |
| strang_6x48_160 | 0.21% | 0.217% | 23 | 0 | 0/0 | 0 |
| strang_8x48_160 | 0.208% | 0.216% | 24.6 | 0 | 0/0 | 0 |
| strang_6x40_192 | 0.146% | 0.151% | 25.7 | 0 | 0/0 | 0 |
| strang_6x48_192 | 0.146% | 0.15% | 27 | 0 | 0/0 | 0 |
| strang_8x48_192 | 0.143% | 0.148% | 29.2 | 0 | 0/0 | 0 |
| strang_6x40_256 | 0.0844% | 0.0884% | 34 | 0 | 0/0 | 0 |
| strang_6x48_256 | 0.0834% | 0.0881% | 35.5 | 0 | 0/0 | 0 |
| strang_8x48_256 | 0.0779% | 0.0811% | 38.3 | 0 | 0/0 | 0 |
| strang_12x48_256 | 0.0779% | 0.0811% | 48.5 | 0 | 0/0 | 0 |
| strang_16x64_256 | 0.0779% | 0.0811% | 89.5 | 0 | 0/0 | 0 |

Job [8471567](runs/vt_1/archive/output/result.json) used NVIDIA A100 80GB PCIe, commit `cf1032e76c8d`. [Frozen decision](runs/vt_1/archive/output/decision.json) · [Source hashes](runs/vt_1/MANIFEST.sha256) · [Output hashes](runs/vt_1/archive/OUTPUTS.sha256).

## Sensitivity to near-ties in time fronts

This descriptive analysis was added after examining the NS 2D panels. The strict front counted extremely small decreases among the vortex solver’s finest errors. A slower setting can then shift the estimated cost exponent despite little improvement. [Amendment A1](DESIGN.md) requires each new decrease to exceed both 1% of the last retained error and twice the median estimated reference uncertainty. The same screen runs on each case draw. Points show the change in front size. The registered tables above remain the primary analysis.

| Family | Solver | Points | Screened $s$ | Screened time factor | Missing factors |
|---|---|---|---|---|---|
| Burgers 2D | model | 3 → 3 | 1.15 [1.06, 1.61] | 2.22× [2.09, 3.05] | 0 |
| Burgers 2D | full | 14 → 13 | 0.472 [0.346, 0.485] | 1.39× [1.27, 1.4] | 0 |
| Burgers 3D | model | 4 → 3 | 2.52 [2.33, 3.51] · provisional | 5.73× [5.05, 11.4] | 0 |
| Burgers 3D | full | 9 → 8 | 0.802 [0.683, 0.888] · provisional | 1.74× [1.61, 1.85] | 0 |
| NS 2D vortex pair v2 | model | 3 → 3 | 0.788 [0.596, 0.9] | 1.73× [1.51, 1.87] | 0 |
| NS 2D vortex pair v2 | full | 7 → 5 | 0.443 [0.439, 0.446] | 1.36× [1.36, 1.36] | 0 |
| NS 3D hard B v2 | model | 4 → 4 | 2.96 [1.93, 3.52] | 7.77× [3.7, 9.43] | 446 |
| NS 3D hard B v2 | full | 20 → 17 | 0.822 [0.588, 0.898] | 1.77× [1.5, 1.86] | 0 |
| NS 2D shear v3 (descriptive) | model | 1 → 1 | — | — | 2000 |
| NS 2D shear v3 (descriptive) | full | 11 → 10 | 0.201 [0.134, 0.211] | 1.15× [1.1, 1.16] | 0 |
| Vlasov 4D Landau | model | 5 → 5 | 0.361 [0.35, 0.401] | 1.28× [1.27, 1.32] | 0 |
| Vlasov 4D Landau | full | 17 → 12 | 0.575 [0.555, 0.617] | 1.49× [1.47, 1.53] | 0 |
| Vlasov 4D two-stream | model | 5 → 5 | 0.634 [0.608, 0.644] | 1.55× [1.52, 1.56] | 0 |
| Vlasov 4D two-stream | full | 33 → 14 | 0.428 [0.427, 0.45] | 1.35× [1.34, 1.37] | 0 |

### Same targets near the most accurate shared result

This descriptive comparison was added after examining the NS 2D and Landau results. It uses the best median error both solvers can attain as the tighter target and twice that value as the looser target. It preserves the same eligibility and paired resampling rules. See amendment A2 in the registration.

| Family | Shared targets | Model ms | Full ms | Cheaper solver | Model ratio | Full ratio | Missing draws |
|---|---|---|---|---|---|---|---|
| Burgers 2D | 0.0693% → 0.0346% | 175 → 940 | 91.7 → 484 | Full → Full | 5.38× [1, 5.75] | 5.28× [1.1, 5.48] | 0 |
| Burgers 3D | 0.113% → 0.0565% · provisional | 779 → 17,700 | 159 → 943 | Full → Full | 22.8× [2.94, 24] | 5.93× [1, 8.96] | 0 |
| NS 2D vortex pair v2 | 0.0179% → 0.00895% | 65.9 → 168 | 5.99 → 5.99 | Full → Full | 2.56× [2.39, 7.34] | 1× [1, 1.87] | 0 |
| NS 3D hard B v2 | 1.07% → 0.537% | 33.5 → 190 | 30.5 → 64.9 | Full → Full | 5.69× [5.68, 5.7] | 2.13× [1, 2.74] | 446 |
| NS 2D shear v3 (descriptive) | No shared halving | — | — | — | — | — | 2000 |
| Vlasov 4D Landau | 0.237% → 0.118% | 93.2 → 182 | 18.7 → 57.3 | Full → Full | 1.95× [1, 1.96] | 3.06× [3.03, 3.14] | 0 |
| Vlasov 4D two-stream | 0.274% → 0.137% | 96.1 → 183 | 21.8 → 34 | Full → Full | 1.9× [1.86, 3.7] | 1.56× [1.18, 1.57] | 0 |

### Burgers 3D reference sensitivity · descriptive

This separate repeat [job 8473775](runs/b3_2/archive/output/result.json) followed amendment A5 after the original reference-proximity flags. Each row uses the very same timed calls, with a different reference. All case parameters and the development schedule matched. The registered estimates above remain provisional.

With coarse, middle and fine nested solution fields $u_c,u_m,u_f$, we compare $u_f$ with $v_f=(4u_f-u_m)/3$. The second diagnostic is the unscaled peak difference between $v_f$ and $v_m=(4u_m-u_c)/3$, normalized by the initial field. This assumes a common leading second-order term. Agreement of the corrections cannot certify the error against the continuum.

The [log](runs/b3_2/archive/logs/8473775.err) records 2 failed attempts to bind host threads to CPUs. The GPU preflight passed. Because host scheduling may affect elapsed time, both repeat time fits are provisional. Only the difference between references within this repeat is informative here.

| Reference | Median uncertainty | Maximum uncertainty | Failed checks | Width order $p$ | Model time | Full time |
|---|---|---|---|---|---|---|
| Finest grid | 0.00904% | 0.0249% | 0 | 1.33 [0.959, 1.5] · provisional | 7.47× [6.35, 13.3] · provisional | 1.83× [1.66, 1.85] · provisional |
| Extrapolated | 0.000263% | 0.00505% | 0 | 1.26 [0.87, 1.47] | 8.1× [6.55, 16.2] · provisional | 1.87× [1.69, 1.9] · provisional |

At the last width increase, median error fell by 8.03% against the finest grid (provisional) and 4.86% against the extrapolation. Only the latter change meets the plateau criterion. The exact floor diagnosis depends on the reference. Both comparisons show diminishing gains at high cost.

| Width | Finest peak | Close | Extrapolated peak | Close |
|---|---|---|---|---|
| 256 | 0.334% | 0 | 0.334% | 0 |
| 512 | 0.0977% · provisional | 1 | 0.0997% | 0 |
| 768 | 0.0614% · provisional | 5 | 0.0658% | 0 |
| 1024 | 0.0565% · provisional | 5 | 0.0626% | 0 |

The two reductions were also checked against the triangle inequality for every frame. Both sets of calls and diagnostic controls are included below.

## Verification and execution

9 Tufts jobs used 2.5089 GPU-hours in `joint-refinement`. 7 of 7 panels passed every reference check. Individual rows also flag proximity to reference uncertainty.

Independent verification covered 9445 score checks and 1192 replays from saved model coefficients. The dual-reference repeat counts each held-out comparison and replay separately. The largest discrepancy was 2.53e-13. Both case swaps and cyclic shifts broke agreement on real held-out data for each model and full solver.

The agreement threshold is $10^{-8}$. We reopened coefficients and reconstructed fields by host matrix multiplication for Burgers, independent Fourier evaluation for NS and a second neural evaluation for Vlasov. Full solver fields used a separate sum-of-squares reduction. Each negative control uses another case’s reference or shifts the evolved frames by one place.

| Panel and path | Checks | Replays | Max gap | Rejected / tried | Swap min | Shift min |
|---|---|---|---|---|---|---|
| b2 model | 704 | 128 | 7.23e-16 | 4/4 | 0.932 | 0.426 |
| b2 full |  |  |  | 24/24 | 0.908 | 0.397 |
| b3 model | 512 | 128 | 5.41e-16 | 4/4 | 0.986 | 0.443 |
| b3 full |  |  |  | 16/16 | 0.965 | 0.407 |
| n2 model | 1328 | 128 | 3.49e-16 | 4/4 | 0.289 | 0.325 |
| n2 full |  |  |  | 50/50 | 0.286 | 0.321 |
| n3 model | 1997 | 128 | 3.26e-14 | 4/4 | 1.5 | 0.808 |
| n3 full |  |  |  | 77/77 | 1.5 | 0.808 |
| sh model | 896 | 128 | 3.52e-16 | 4/4 | 1.11 | 0.128 |
| sh full |  |  |  | 32/32 | 1.05 | 0.0625 |
| vl model | 1500 | 156 | 1.73e-13 | 5/5 | 0.204 | 1.26 |
| vl full |  |  |  | 56/56 | 0.137 | 1.31 |
| vt model | 1500 | 156 | 2.53e-13 | 5/5 | 0.464 | 24.1 |
| vt full |  |  |  | 56/56 | 0.458 | 24.7 |
| A5 corrected model | 496 | 112 | 5.39e-16 | 4/4 | 0.986 | 0.443 |
| A5 corrected full |  |  |  | 16/16 | 0.965 | 0.407 |
| A5 original model | 512 | 128 | 5.39e-16 | 4/4 | 0.986 | 0.443 |
| A5 original full |  |  |  | 16/16 | 0.965 | 0.407 |

| Attempt | Job | GPU | Commit | State | GPU-hours |
|---|---|---|---|---|---|
| [b2_1](runs/b2_1/accounting.txt) | 8471554 | NVIDIA A100 80GB PCIe | `304d63637fda` | COMPLETED | 0.3008 |
| [b3_1](runs/b3_1/accounting.txt) | 8471561 | NVIDIA A100 80GB PCIe | `cf1032e76c8d` | COMPLETED | 0.5100 |
| [b3_2](runs/b3_2/accounting.txt) | 8473775 | NVIDIA A100 80GB PCIe | `12587d211220` | COMPLETED | 0.5133 |
| [n2_1](runs/n2_1/accounting.txt) | 8471546 | NVIDIA A100-PCIE-40GB | `304d63637fda` | COMPLETED | 0.0814 |
| [n3_1](runs/n3_1/accounting.txt) | 8471522 | NVIDIA A100 80GB PCIe | `177a22a02ced` | FAILED | 0.1892 |
| [n3_2](runs/n3_2/accounting.txt) | 8471791 | NVIDIA A100 80GB PCIe | `480378fa3d2c` | COMPLETED | 0.6886 |
| [sh_1](runs/sh_1/accounting.txt) | 8471562 | NVIDIA A100 80GB PCIe | `cf1032e76c8d` | COMPLETED | 0.0517 |
| [vl_1](runs/vl_1/accounting.txt) | 8471566 | NVIDIA A100 80GB PCIe | `cf1032e76c8d` | COMPLETED | 0.0864 |
| [vt_1](runs/vt_1/accounting.txt) | 8471567 | NVIDIA A100 80GB PCIe | `cf1032e76c8d` | COMPLETED | 0.0875 |

Every accepted job printed `jax_backend=gpu` and used 64-bit arithmetic with highest matmul precision. Input, log and result hashes, scheduler accounting and removal receipts are archived under [runs](runs/). The [independent fit check](crosscheck.py) uses separate medians, sorting, least squares and quantiles to verify the width and time estimates from the per-invocation arrays. The [coordinator’s independent calculation](coordination/verify/recompute.py) reproduced the shared-target times from the archived runs.

The first hard NS run [job 8471522](runs/n3_1/archive/logs/8471522.err) stopped on the first held-out case. The absolute score gap for `cnab2_56_20` was 2.99e+51. We discarded that entire attempt. Both raw scores for that call were lost at the abort. Job 8471791 repeated the panel from the same seeds. We matched the development parameters, schedule choice and 10 checkpoint hashes. The development ratio changed by 6.33e-15. The same configuration failed on 6 cases in the retry. Across its timed menu the retry logged 93 nonfinite calls and 54 finite calls above unit error in both reductions. The latter had a maximum gap relative to the peak of 2.21e-16. These diagnostics are unscored. The original absolute agreement gate applies to every score. See amendment A3 in the registration. No fitted result from the failed job was retained.

The original local launch guard counted agent prompts. The coordinator replaced it with the shared scope lock. An initial Burgers smoke lacked a staged decoder source. Both Burgers smoke runs then approached the local time limit and were stopped. The smaller smoke fixtures passed replay and control checks. Their coarse reference errors, including the invalid Landau smoke trajectories, carry no scientific weight. The production ladders stayed frozen.

## Limits and open questions

The fits are local to these finite menus and the sampled families. The shear results are descriptive. Timing intervals resample cases on a single device per panel. They omit cross-device uncertainty. A plateau alone cannot identify the missing spatial directions or prove that a wider bank would help.

## Glossary

* A **case** is one sampled initial condition and its physical parameters. A **seed** reproduces the draws. **Development** cases choose the schedule. **Held-out** cases are generated only after that choice.
* A **bank** is an ordered set of spatial functions. **Width** $R'$ is the number used. A **span** is a linear combination of those functions. A **head** maps a short numerical code to coefficients. **Decode** evaluates the resulting field. **Projection** fits the initial state in the chosen space.
* A **level** jointly sets width, the number $m$ of quadrature points used to approximate integrals, and **steps**, the number of time intervals before startup subdivisions. $M$ counts smooth spatial tests before any projection or parity compression. **Time step** is the horizon divided by steps. A **frame** is a requested output field. A **trajectory** contains all frames for a case.
* **NS** means incompressible Navier–Stokes flow. **Shear** is the thin double shear family. **Landau** and **two-stream** denote a damped and a growing kinetic perturbation. A **perturbation** is the difference from equilibrium. The dimension counts spatial and, for Vlasov, velocity coordinates.
* **POD** is proper orthogonal decomposition, which extracts a basis from training snapshots. **LSPG** is least-squares Petrov–Galerkin, a method for choosing the coefficients at each step by minimizing a residual. A **rollout** evolves the model from the initial state. The **strip solver** uses the periodic symmetry of the shear layer to solve on a smaller domain.
* A **full solver** advances the grid state directly. Its name gives the scheme, grid side or spatial × velocity sides, then steps. **CNR** uses Crank–Nicolson with two initial intervals replaced by four implicit half steps. **CNAB2** treats diffusion with Crank–Nicolson and advection with two-step Adams–Bashforth. **RK4** is fourth-order Runge–Kutta. **Strang** alternates transport directions in a symmetric split. Spectral methods use Fourier series.
* **Error / time ratios** are the factors by which the previous level’s error and query time change. **Shared targets** are two error limits reachable on both time fronts. The arrows show looser then tighter limits, costs and the **cheaper solver** at each. **Model ratio** and **full ratio** divide each solver’s tighter cost by its looser cost.
* **Peak** is the median of the per-case largest evolved relative errors. **Worst** is their maximum. **ms** is median query time in milliseconds. **Updates** are median nonlinear iterations over a trajectory. **Outliers** gives case errors over triple the median, then individual times over twice their case median. **Failed** counts invalid cases. **Close** counts cases within ten times estimated reference uncertainty.
* **First valid peak**, **best peak** and **last peak** refer to the first eligible width, the most accurate eligible width and the widest tested bank. **Plateau widths** list levels improving by less than the registered threshold. **Step change** and **rule change** measure how much the widest prediction moves, relative to its error, under additional time or quadrature refinement.
* A **reference** is a finer numerical solution. **Space**, **time** and **velocity** diagnose changes under separate refinements. **Tail** measures energy near the spatial frequency cutoff. **Order** in the reference checks compares successive differences on nested grids. **Provisional** flags a failed reference check or at least one close case. A **plateau** is a small improvement or reversal along the measured ladder. A **floor** is a persistent accuracy limit.
* **Time status** distinguishes the **front** of new best errors as cost rises, **dominated** points with a cheaper or equally cheap alternative at least as accurate, and **excluded** failures. **Points** counts configurations on a given cost front. $p$ is the fitted width order and **local** $p$ uses neighboring levels. $s$ is the cost exponent on a front. A **factor** multiplies cost when the target error halves.
* **Peak range** and **cost range** give endpoints in order of increasing cost. Cost is time in milliseconds, nonlinear iterations or time steps. A **screened** front drops small gains in accuracy and its points column shows the counts before and after that test. A **solver** is a numerical method for approximating the evolving state.
* A **bootstrap draw** samples whole cases with replacement. **Missing** counts draws without a fit, supported halving or common target. A **conditional** range uses only draws where the estimate exists. **Descriptive** slopes summarize observed settings. The shear panel, two-point fits and post-data checks are also descriptive. A dash means unavailable.
* **Checks** counts independently rescored calls across both paths, including development and sensitivity. **Replays** counts independent model decodes. **Max gap** is the largest normalized field or absolute score discrepancy. **Rejected / tried** counts held-out corruption pairs where both tests failed the agreement gate. **Swap min** and **shift min** are the smallest absolute score discrepancies from substituting a different reference case and rotating output times.
* **Attempt** identifies an isolated job directory. **Job** is its scheduler ID, **GPU** the graphics processor, **commit** the source revision and **state** the scheduler outcome. **GPU-hours** are elapsed allocated hours on one device per job, including setup and checks.
