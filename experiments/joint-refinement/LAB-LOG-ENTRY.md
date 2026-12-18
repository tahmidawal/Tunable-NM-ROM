## 2026-12-18

### Joint refinement at fixed output resolution

Branch `exp/2026-12-18-joint-refinement`, lane `experiments/joint-refinement/`. 9 Tufts jobs used 2.5089 GPU-hours in `joint-refinement`. 7 of 7 panels passed every reference check. Individual rows also flag proximity to reference uncertainty.

| Attempt | Job | GPU | Commit | State | GPU-hours |
|---|---|---|---|---|---|
| [b2_1](experiments/joint-refinement/runs/b2_1/accounting.txt) | 8471554 | NVIDIA A100 80GB PCIe | `304d63637fda` | COMPLETED | 0.3008 |
| [b3_1](experiments/joint-refinement/runs/b3_1/accounting.txt) | 8471561 | NVIDIA A100 80GB PCIe | `cf1032e76c8d` | COMPLETED | 0.5100 |
| [b3_2](experiments/joint-refinement/runs/b3_2/accounting.txt) | 8473775 | NVIDIA A100 80GB PCIe | `12587d211220` | COMPLETED | 0.5133 |
| [n2_1](experiments/joint-refinement/runs/n2_1/accounting.txt) | 8471546 | NVIDIA A100-PCIE-40GB | `304d63637fda` | COMPLETED | 0.0814 |
| [n3_1](experiments/joint-refinement/runs/n3_1/accounting.txt) | 8471522 | NVIDIA A100 80GB PCIe | `177a22a02ced` | FAILED | 0.1892 |
| [n3_2](experiments/joint-refinement/runs/n3_2/accounting.txt) | 8471791 | NVIDIA A100 80GB PCIe | `480378fa3d2c` | COMPLETED | 0.6886 |
| [sh_1](experiments/joint-refinement/runs/sh_1/accounting.txt) | 8471562 | NVIDIA A100 80GB PCIe | `cf1032e76c8d` | COMPLETED | 0.0517 |
| [vl_1](experiments/joint-refinement/runs/vl_1/accounting.txt) | 8471566 | NVIDIA A100 80GB PCIe | `cf1032e76c8d` | COMPLETED | 0.0864 |
| [vt_1](experiments/joint-refinement/runs/vt_1/accounting.txt) | 8471567 | NVIDIA A100 80GB PCIe | `cf1032e76c8d` | COMPLETED | 0.0875 |

Time and nonlinear update multipliers for halving median error along each fitted front follow. Brackets give paired case bootstrap intervals.

| Family | Width order $p$ | Model time | Full time | Model updates | Full updates |
|---|---|---|---|---|---|
| Burgers 2D | 1.69 [1.12, 1.78] | 2.22× [2.09, 3.05] | 1.39× [1.37, 1.43] | 1.26× [1.23, 1.37] | 1.29× [1.26, 1.33] |
| Burgers 3D | 1.33 [0.959, 1.5] · provisional | 7.47× [6.35, 13.3] · provisional | 1.83× [1.67, 1.85] · provisional | 1.89× [1.77, 2.3] · provisional | 1.32× [1.3, 1.42] · provisional |
| NS 2D vortex pair v2 | 1.35 [1.08, 2.35] | 1.73× [1.54, 2.1] | 1.62× [1.36, 1.64] | 1.77× [1.56, 2.02] | — |
| NS 3D hard B v2 | 0.685 [0.567, 0.996] | 7.77× [3.7, 9.43] | 1.87× [1.56, 2] | 6.62× [3.6, 7.94] | — |
| NS 2D shear v3 (descriptive) | -0.516 [-0.626, -0.41] | — | 1.19× [1.19, 1.21] | — | — |
| Vlasov 4D Landau | 3.52 [3.21, 3.63] | 1.28× [1.27, 1.32] | 1.49× [1.47, 1.52] | 1.32× [1.31, 1.36] | — |
| Vlasov 4D two-stream | 2.01 [1.94, 2.12] | 1.55× [1.52, 1.56] | 1.39× [1.38, 1.39] | 1.61× [1.58, 1.62] | — |

Hard NS spans only a 2.16× reduction in model error. 446 of 2000 draws did not support a halving. Its time and update intervals condition on the remaining draws. For Burgers 3D, 5 of 8 cases at the widest level are within ten times the estimated reference uncertainty. The fitted time factors are provisional.

For Landau, the first increase in width drops median error from 49.4% to 0.588%. This large jump helps explain the fitted 1.28× time factor. At the accurate end of the shared range, the measured model cost instead rises from 93.2 to 182 ms, a 1.95× change (descriptive comparison below). Use the measured times for a specific target. A smaller growth factor alone does not imply a faster solver.

| Family | Shared targets | Model ms | Model ratio | Full ms | Full ratio | Missing draws |
|---|---|---|---|---|---|---|
| Burgers 2D | 0.279% → 0.139% | 41.7 → 175 | 4.19× [3.81, 4.44] | 47 → 91.7 | 1.95× [1, 1.93] | 0 |
| Burgers 3D | 0.334% → 0.167% · provisional | 64.1 → 779 | 12.2× [12.1, 12.2] | 98.4 → 159 | 1.62× [1, 2.48] | 0 |
| NS 2D vortex pair v2 | 0.0549% → 0.0275% | 30 → 65.9 | 2.19× [1.96, 2.31] | 3.26 → 3.26 | 1× [1, 1.85] | 0 |
| NS 3D hard B v2 | 1.16% → 0.579% | 20.7 → 190 | 9.19× [2.97, 9.23] | 30.5 → 64.9 | 2.13× [1.29, 2.74] | 446 |
| NS 2D shear v3 (descriptive) | No shared halving | — | — | — | — | 2000 |
| Vlasov 4D Landau | 7.25% → 3.63% | 24.6 → 24.6 | 1× [1, 1] | 5.27 → 6 | 1.14× [1.11, 1.57] | 0 |
| Vlasov 4D two-stream | 4.39% → 2.19% | 15 → 29.1 | 1.94× [1.92, 1.98] | 7.09 → 9.46 | 1.33× [1.06, 1.35] | 0 |

At the tighter of these two common targets the full solver took less time in 6 of 6 eligible panels, including the provisional Burgers 3D comparison. This compares the observed medians at those targets. It is not a claim about every error tolerance.

| Family | First valid peak | Best peak at width | Last peak | Plateau widths | Step change | Rule change |
|---|---|---|---|---|---|---|
| Burgers 2D | 0.279% | 0.0225% at 384 | 0.0336% | 512 | 3.99% | 0.0217% |
| Burgers 3D · provisional | 0.334% | 0.0565% at 1024 | 0.0565% | none | 0.794% | 0.029% |
| NS 2D vortex pair v2 | 0.0549% | 0.00895% at 96 | 0.00904% | 128 | 2.21% | 3.14e-08% |
| NS 3D hard B v2 | 1.16% | 0.537% at 192 | 0.537% | none | 0.272% | 1.03e-10% |
| NS 2D shear v3 (descriptive) | 0.131% | 0.131% at 32 | 0.268% | 64, 96, 128 | 3.11% | 1.1e-11% |
| Vlasov 4D Landau | 49.4% | 0.118% at 40 | 0.118% | none | 3.66% | 15.2% |
| Vlasov 4D two-stream | 4.39% | 0.137% at 40 | 0.137% | none | 2.72% | 1.6% |

#### Burgers 3D reference sensitivity · descriptive

This separate repeat [job 8473775](experiments/joint-refinement/runs/b3_2/archive/output/result.json) followed amendment A5 after the original reference-proximity flags. Each row uses the very same timed calls, with a different reference. All case parameters and the development schedule matched. The registered estimates above remain provisional.

With coarse, middle and fine nested solution fields $u_c,u_m,u_f$, we compare $u_f$ with $v_f=(4u_f-u_m)/3$. The second diagnostic is the unscaled peak difference between $v_f$ and $v_m=(4u_m-u_c)/3$, normalized by the initial field. This assumes a common leading second-order term. Agreement of the corrections cannot certify the error against the continuum.

The [log](experiments/joint-refinement/runs/b3_2/archive/logs/8473775.err) records 2 failed attempts to bind host threads to CPUs. The GPU preflight passed. Because host scheduling may affect elapsed time, both repeat time fits are provisional. Only the difference between references within this repeat is informative here.

| Reference | Median uncertainty | Maximum uncertainty | Failed checks | Width order $p$ | Model time | Full time |
|---|---|---|---|---|---|---|
| Finest grid | 0.00904% | 0.0249% | 0 | 1.33 [0.959, 1.5] · provisional | 7.47× [6.35, 13.3] · provisional | 1.83× [1.66, 1.85] · provisional |
| Extrapolated | 0.000263% | 0.00505% | 0 | 1.26 [0.87, 1.47] | 8.1× [6.55, 16.2] · provisional | 1.87× [1.69, 1.9] · provisional |

At the last width increase, median error fell by 8.03% against the finest grid (provisional) and 4.86% against the extrapolation. Only the latter change meets the plateau criterion. The exact floor diagnosis depends on the reference. Both comparisons show diminishing gains at high cost.

#### Joint refinement checks and limitations

Independent verification covered 9445 score checks and 1192 replays from saved model coefficients. The dual-reference repeat counts each held-out comparison and replay separately. The largest discrepancy was 2.53e-13. Both case swaps and cyclic shifts broke agreement on real held-out data for each model and full solver.

The first hard NS run [job 8471522](experiments/joint-refinement/runs/n3_1/archive/logs/8471522.err) stopped on the first held-out case. The absolute score gap for `cnab2_56_20` was 2.99e+51. We discarded that entire attempt. Both raw scores for that call were lost at the abort. Job 8471791 repeated the panel from the same seeds. We matched the development parameters, schedule choice and 10 checkpoint hashes. The development ratio changed by 6.33e-15. The same configuration failed on 6 cases in the retry. Across its timed menu the retry logged 93 nonfinite calls and 54 finite calls above unit error in both reductions. The latter had a maximum gap relative to the peak of 2.21e-16. These diagnostics are unscored. The original absolute agreement gate applies to every score. See amendment A3 in the registration. No fitted result from the failed job was retained.

The original local launch guard counted agent prompts. The coordinator replaced it with the shared scope lock. An initial Burgers smoke lacked a staged decoder source. Both Burgers smoke runs then approached the local time limit and were stopped. The smaller smoke fixtures passed replay and control checks. Their coarse reference errors, including the invalid Landau smoke trajectories, carry no scientific weight. The production ladders stayed frozen.

The fits are local to these finite menus and the sampled families. The shear results are descriptive. Timing intervals resample cases on a single device per panel. They omit cross-device uncertainty. A plateau alone cannot identify the missing spatial directions or prove that a wider bank would help.

See `experiments/joint-refinement/DESIGN.md`, `REPORT.md` and `checks/fits.json` for the registration, interpretation and raw-result links.
