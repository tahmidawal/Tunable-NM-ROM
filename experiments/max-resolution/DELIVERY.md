# Historical delivery and native-grid timings

These historical ladders used earlier settings. The A7 blind choices below used 4 development and 8 evaluation cases. Every size on a ladder uses those same choices. Only [the new report](REPORT.md) uses the expanded selection protocol. Do not attach an earlier interpolation time to a new solve.

All errors are provisional sample scores, in median / worst order. A dagger indicates no finer reference. Each row compares measurements within one H200 job. Before means time to the common grid, including conversion. Output and total are separate synchronized measurements in milliseconds. A ratio requires both sides to pass. The ratio is standard divided by model time. Margin gives the fraction of standard time saved. The timing band is the greater of the floor and three times the larger repeat spread, applied multiplicatively. Kinetic slopes are split where the return changes to slabs. Resampling cases gives conditional intervals.

## Earlier claims withdrawn

The retired A4 headline counted 31 model wins, 18 standard wins and 1 tie across 50 deliveries. Those deliveries repeat the same problems. 26 used evaluation outcomes. Restricting the old count to pairs with neither side replaced leaves 13 model wins, 10 standard wins and 1 tie in 24 under the old timing rule. The standard exceeded the worst-case target in 34 pairs, including 18 of its wins. The model exceeded it in 8 pairs.

The original repeated totals had median spread 1.363% and 90th percentile 10.72%. Using the registered retrospective band of 32.16%, the old Burgers cube comparison ties at every side. The table gives the old standard/model ratios. Fresh results use their own paired spreads.

| n | Bank ms | Median / worst | CC ms | Median / worst | Ratio | Revised A4 |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 23.292 | 0.8114% / 1.03% | 21.919 | 0.8351% / 1.042% | 0.94106× | tie |
| 256 | 24.014 | 0.8114% / 1.034% | 22.89 | 0.8351% / 1.041% | 0.95322× | tie |
| 512 | 28.799 | 0.8114% / 1.032% | 28.826 | 0.8351% / 1.042% | 1.0009× | tie |
| 1024 | 73.279 | 0.8114% / 1.033% | 74.149 | 0.8351% / 1.041% | 1.0119× | tie |

A4 multiplied dense matrices whose size depended on the source. In shear the difference in interpolation cost exceeded the entire lead. The bank-only flow used a larger source than its comparator. The new common-grid conversion prevents either side from hiding that work in the final return.

| A4 family | n | Model source | Standard source | Model output ms | Standard output ms | Model total | Median / worst | Standard total | Median / worst |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Navier–Stokes 2D · double shear · Bank | 32768 | 256 | 384 | 232 | 285.93 | 236.16 | 0.7378% / 0.7561% | 287.16 | 0.9448% / 1.14% |
| Navier–Stokes 3D · family B · Span | 512 | 128 | 56 | 39.642 | 31.991 | 47.682 | 0.9407% / 1.037% | 42.555 | 0.9908% / 1.255% |

**Withdrawal.** The first study's aligned-only coarse-source Vlasov errors are withdrawn as measures of the delivered field. Sampling only original nodes can entirely miss interpolation error. A4 added shifted nodes but used an interpolated side-64 reference. At $n=256$ the Landau bank decoded at side 64 scored 0.5386%, versus 1.284% when evaluated directly. A4 cannot reliably discriminate at 1% above side 64. Its earlier fine-grid Landau verdicts are superseded.

## Historical delivery by requested side

### Median

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 256 | 0.12182 | 8.4304 | 0.20774 | 8.7523 | 5.707% | 0.12318 | 0.0797% | model 2.55 | 20.262 | 2.355% | 0.14207 | newton 2.07, bicgstab 6.94 |
| Burgers 3D | 128 | 0.21104 | 15.769 | 1.7984 | 17.649 | 2.269% | 0.14399 | 0.7024% | model 2.43 | 23.707 | 5.248% | 0.17372 | newton 2.05, bicgstab 7.55 |
| Vortex pair | 256 | 0.94515 | 3.1049 | 0.14535 | 4.1376 | 9.349% | 0.18646 | 1.245% | model 3.6 | 1.5173 | 18.72% | 0.19494 | direct |
| Double shear | 1024 | 0.09959 | 2.9453 | 0.18328 | 3.1021 | 21.07% | 0 | 3.388% | model 4.33 | 1.5875 | 14.44% | 0 | direct |
| NS 3D span | 128 | 1.0973 | 3.2255 | 1.7879 | 5.7584 | 3.612% | 0.49554 | 4.598% | model 3 | 10.168 | 2.173% | 0.54086 | direct |
| NS 3D head | 128 | 3.3465 | 3.7056 | 12.022 | 18.697 | 1.38% | 0 | 1.86% | model 3 | 10.168 | 2.173% | 0.54086 | direct |
| Landau | 128 | 0.065556 | 19.558 | 1.9294 | 21.48 | 2.13% | 0 | 0.2221% | model 2 | 37.779 | 0.7285% | 1.5643 | direct |
| Two-stream | 128 | 0.065133 | 13.286 | 0.51949 | 13.907 | 4.041% | 1.2033 | 0.1681% | model 2.98 | 19.555 | 1.356% | 1.2154 | direct |

![Median](figures/overview.png)

### Median and worst

| Comparison | Anchor | Encode | Solve | Bank | Model native | Spread | Convert | Split gap | Iterations/step | Standard solve | Spread | Convert | Iterations/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 256 | 0.14737 | 13.691 | 0.21389 | 13.979 | 5.933% | 0.12531 | 0.5135% | model 1.8 | 21.157 | 4.601% | 0.15965 | newton 2.23, bicgstab 8.11 |
| Burgers 3D | 128 | 0.45969 | 236.86 | 1.8509 | 238.69 | 0.7205% | 0.1566 | 0.2039% | model 1.39 | 34.223 | 1.873% | 0.1716 | newton 2, bicgstab 6.77 |
| Vortex pair | 256 | 0.91946 | 3.3442 | 0.14572 | 4.3407 | 4.164% | 0.18104 | 1.448% | model 3.8 | 1.6172 | 21.81% | 0.19894 | direct |
| Double shear | 1024 | 0.097978 | 3.6269 | 0.18323 | 3.8494 | 8.46% | 0.31577 | 1.218% | model 3.5 | 1.5875 | 14.44% | 0 | direct |
| NS 3D span | 128 | 1.1457 | 5.3986 | 2.3378 | 8.4976 | 2.354% | 0 | 3.908% | model 3 | 54.083 | 0.6498% | 0 | direct |
| NS 3D head | 128 | 3.3465 | 3.7056 | 12.022 | 18.697 | 1.38% | 0 | 1.86% | model 3 | 54.083 | 0.6498% | 0 | direct |
| Landau | 128 | 0.065556 | 19.558 | 1.9294 | 21.48 | 2.13% | 0 | 0.2221% | model 2 | 37.779 | 0.7285% | 1.5643 | direct |
| Two-stream | 128 | 0.065133 | 13.286 | 0.51949 | 13.907 | 4.041% | 1.2033 | 0.1681% | model 2.98 | 21.263 | 1.128% | 1.221 | direct |

![Median and worst](figures/strict-overview.png)

## Burgers 2D

A7 job [8494256](runs/b2q_1/archive/output/result.json). Common side 96.

![Burgers 2D](figures/b2-snapshots.png)

### Burgers 2D · Median

Bank R128 28/10 and CC 32/25. Development cohort of 4.

![Burgers 2D](figures/b2-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 8.8723 | 0.11136 | 1.239% | 8.9849 | 1.187% / 2.758% | 20.407 | 0.11831 | 0.5761% | 20.537 | 1.236% / 2.698% | 17.13% | — | — | neither |
| 512 | 9.2574 | 0.14683 | 1.561% | 9.4049 | 1.187% / 2.758% | 21.122 | 0.15349 | 0.7214% | 21.276 | 1.236% / 2.698% | 11.67% | — | — | neither |
| 1024 | 9.3955 | 0.16837 | 1.76% | 9.5642 | 1.187% / 2.759% | 21.328 | 0.17977 | 0.8359% | 21.504 | 1.236% / 2.698% | 30.92% | — | — | neither |
| 2048† | 9.7667 | 0.32628 | 3.233% | 10.091 | 1.187% / 2.759% | 20.775 | 0.30346 | 1.44% | 21.075 | 1.236% / 2.698% | 16.67% | — | — | neither |
| 4096† | 9.4864 | 0.86974 | 8.401% | 10.353 | 1.187% / 2.759% | 21.005 | 0.87734 | 4.01% | 21.881 | 1.236% / 2.698% | 13.64% | — | — | neither |
| 8192† | 9.7388 | 3.0404 | 23.78% | 12.785 | 1.187% / 2.759% | 20.927 | 3.0494 | 12.72% | 23.964 | 1.236% / 2.698% | 21.85% | — | — | neither |
| 16384† | 9.9281 | 11.592 | 53.86% | 21.523 | 1.187% / 2.759% | 20.748 | 11.597 | 35.86% | 32.34 | 1.236% / 2.698% | 18.52% | — | — | neither |
| 32768† | 9.3736 | 45.739 | 82.99% | 55.115 | 1.187% / 2.759% | 21.961 | 45.741 | 67.56% | 67.701 | 1.236% / 2.698% | 13.46% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0068 | -0.0009 to 0.0084 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0070 | -0.0007 to 0.0085 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6323 | 0.6300 to 0.6349 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.1523 | 0.1315 to 0.1625 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0032 | -0.0002 to 0.0118 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0032 | -0.0001 to 0.0118 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6259 | 0.6244 to 0.6271 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0928 | 0.0831 to 0.1001 |

### Burgers 2D · Median and worst

Bank R192 28/15 and CC 64/20. Development cohort of 4.

![Burgers 2D](figures/b2-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 14.104 | 0.11176 | 0.7862% | 14.216 | 0.5055% / 1.357% | 21.317 | 0.1233 | 0.5749% | 21.448 | 0.946% / 1.222% | 17.94% | — | — | neither |
| 512 | 14.749 | 0.14998 | 1.006% | 14.902 | 0.5057% / 1.358% | 21.209 | 0.15865 | 0.7426% | 21.366 | 0.946% / 1.222% | 17.29% | — | — | neither |
| 1024 | 15.063 | 0.17011 | 1.117% | 15.234 | 0.5056% / 1.358% | 21.427 | 0.17253 | 0.7987% | 21.601 | 0.946% / 1.222% | 20.7% | — | — | neither |
| 2048† | 14.303 | 0.31728 | 2.17% | 14.623 | 0.5057% / 1.358% | 21.028 | 0.30491 | 1.428% | 21.355 | 0.946% / 1.222% | 18.88% | — | — | neither |
| 4096† | 13.989 | 0.86788 | 5.84% | 14.861 | 0.5057% / 1.358% | 22.114 | 0.8725 | 3.794% | 22.994 | 0.946% / 1.222% | 19.08% | — | — | neither |
| 8192† | 14.648 | 3.0422 | 17.2% | 17.685 | 0.5057% / 1.358% | 21.605 | 3.0374 | 12.33% | 24.643 | 0.946% / 1.222% | 17.47% | — | — | neither |
| 16384† | 13.984 | 11.594 | 45.34% | 25.572 | 0.5057% / 1.358% | 21.076 | 11.594 | 35.49% | 32.672 | 0.946% / 1.222% | 11.93% | — | — | neither |
| 32768† | 14.639 | 45.748 | 75.76% | 60.386 | 0.5057% / 1.358% | 21.278 | 45.74 | 68.25% | 67.018 | 0.946% / 1.222% | 6.633% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0010 | -0.0045 to 0.0041 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0010 | -0.0044 to 0.0041 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6312 | 0.6289 to 0.6335 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.1141 | 0.1048 to 0.1240 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0003 | -0.0034 to 0.0027 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0003 | -0.0034 to 0.0026 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.6228 | 0.6216 to 0.6240 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0908 | 0.0758 to 0.0993 |

## Burgers 3D

A7 job [8494258](runs/b3q_1/archive/output/result.json). Common side 48.

![Burgers 3D](figures/b3-snapshots.png)

### Burgers 3D · Median

Bank R128 16/15 and CC 24/20. Development cohort of 4.

![Burgers 3D](figures/b3-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 17.805 | 0.36808 | 2.026% | 18.173 | 1.351% / 3.193% | 23.878 | 0.38015 | 1.567% | 24.258 | 1.082% / 1.322% | 15.49% | — | — | neither |
| 256† | 17.782 | 1.4124 | 7.36% | 19.19 | 1.35% / 3.195% | 23.923 | 1.4118 | 5.574% | 25.328 | 1.083% / 1.322% | 15.43% | — | — | neither |
| 512† | 18.037 | 8.1556 | 31.14% | 26.192 | 1.35% / 3.195% | 23.908 | 8.1402 | 25.4% | 32.044 | 1.083% / 1.323% | 6.837% | — | — | neither |
| 1024† | 17.893 | 56.686 | 76.01% | 74.572 | 1.35% / 3.196% | 23.723 | 56.657 | 70.49% | 80.381 | 1.083% / 1.323% | 5% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 128, 256, 512, 1024 | 0.0014 | -0.0013 to 0.0053 |
| Bank core · all | 128, 256, 512, 1024 | 0.0014 | -0.0014 to 0.0054 |
| Bank output · all | 128, 256, 512, 1024 | 0.8110 | 0.8099 to 0.8118 |
| Bank total · all | 128, 256, 512, 1024 | 0.2186 | 0.2124 to 0.2274 |
| Standard native · all | 128, 256, 512, 1024 | -0.0009 | -0.0027 to 0.0039 |
| Standard core · all | 128, 256, 512, 1024 | -0.0010 | -0.0028 to 0.0039 |
| Standard output · all | 128, 256, 512, 1024 | 0.8062 | 0.8055 to 0.8069 |
| Standard total · all | 128, 256, 512, 1024 | 0.1842 | 0.1747 to 0.1992 |

### Burgers 3D · Median and worst

Bank R512 16/50 and CC 36/30. Development cohort of 4.

![Burgers 3D](figures/b3-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 238.84 | 0.37877 | 0.1583% | 239.22 | 0.2156% / 0.7639% | 34.389 | 0.38076 | 1.095% | 34.773 | 0.4685% / 0.5788% | 5.494% | 0.14536× | -588% | standard |
| 256† | 238.22 | 1.4162 | 0.591% | 239.64 | 0.2135% / 0.7586% | 34.322 | 1.41 | 3.946% | 35.728 | 0.4685% / 0.5788% | 5% | 0.14909× | -570.7% | standard |
| 512† | 237.46 | 8.198 | 3.337% | 245.65 | 0.2155% / 0.7629% | 34.35 | 8.1396 | 19.15% | 42.497 | 0.4686% / 0.5789% | 5% | 0.173× | -478% | standard |
| 1024† | 238.08 | 57.042 | 19.33% | 295.09 | 0.2149% / 0.761% | 33.992 | 56.659 | 62.51% | 90.642 | 0.4686% / 0.579% | 5% | 0.30717× | -225.6% | standard |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 128, 256, 512, 1024 | -0.0006 | -0.0011 to -0.0001 |
| Bank core · all | 128, 256, 512, 1024 | -0.0006 | -0.0011 to -0.0001 |
| Bank output · all | 128, 256, 512, 1024 | 0.8079 | 0.8071 to 0.8084 |
| Bank total · all | 128, 256, 512, 1024 | 0.0315 | 0.0309 to 0.0360 |
| Standard native · all | 128, 256, 512, 1024 | -0.0016 | -0.0025 to -0.0007 |
| Standard core · all | 128, 256, 512, 1024 | -0.0016 | -0.0025 to -0.0007 |
| Standard output · all | 128, 256, 512, 1024 | 0.8060 | 0.8054 to 0.8066 |
| Standard total · all | 128, 256, 512, 1024 | 0.1466 | 0.1358 to 0.1613 |

## Navier–Stokes 2D · vortex pair

A7 job [8494259](runs/easyq_1/archive/output/result.json). Common side 64.

![Navier–Stokes 2D · vortex pair](figures/easy-snapshots.png)

### Vortex pair · Median

Bank R12 24/5 and Spectral 20/10. Development cohort of 4.

![Vortex pair](figures/easy-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 4.3235 | 0.19336 | 4.28% | 4.5183 | 0.7683% / 1.142% | 1.7188 | 0.19322 | 10.03% | 1.926 | 0.7774% / 2.385% | 45.11% | 0.42626× | -134.6% | standard |
| 512† | 4.2826 | 0.22047 | 4.897% | 4.5019 | 0.7683% / 1.142% | 1.7238 | 0.22518 | 11.5% | 1.9585 | 0.7774% / 2.385% | 47.71% | 0.43504× | -129.9% | standard |
| 1024† | 4.3432 | 0.32811 | 7.026% | 4.6698 | 0.7683% / 1.142% | 1.7624 | 0.3303 | 15.73% | 2.1004 | 0.7774% / 2.385% | 36.6% | 0.44979× | -122.3% | standard |
| 2048† | 4.3397 | 0.72531 | 14.32% | 5.0647 | 0.7683% / 1.142% | 1.8079 | 0.73188 | 28.81% | 2.5402 | 0.7774% / 2.385% | 22.4% | 0.50155× | -99.38% | standard |
| 4096† | 4.2292 | 2.2228 | 34.43% | 6.4557 | 0.7683% / 1.142% | 1.7134 | 2.2348 | 56.64% | 3.9456 | 0.7774% / 2.385% | 41.25% | 0.61119× | -63.62% | standard |
| 8192† | 4.2544 | 9.7477 | 69.64% | 13.998 | 0.7683% / 1.142% | 1.9061 | 9.8071 | 83.67% | 11.721 | 0.7774% / 2.385% | 10% | 0.83735× | -19.42% | standard |
| 16384† | 4.2889 | 38.587 | 90% | 42.876 | 0.7683% / 1.142% | 1.9288 | 38.759 | 95.28% | 40.678 | 0.7774% / 2.385% | 5% | 0.94874× | -5.403% | standard |
| 32768† | 4.1405 | 161.14 | 97.49% | 165.28 | 0.7683% / 1.142% | 1.6551 | 161.79 | 99% | 163.43 | 0.7774% / 2.385% | 5% | 0.98883× | -1.129% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0097 to -0.0005 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0033 | -0.0093 to -0.0005 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7230 | 0.7215 to 0.7235 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3435 | 0.3381 to 0.3461 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0040 | -0.0025 to 0.0088 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0041 | -0.0009 to 0.0088 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7226 | 0.7210 to 0.7234 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4453 | 0.4449 to 0.4470 |

### Vortex pair · Median and worst

Bank R16 32/5 and Spectral 24/15. Development cohort of 4.

![Vortex pair](figures/easy-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 4.525 | 0.19188 | 4.067% | 4.7176 | 0.5093% / 0.6132% | 1.8131 | 0.19268 | 9.613% | 2.0043 | 0.3057% / 0.6646% | 53.35% | 0.42486× | -135.4% | standard |
| 512† | 4.6956 | 0.2211 | 4.499% | 4.9148 | 0.5093% / 0.6132% | 1.8123 | 0.22106 | 10.88% | 2.0321 | 0.3057% / 0.6646% | 43.67% | 0.41346× | -141.9% | standard |
| 1024† | 4.4102 | 0.32974 | 6.951% | 4.7435 | 0.5093% / 0.6132% | 2.0258 | 0.3305 | 13.97% | 2.3662 | 0.3057% / 0.6646% | 23.36% | 0.49883× | -100.5% | standard |
| 2048† | 4.492 | 0.72862 | 13.94% | 5.2254 | 0.5093% / 0.6132% | 1.8668 | 0.73494 | 28.26% | 2.6007 | 0.3057% / 0.6646% | 27.18% | 0.4977× | -100.9% | standard |
| 4096† | 4.5314 | 2.2257 | 32.93% | 6.758 | 0.5093% / 0.6132% | 1.8712 | 2.2332 | 54.35% | 4.1092 | 0.3057% / 0.6646% | 21.5% | 0.60806× | -64.46% | standard |
| 8192† | 4.4203 | 9.7461 | 68.78% | 14.169 | 0.5093% / 0.6132% | 1.9998 | 9.7939 | 83.08% | 11.788 | 0.3057% / 0.6646% | 13.85% | 0.83196× | -20.2% | standard |
| 16384† | 4.527 | 38.652 | 89.49% | 43.19 | 0.5093% / 0.6132% | 1.94 | 38.758 | 95.23% | 40.698 | 0.3057% / 0.6646% | 5% | 0.9423× | -6.124% | standard |
| 32768† | 4.576 | 161.15 | 97.25% | 165.71 | 0.5093% / 0.6132% | 1.8458 | 161.79 | 98.87% | 163.64 | 0.3057% / 0.6646% | 5% | 0.98753× | -1.263% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0008 | -0.0044 to -0.0001 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0008 | -0.0042 to -0.0001 |
| Bank output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7233 | 0.7222 to 0.7236 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.3377 | 0.3339 to 0.3408 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0043 | -0.0031 to 0.0077 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.0037 | -0.0033 to 0.0064 |
| Standard output · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7234 | 0.7228 to 0.7237 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4386 | 0.4342 to 0.4407 |

## Navier–Stokes 2D · double shear

A7 job [8494257](runs/shearq_1/archive/output/result.json). Common side 512.

![Navier–Stokes 2D · double shear](figures/shear-snapshots.png)

### Double shear · Median

Bank R8 512/3 and Strip 512/9. Development cohort of 4.

![Double shear](figures/shear-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 3.2637 | 0.31617 | 8.835% | 3.5786 | 1.086% / 1.641% | 1.6189 | 0.31812 | 16.44% | 1.9345 | 0.9476% / 1.372% | 38.39% | — | — | standard only |
| 512 | 3.3724 | 0 | 0% | 3.3724 | 1.117% / 1.641% | 1.5846 | 0 | 0% | 1.5846 | 0.9476% / 1.372% | 34.56% | — | — | standard only |
| 1024 | 3.1021 | 0.6566 | 17.47% | 3.7585 | 1.087% / 1.703% | 1.5875 | 0.65814 | 29.31% | 2.2455 | 0.9493% / 1.372% | 52.59% | — | — | standard only |
| 2048† | 3.2111 | 1.6893 | 34.52% | 4.8939 | 1.092% / 1.648% | 1.5376 | 1.6891 | 52.37% | 3.2251 | 0.948% / 1.372% | 21.52% | — | — | standard only |
| 4096† | 3.1524 | 5.494 | 63.54% | 8.6469 | 1.086% / 1.681% | 1.5473 | 5.4944 | 78.03% | 7.0418 | 0.949% / 1.372% | 25.4% | — | — | standard only |
| 8192† | 3.2737 | 21.516 | 86.81% | 24.785 | 1.086% / 1.666% | 1.5452 | 21.525 | 93.23% | 23.088 | 0.9486% / 1.372% | 6.569% | — | — | standard only |
| 16384† | 3.1354 | 84.516 | 96.43% | 87.643 | 1.086% / 1.673% | 1.5756 | 84.402 | 98.16% | 85.98 | 0.9488% / 1.372% | 5% | — | — | standard only |
| 32768† | 3.1645 | 340.49 | 99.11% | 343.54 | 1.086% / 1.67% | 1.5511 | 340.81 | 99.48% | 342.6 | 0.9487% / 1.372% | 5% | — | — | standard only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0038 | -0.0057 to 0.0008 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0038 | -0.0057 to 0.0008 |
| Bank output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7524 | 0.7520 to 0.7528 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4677 | 0.4663 to 0.4710 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7518 | 0.7509 to 0.7521 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5494 | 0.5483 to 0.5506 |

### Double shear · Median and worst

Bank R12 336/5 and Strip 512/9. Development cohort of 4.

![Double shear](figures/shear-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 4.4082 | 0.303 | 6.43% | 4.7124 | 0.4812% / 0.713% | 1.6189 | 0.31812 | 16.44% | 1.9345 | 0.9476% / 1.372% | 32.26% | — | — | model only |
| 512 | 4.1403 | 0 | 0% | 4.1403 | 0.4868% / 0.7142% | 1.5846 | 0 | 0% | 1.5846 | 0.9476% / 1.372% | 19.96% | — | — | model only |
| 1024 | 4.1657 | 0.649 | 13.48% | 4.8157 | 0.4828% / 0.7325% | 1.5875 | 0.65814 | 29.31% | 2.2455 | 0.9493% / 1.372% | 34.65% | — | — | model only |
| 2048† | 4.1129 | 1.6863 | 29.07% | 5.8006 | 0.484% / 0.7288% | 1.5376 | 1.6891 | 52.37% | 3.2251 | 0.948% / 1.372% | 21.52% | — | — | model only |
| 4096† | 4.0673 | 5.5033 | 57.43% | 9.5827 | 0.4831% / 0.7323% | 1.5473 | 5.4944 | 78.03% | 7.0418 | 0.949% / 1.372% | 23.33% | — | — | model only |
| 8192† | 4.1258 | 21.593 | 84% | 25.707 | 0.4835% / 0.7309% | 1.5452 | 21.525 | 93.23% | 23.088 | 0.9486% / 1.372% | 5.838% | — | — | model only |
| 16384† | 3.9652 | 84.676 | 95.49% | 88.672 | 0.4833% / 0.7317% | 1.5756 | 84.402 | 98.16% | 85.98 | 0.9488% / 1.372% | 5% | — | — | model only |
| 32768† | 3.9971 | 343.55 | 98.8% | 347.71 | 0.4834% / 0.7313% | 1.5511 | 340.81 | 99.48% | 342.6 | 0.9487% / 1.372% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0087 | -0.0117 to -0.0014 |
| Bank core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0081 | -0.0112 to -0.0013 |
| Bank output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7570 | 0.7556 to 0.7575 |
| Bank total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.4376 | 0.4341 to 0.4450 |
| Standard native · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard core · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | -0.0035 | -0.0050 to 0.0096 |
| Standard output · all | 256, 1024, 2048, 4096, 8192, 16384, 32768 | 0.7518 | 0.7509 to 0.7521 |
| Standard total · all | 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 | 0.5494 | 0.5483 to 0.5506 |

## Navier–Stokes 3D · family B

A7 job [8494254](runs/hardq_1/archive/output/result.json). Common side 80.

![Navier–Stokes 3D · family B](figures/hard-snapshots.png)

### NS 3D span · Median

Span R64 44/10 and Spectral 60/40. Development cohort of 4.

![NS 3D span](figures/hard-span-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 6.26 | 0.92607 | 12.89% | 7.187 | 1.715% / 2.522% | 10.712 | 0.92143 | 7.917% | 11.639 | 2.165% / 6.165% | 8.659% | — | — | neither |
| 256† | 6.2398 | 4.2029 | 40.25% | 10.441 | 1.699% / 2.522% | 10.693 | 4.2029 | 28.21% | 14.899 | 2.175% / 6.165% | 7.012% | — | — | neither |
| 512† | 6.2549 | 33.65 | 84.33% | 39.903 | 1.708% / 2.522% | 10.685 | 33.643 | 75.85% | 44.353 | 2.172% / 6.165% | 5% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span native · all | 128, 256, 512 | -0.0009 | -0.0019 to 0.0005 |
| Span core · all | 128, 256, 512 | -0.0002 | -0.0010 to 0.0011 |
| Span output · all | 128, 256, 512 | 0.8639 | 0.8637 to 0.8642 |
| Span total · all | 128, 256, 512 | 0.4122 | 0.4119 to 0.4128 |
| Standard native · all | 128, 256, 512 | -0.0006 | -0.0011 to 0.0005 |
| Standard core · all | 128, 256, 512 | -0.0006 | -0.0017 to 0.0007 |
| Standard output · all | 128, 256, 512 | 0.8650 | 0.8649 to 0.8652 |
| Standard total · all | 128, 256, 512 | 0.3217 | 0.3209 to 0.3224 |

### NS 3D span · Median and worst

Span R96 80/15 and Spectral 80/120. Development cohort of 4.

![NS 3D span](figures/hard-span-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 8.4976 | 0.94157 | 9.971% | 9.4432 | 0.6548% / 1.148% | 54.083 | 0.93893 | 1.706% | 55.027 | 0.5999% / 1.348% | 7.371% | — | — | neither |
| 256† | 8.5012 | 4.2199 | 33.17% | 12.721 | 0.6252% / 1.161% | 54.03 | 4.2234 | 7.25% | 58.252 | 0.5999% / 1.268% | 5% | — | — | neither |
| 512† | 8.5095 | 33.67 | 79.82% | 42.184 | 0.6398% / 1.153% | 54.01 | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | 5% | — | — | neither |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Span native · all | 128, 256, 512 | 0.0003 | -0.0014 to 0.0015 |
| Span core · all | 128, 256, 512 | 0.0003 | -0.0014 to 0.0015 |
| Span output · all | 128, 256, 512 | 0.8600 | 0.8593 to 0.8614 |
| Span total · all | 128, 256, 512 | 0.3599 | 0.3587 to 0.3607 |
| Standard native · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard core · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard output · all | 128, 256, 512 | 0.8608 | 0.8605 to 0.8613 |
| Standard total · all | 128, 256, 512 | 0.1121 | 0.1120 to 0.1124 |

### NS 3D head · Median

Head R96 80/10 and Spectral 60/40. Development cohort of 4.

![NS 3D head](figures/hard-head-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 18.697 | 0.93536 | 4.764% | 19.634 | 0.4413% / 0.6307% | 10.712 | 0.92143 | 7.917% | 11.639 | 2.165% / 6.165% | 5.7% | — | — | model only |
| 256† | 18.69 | 4.2236 | 18.43% | 22.921 | 0.4375% / 0.6497% | 10.693 | 4.2029 | 28.21% | 14.899 | 2.175% / 6.165% | 5% | — | — | model only |
| 512† | 18.649 | 33.684 | 64.36% | 52.334 | 0.4375% / 0.6307% | 10.685 | 33.643 | 75.85% | 44.353 | 2.172% / 6.165% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Head native · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head core · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head output · all | 128, 256, 512 | 0.8617 | 0.8608 to 0.8626 |
| Head total · all | 128, 256, 512 | 0.2357 | 0.2353 to 0.2361 |
| Standard native · all | 128, 256, 512 | -0.0006 | -0.0011 to 0.0005 |
| Standard core · all | 128, 256, 512 | -0.0006 | -0.0017 to 0.0007 |
| Standard output · all | 128, 256, 512 | 0.8650 | 0.8649 to 0.8652 |
| Standard total · all | 128, 256, 512 | 0.3217 | 0.3209 to 0.3224 |

### NS 3D head · Median and worst

Head R96 80/10 and Spectral 80/120. Development cohort of 4.

![NS 3D head](figures/hard-head-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 18.697 | 0.93536 | 4.764% | 19.634 | 0.4413% / 0.6307% | 54.083 | 0.93893 | 1.706% | 55.027 | 0.5999% / 1.348% | 5% | — | — | model only |
| 256† | 18.69 | 4.2236 | 18.43% | 22.921 | 0.4375% / 0.6497% | 54.03 | 4.2234 | 7.25% | 58.252 | 0.5999% / 1.268% | 5% | — | — | model only |
| 512† | 18.649 | 33.684 | 64.36% | 52.334 | 0.4375% / 0.6307% | 54.01 | 33.681 | 38.4% | 87.709 | 0.5999% / 1.326% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Head native · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head core · all | 128, 256, 512 | -0.0006 | -0.0015 to 0.0000 |
| Head output · all | 128, 256, 512 | 0.8617 | 0.8608 to 0.8626 |
| Head total · all | 128, 256, 512 | 0.2357 | 0.2353 to 0.2361 |
| Standard native · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard core · all | 128, 256, 512 | -0.0003 | -0.0006 to -0.0000 |
| Standard output · all | 128, 256, 512 | 0.8608 | 0.8605 to 0.8613 |
| Standard total · all | 128, 256, 512 | 0.1121 | 0.1120 to 0.1124 |

## Vlasov–Poisson 4D · Landau

A7 job [8494253](runs/landauq_1/archive/output/result.json). Common side 80.

![Vlasov–Poisson 4D · Landau](figures/landau-snapshots.png)

### Landau · Median

Bank R16 80/256 and Spectral Strang 44/56. Development cohort of 4.

![Landau](figures/landau-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 21.412 | 0.86511 | 3.883% | 22.278 | 0.4928% / 0.5734% | 39.308 | 0.84817 | 2.112% | 40.16 | 0.8371% / 0.9129% | 5% | 1.8027× | +44.53% | model |
| 64 | 21.553 | 1.5857 | 6.854% | 23.135 | 1.078% / 1.087% | 39.326 | 1.5785 | 3.86% | 40.896 | 0.8638% / 0.9129% | 5.135% | — | — | standard only |
| 96 | 21.464 | 4.2237 | 16.45% | 25.684 | 0.968% / 0.9823% | 39.363 | 4.2382 | 9.721% | 43.597 | 0.8589% / 0.9129% | 5% | 1.6975× | +41.09% | model |
| 128† | 21.48 | 10.131 | 32.05% | 31.611 | 0.8818% / 0.9304% | 39.342 | 10.195 | 20.58% | 49.541 | 0.8418% / 0.918% | 5% | 1.5672× | +36.19% | model |
| 160† | 21.52 | 21.458 | 49.93% | 42.973 | 1.038% / 1.057% | 39.351 | 21.671 | 35.51% | 61.02 | 0.8659% / 0.9151% | 5% | — | — | standard only |
| 192† | 21.417 | 35.269 | 62.2% | 56.7 | 0.7609% / 0.828% | 39.388 | 35.221 | 47.21% | 74.606 | 0.8429% / 0.9191% | 5% | 1.3158× | +24% | model |
| 224† | 21.355 | 53.768 | 71.56% | 75.141 | 0.9276% / 0.9686% | 39.439 | 53.727 | 57.69% | 93.129 | 0.8425% / 0.9174% | 5% | 1.2394× | +19.32% | model |
| 256† | 21.657 | 75.718 | 77.76% | 97.369 | 1.02% / 1.043% | 39.351 | 75.572 | 65.77% | 114.91 | 0.8623% / 0.9157% | 5% | — | — | standard only |
| 288† | 21.33 | 127.63 | 85.58% | 149.13 | 1.063% / 1.074% | 39.343 | 128.4 | 76.6% | 167.63 | 0.865% / 0.9142% | 5% | — | — | standard only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · below 192 | 32, 64, 96, 128, 160 | 0.0005 | -0.0009 to 0.0013 |
| Bank core · below 192 | 32, 64, 96, 128, 160 | 0.0005 | -0.0009 to 0.0013 |
| Bank output · below 192 | 32, 64, 96, 128, 160 | 0.4971 | 0.4957 to 0.4985 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.0911 | 0.0901 to 0.0919 |
| Bank native · 192 and up | 192, 224, 256, 288 | 0.0006 | -0.0031 to 0.0032 |
| Bank core · 192 and up | 192, 224, 256, 288 | 0.0006 | -0.0031 to 0.0032 |
| Bank output · 192 and up | 192, 224, 256, 288 | 0.7728 | 0.7703 to 0.7747 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.5797 | 0.5788 to 0.5805 |
| Standard native · below 192 | 32, 64, 96, 128, 160 | 0.0002 | -0.0000 to 0.0003 |
| Standard core · below 192 | 32, 64, 96, 128, 160 | 0.0002 | 0.0000 to 0.0003 |
| Standard output · below 192 | 32, 64, 96, 128, 160 | 0.5017 | 0.5007 to 0.5022 |
| Standard total · below 192 | 32, 64, 96, 128, 160 | 0.0572 | 0.0570 to 0.0573 |
| Standard native · 192 and up | 192, 224, 256, 288 | -0.0011 | -0.0016 to 0.0000 |
| Standard core · 192 and up | 192, 224, 256, 288 | -0.0010 | -0.0014 to 0.0000 |
| Standard output · 192 and up | 192, 224, 256, 288 | 0.7765 | 0.7715 to 0.7787 |
| Standard total · 192 and up | 192, 224, 256, 288 | 0.4832 | 0.4799 to 0.4854 |

### Landau · Median and worst

Bank R16 80/256 and Spectral Strang 44/56. Development cohort of 4.

![Landau](figures/landau-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 21.412 | 0.86511 | 3.883% | 22.278 | 0.4928% / 0.5734% | 39.308 | 0.84817 | 2.112% | 40.16 | 0.8371% / 0.9129% | 5% | 1.8027× | +44.53% | model |
| 64 | 21.553 | 1.5857 | 6.854% | 23.135 | 1.078% / 1.087% | 39.326 | 1.5785 | 3.86% | 40.896 | 0.8638% / 0.9129% | 5.135% | — | — | standard only |
| 96 | 21.464 | 4.2237 | 16.45% | 25.684 | 0.968% / 0.9823% | 39.363 | 4.2382 | 9.721% | 43.597 | 0.8589% / 0.9129% | 5% | 1.6975× | +41.09% | model |
| 128† | 21.48 | 10.131 | 32.05% | 31.611 | 0.8818% / 0.9304% | 39.342 | 10.195 | 20.58% | 49.541 | 0.8418% / 0.918% | 5% | 1.5672× | +36.19% | model |
| 160† | 21.52 | 21.458 | 49.93% | 42.973 | 1.038% / 1.057% | 39.351 | 21.671 | 35.51% | 61.02 | 0.8659% / 0.9151% | 5% | — | — | standard only |
| 192† | 21.417 | 35.269 | 62.2% | 56.7 | 0.7609% / 0.828% | 39.388 | 35.221 | 47.21% | 74.606 | 0.8429% / 0.9191% | 5% | 1.3158× | +24% | model |
| 224† | 21.355 | 53.768 | 71.56% | 75.141 | 0.9276% / 0.9686% | 39.439 | 53.727 | 57.69% | 93.129 | 0.8425% / 0.9174% | 5% | 1.2394× | +19.32% | model |
| 256† | 21.657 | 75.718 | 77.76% | 97.369 | 1.02% / 1.043% | 39.351 | 75.572 | 65.77% | 114.91 | 0.8623% / 0.9157% | 5% | — | — | standard only |
| 288† | 21.33 | 127.63 | 85.58% | 149.13 | 1.063% / 1.074% | 39.343 | 128.4 | 76.6% | 167.63 | 0.865% / 0.9142% | 5% | — | — | standard only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · below 192 | 32, 64, 96, 128, 160 | 0.0005 | -0.0009 to 0.0013 |
| Bank core · below 192 | 32, 64, 96, 128, 160 | 0.0005 | -0.0009 to 0.0013 |
| Bank output · below 192 | 32, 64, 96, 128, 160 | 0.4971 | 0.4957 to 0.4985 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.0911 | 0.0901 to 0.0919 |
| Bank native · 192 and up | 192, 224, 256, 288 | 0.0006 | -0.0031 to 0.0032 |
| Bank core · 192 and up | 192, 224, 256, 288 | 0.0006 | -0.0031 to 0.0032 |
| Bank output · 192 and up | 192, 224, 256, 288 | 0.7728 | 0.7703 to 0.7747 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.5797 | 0.5788 to 0.5805 |
| Standard native · below 192 | 32, 64, 96, 128, 160 | 0.0002 | -0.0000 to 0.0003 |
| Standard core · below 192 | 32, 64, 96, 128, 160 | 0.0002 | 0.0000 to 0.0003 |
| Standard output · below 192 | 32, 64, 96, 128, 160 | 0.5017 | 0.5007 to 0.5022 |
| Standard total · below 192 | 32, 64, 96, 128, 160 | 0.0572 | 0.0570 to 0.0573 |
| Standard native · 192 and up | 192, 224, 256, 288 | -0.0011 | -0.0016 to 0.0000 |
| Standard core · 192 and up | 192, 224, 256, 288 | -0.0010 | -0.0014 to 0.0000 |
| Standard output · 192 and up | 192, 224, 256, 288 | 0.7765 | 0.7715 to 0.7787 |
| Standard total · 192 and up | 192, 224, 256, 288 | 0.4832 | 0.4799 to 0.4854 |

## Vlasov–Poisson 4D · two-stream

A7 job [8494255](runs/streamq_1/archive/output/result.json). Common side 80.

![Vlasov–Poisson 4D · two-stream](figures/stream-snapshots.png)

### Two-stream · Median

Bank R16 32/128 and Spectral Strang 32/88. Development cohort of 4.

![Two-stream](figures/stream-model-median-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 15.048 | 0.85745 | 5.39% | 15.907 | 0.7714% / 0.8969% | 20.774 | 0.85795 | 3.966% | 21.63 | 0.6741% / 0.7303% | 5.419% | 1.3598× | +26.46% | model |
| 64 | 14.868 | 1.5673 | 9.536% | 16.436 | 0.7737% / 0.9499% | 20.878 | 1.576 | 7.019% | 22.453 | 0.9498% / 1.179% | 5% | 1.366× | +26.8% | model |
| 96 | 14.97 | 4.257 | 22.15% | 19.221 | 0.7903% / 0.9202% | 20.743 | 4.2507 | 17.01% | 24.993 | 0.8904% / 1.088% | 6.577% | 1.3003× | +23.09% | model |
| 128† | 15.111 | 10.26 | 40.44% | 25.372 | 0.7714% / 0.8969% | 20.767 | 10.26 | 33.06% | 31.031 | 0.822% / 0.9776% | 7.04% | 1.2231× | +18.24% | model |
| 160† | 15.083 | 21.739 | 59.03% | 36.828 | 0.7714% / 0.9042% | 20.864 | 21.744 | 51.02% | 42.619 | 0.9263% / 1.142% | 5% | 1.1572× | +13.59% | model |
| 192† | 15.003 | 35.351 | 70.19% | 50.363 | 0.7714% / 0.8969% | 20.88 | 35.359 | 62.86% | 56.246 | 0.7506% / 0.8612% | 5% | 1.1168× | +10.46% | model |
| 224† | 14.982 | 53.925 | 78.16% | 68.989 | 0.7714% / 0.8969% | 20.855 | 53.896 | 72.09% | 74.761 | 0.8519% / 1.025% | 5% | 1.0837× | +7.721% | model |
| 256† | 15.064 | 75.908 | 83.52% | 90.882 | 0.7714% / 0.8969% | 20.888 | 75.932 | 78.44% | 96.797 | 0.9138% / 1.123% | 5% | 1.0651× | +6.111% | model |
| 288† | 14.979 | 127.87 | 89.63% | 142.67 | 0.7714% / 0.9353% | 20.848 | 128.14 | 86.01% | 148.98 | 0.9423% / 1.167% | 5% | 1.0442× | +4.236% | tie |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · below 192 | 32, 64, 96, 128, 160 | 0.0008 | -0.0000 to 0.0015 |
| Bank core · below 192 | 32, 64, 96, 128, 160 | 0.0009 | -0.0000 to 0.0014 |
| Bank output · below 192 | 32, 64, 96, 128, 160 | 0.5012 | 0.5008 to 0.5013 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.1185 | 0.1173 to 0.1194 |
| Bank native · 192 and up | 192, 224, 256, 288 | 0.0001 | -0.0058 to 0.0048 |
| Bank core · 192 and up | 192, 224, 256, 288 | 0.0002 | -0.0052 to 0.0046 |
| Bank output · 192 and up | 192, 224, 256, 288 | 0.7725 | 0.7702 to 0.7747 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.6240 | 0.6216 to 0.6272 |
| Standard native · below 192 | 32, 64, 96, 128, 160 | 0.0002 | -0.0002 to 0.0009 |
| Standard core · below 192 | 32, 64, 96, 128, 160 | 0.0002 | -0.0003 to 0.0007 |
| Standard output · below 192 | 32, 64, 96, 128, 160 | 0.5009 | 0.5005 to 0.5010 |
| Standard total · below 192 | 32, 64, 96, 128, 160 | 0.0940 | 0.0937 to 0.0945 |
| Standard native · 192 and up | 192, 224, 256, 288 | -0.0008 | -0.0018 to 0.0016 |
| Standard core · 192 and up | 192, 224, 256, 288 | -0.0005 | -0.0017 to 0.0018 |
| Standard output · 192 and up | 192, 224, 256, 288 | 0.7736 | 0.7726 to 0.7768 |
| Standard total · 192 and up | 192, 224, 256, 288 | 0.5834 | 0.5819 to 0.5868 |

### Two-stream · Median and worst

Bank R16 32/128 and Spectral Strang 32/96. Development cohort of 4.

![Two-stream](figures/stream-model-strict-blind.png)

| n | Model before | Output | Share | Total | Median / worst | Standard before | Output | Share | Total | Median / worst | Band | Ratio | Margin | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 15.048 | 0.85745 | 5.39% | 15.907 | 0.7714% / 0.8969% | 22.535 | 0.86406 | 3.693% | 23.396 | 0.5655% / 0.614% | 5.419% | 1.4708× | +32.01% | model |
| 64 | 14.868 | 1.5673 | 9.536% | 16.436 | 0.7737% / 0.9499% | 22.491 | 1.5717 | 6.534% | 24.056 | 0.8759% / 1.111% | 5% | — | — | model only |
| 96 | 14.97 | 4.257 | 22.15% | 19.221 | 0.7903% / 0.9202% | 22.539 | 4.252 | 15.87% | 26.795 | 0.8108% / 1.013% | 6.577% | — | — | model only |
| 128† | 15.111 | 10.26 | 40.44% | 25.372 | 0.7714% / 0.8969% | 22.479 | 10.263 | 31.35% | 32.741 | 0.736% / 0.895% | 7.04% | 1.2905× | +22.51% | model |
| 160† | 15.083 | 21.739 | 59.03% | 36.828 | 0.7714% / 0.9042% | 22.446 | 21.75 | 49.2% | 44.204 | 0.8506% / 1.072% | 5% | — | — | model only |
| 192† | 15.003 | 35.351 | 70.19% | 50.363 | 0.7714% / 0.8969% | 22.486 | 35.347 | 61.13% | 57.822 | 0.6555% / 0.7664% | 5% | 1.1481× | +12.9% | model |
| 224† | 14.982 | 53.925 | 78.16% | 68.989 | 0.7714% / 0.8969% | 22.518 | 53.954 | 70.54% | 76.483 | 0.7692% / 0.9468% | 5% | 1.1086× | +9.798% | model |
| 256† | 15.064 | 75.908 | 83.52% | 90.882 | 0.7714% / 0.8969% | 22.513 | 75.984 | 77.13% | 98.509 | 0.8369% / 1.051% | 5% | — | — | model only |
| 288† | 14.979 | 127.87 | 89.63% | 142.67 | 0.7714% / 0.9353% | 22.491 | 128.06 | 85.06% | 150.56 | 0.8678% / 1.099% | 5% | — | — | model only |

| Clock | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Bank native · below 192 | 32, 64, 96, 128, 160 | 0.0008 | -0.0000 to 0.0015 |
| Bank core · below 192 | 32, 64, 96, 128, 160 | 0.0009 | -0.0000 to 0.0014 |
| Bank output · below 192 | 32, 64, 96, 128, 160 | 0.5012 | 0.5008 to 0.5013 |
| Bank total · below 192 | 32, 64, 96, 128, 160 | 0.1185 | 0.1173 to 0.1194 |
| Bank native · 192 and up | 192, 224, 256, 288 | 0.0001 | -0.0058 to 0.0048 |
| Bank core · 192 and up | 192, 224, 256, 288 | 0.0002 | -0.0052 to 0.0046 |
| Bank output · 192 and up | 192, 224, 256, 288 | 0.7725 | 0.7702 to 0.7747 |
| Bank total · 192 and up | 192, 224, 256, 288 | 0.6240 | 0.6216 to 0.6272 |
| Standard native · below 192 | 32, 64, 96, 128, 160 | -0.0005 | -0.0008 to 0.0001 |
| Standard core · below 192 | 32, 64, 96, 128, 160 | -0.0005 | -0.0008 to 0.0001 |
| Standard output · below 192 | 32, 64, 96, 128, 160 | 0.5000 | 0.4998 to 0.5002 |
| Standard total · below 192 | 32, 64, 96, 128, 160 | 0.0883 | 0.0881 to 0.0887 |
| Standard native · 192 and up | 192, 224, 256, 288 | 0.0000 | -0.0027 to 0.0020 |
| Standard core · 192 and up | 192, 224, 256, 288 | 0.0001 | -0.0025 to 0.0025 |
| Standard output · 192 and up | 192, 224, 256, 288 | 0.7735 | 0.7723 to 0.7738 |
| Standard total · 192 and up | 192, 224, 256, 288 | 0.5730 | 0.5714 to 0.5738 |

## Native grids and fixed schedules

Original screens used 2 development and 3 evaluation cases except for the separate replication. These historical results used aligned nodes only. Memory estimates are projected limits. Historical repetition arrays and previous tables remain in Git at `ab6a204b75`.

| Family | Returned n | Largest native n meeting the original median target | Next n | Output alone GB | Stop |
| --- | --- | --- | --- | --- | --- |
| Burgers 2D | 32768† | CC 16384†, UB 16384† | 65536 | 206.16 | projected memory |
| Burgers 3D | 1024† | CC 512†, UB 512† | — | — | end of ladder |
| Navier–Stokes 2D · vortex pair | 32768† | Spectral 8192†, FD-FFT 16384†, FD MG-PCG 2048†, FD CG 1024† | 65536 | 412.32 | projected memory |
| Navier–Stokes 2D · double shear | 32768† | Spectral 8192†, Strip 16384†, FD-FFT 16384†, FD MG-PCG 2048†, FD CG 1024 | 65536 | 412.32 | projected memory |
| Navier–Stokes 3D · family B | 512† | Spectral 256†, FD-FFT 512†, FD MG-PCG —, FD CG — | 1024 | 154.62 | projected memory |
| Vlasov–Poisson 4D · Landau | 288† | Spectral Strang 192†, Centered Strang 192† | 320 | 167.77 | projected memory |
| Vlasov–Poisson 4D · two-stream | 288† | Spectral Strang 192†, Centered Strang 192† | 320 | 167.77 | projected memory |

Job 8490465 (landau_1) is excluded in full. At $n=256$ the coarse Strang transfer logged repeated requests for 68.72 GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.

Job 8490466 (stream_1) is excluded in full. At $n=256$ the coarse Strang transfer logged repeated requests for 68.72 GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.

| Attempt | Job | State | GPU seconds | Use | Commit | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [b2_1](runs/b2_1/verified.json) | 8490464 | COMPLETED | 4557 | used | [6ff3d6b360](runs/b2_1/archive/MANIFEST.sha256) | [logs](runs/b2_1/archive/logs) |
| [b3_1](runs/b3_1/verified.json) | 8490460 | COMPLETED | 10167 | used | [6ff3d6b360](runs/b3_1/archive/MANIFEST.sha256) | [logs](runs/b3_1/archive/logs) |
| [b3x_1](runs/b3x_1/verified.json) | 8490761 | COMPLETED | 9716 | used | [98517f4b94](runs/b3x_1/archive/MANIFEST.sha256) | [logs](runs/b3x_1/archive/logs) |
| [easy_1](runs/easy_1/verified.json) | 8490462 | COMPLETED | 1456 | used | [6ff3d6b360](runs/easy_1/archive/MANIFEST.sha256) | [logs](runs/easy_1/archive/logs) |
| [easyx_1](runs/easyx_1/verified.json) | 8490624 | COMPLETED | 1400 | used | [e7b5c82d5d](runs/easyx_1/archive/MANIFEST.sha256) | [logs](runs/easyx_1/archive/logs) |
| [hard_1](runs/hard_1/verified.json) | 8490461 | COMPLETED | 5026 | used | [6ff3d6b360](runs/hard_1/archive/MANIFEST.sha256) | [logs](runs/hard_1/archive/logs) |
| [landau_1](runs/landau_1/verified.json) | 8490465 | COMPLETED | 1135 | A1 | [6ff3d6b360](runs/landau_1/archive/MANIFEST.sha256) | [logs](runs/landau_1/archive/logs) |
| [landau_2](runs/landau_2/verified.json) | 8490501 | COMPLETED | 977 | used | [d8f6f71dd4](runs/landau_2/archive/MANIFEST.sha256) | [logs](runs/landau_2/archive/logs) |
| [shear_1](runs/shear_1/verified.json) | 8490463 | COMPLETED | 1430 | used | [6ff3d6b360](runs/shear_1/archive/MANIFEST.sha256) | [logs](runs/shear_1/archive/logs) |
| [shearx_1](runs/shearx_1/verified.json) | 8490625 | COMPLETED | 2032 | used | [e7b5c82d5d](runs/shearx_1/archive/MANIFEST.sha256) | [logs](runs/shearx_1/archive/logs) |
| [stream_1](runs/stream_1/verified.json) | 8490466 | COMPLETED | 1506 | A1 | [6ff3d6b360](runs/stream_1/archive/MANIFEST.sha256) | [logs](runs/stream_1/archive/logs) |
| [stream_2](runs/stream_2/verified.json) | 8490566 | COMPLETED | 1462 | used | [922d6dc894](runs/stream_2/archive/MANIFEST.sha256) | [logs](runs/stream_2/archive/logs) |
| [b2s_1](runs/b2s_1/verified.json) | 8491876 | COMPLETED | 4386 | used | [c7190f9938](runs/b2s_1/archive/MANIFEST.sha256) | [logs](runs/b2s_1/archive/logs) |
| [b3s_1](runs/b3s_1/verified.json) | 8491874 | COMPLETED | 20703 | used | [c7190f9938](runs/b3s_1/archive/MANIFEST.sha256) | [logs](runs/b3s_1/archive/logs) |
| [easys_1](runs/easys_1/verified.json) | 8491878 | COMPLETED | 1024 | used | [c7190f9938](runs/easys_1/archive/MANIFEST.sha256) | [logs](runs/easys_1/archive/logs) |
| [hards_1](runs/hards_1/verified.json) | 8491875 | COMPLETED | 4728 | used | [c7190f9938](runs/hards_1/archive/MANIFEST.sha256) | [logs](runs/hards_1/archive/logs) |
| [landaus_1](runs/landaus_1/verified.json) | 8491880 | COMPLETED | 792 | used | [c7190f9938](runs/landaus_1/archive/MANIFEST.sha256) | [logs](runs/landaus_1/archive/logs) |
| [shears_1](runs/shears_1/verified.json) | 8491877 | COMPLETED | 1863 | used | [c7190f9938](runs/shears_1/archive/MANIFEST.sha256) | [logs](runs/shears_1/archive/logs) |
| [streams_1](runs/streams_1/verified.json) | 8491879 | COMPLETED | 913 | used | [c7190f9938](runs/streams_1/archive/MANIFEST.sha256) | [logs](runs/streams_1/archive/logs) |
| [cal_1](runs/cal_1/verified.json) | 8491904 | COMPLETED | 112 | used | [3532ab199d](runs/cal_1/archive/MANIFEST.sha256) | [logs](runs/cal_1/archive/logs) |
| [landauz_1](runs/landauz_1/verified.json) | 8492404 | COMPLETED | 307 | used | [452fab9121](runs/landauz_1/archive/MANIFEST.sha256) | [logs](runs/landauz_1/archive/logs) |
| [shearz_1](runs/shearz_1/verified.json) | 8492407 | COMPLETED | 462 | used | [452fab9121](runs/shearz_1/archive/MANIFEST.sha256) | [logs](runs/shearz_1/archive/logs) |
| [b2q_1](runs/b2q_1/verified.json) | 8494256 | COMPLETED | 1847 | used | [bc5712e95c](runs/b2q_1/archive/MANIFEST.sha256) | [logs](runs/b2q_1/archive/logs) |
| [b2q_2](runs/b2q_2/verified.json) | 8494295 | COMPLETED | 2336 | used | [25b26c5bcb](runs/b2q_2/archive/MANIFEST.sha256) | [logs](runs/b2q_2/archive/logs) |
| [b3q_1](runs/b3q_1/verified.json) | 8494258 | COMPLETED | 2088 | used | [bc5712e95c](runs/b3q_1/archive/MANIFEST.sha256) | [logs](runs/b3q_1/archive/logs) |
| [easyq_1](runs/easyq_1/verified.json) | 8494259 | COMPLETED | 1204 | used | [bc5712e95c](runs/easyq_1/archive/MANIFEST.sha256) | [logs](runs/easyq_1/archive/logs) |
| [hardq_1](runs/hardq_1/verified.json) | 8494254 | COMPLETED | 4023 | used | [bc5712e95c](runs/hardq_1/archive/MANIFEST.sha256) | [logs](runs/hardq_1/archive/logs) |
| [hardq_2](runs/hardq_2/verified.json) | 8494480 | COMPLETED | 5212 | used | [2d6202d91e](runs/hardq_2/archive/MANIFEST.sha256) | [logs](runs/hardq_2/archive/logs) |
| [landauq_1](runs/landauq_1/verified.json) | 8494253 | COMPLETED | 1766 | used | [bc5712e95c](runs/landauq_1/archive/MANIFEST.sha256) | [logs](runs/landauq_1/archive/logs) |
| [shearq_1](runs/shearq_1/verified.json) | 8494257 | COMPLETED | 2299 | used | [bc5712e95c](runs/shearq_1/archive/MANIFEST.sha256) | [logs](runs/shearq_1/archive/logs) |
| [streamq_1](runs/streamq_1/verified.json) | 8494255 | COMPLETED | 1797 | used | [bc5712e95c](runs/streamq_1/archive/MANIFEST.sha256) | [logs](runs/streamq_1/archive/logs) |

| Attempt | Admitted | Rejected | Samples | Double replay maximum | Local maximum | Swap minimum | Shift minimum | Affinity warnings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b2_1 | 116 | 0 | 274 | 8.42e-15 | 1.39e-17 | 0.492 | 0.312 | 0 |
| b3_1 | 60 | 0 | 138 | 2.74e-15 | 4.16e-17 | 0.512 | 0.287 | 0 |
| b3x_1 | 39 | 0 | 171 | 3.25e-15 | 4.16e-17 | 0.434 | 0.287 | 0 |
| easy_1 | 180 | 0 | 437 | 6.38e-16 | 2.78e-17 | 0.847 | 0.163 | 0 |
| easyx_1 | 105 | 0 | 240 | 5.24e-16 | 2.78e-17 | 0.847 | 0.163 | 0 |
| hard_1 | 81 | 50 | 180 | 6.78e-15 | 5.55e-17 | 1.18 | 0.502 | 0 |
| landau_2 | 81 | 12 | 197 | 1.19e-14 | 1.39e-17 | 0.0335 | 1.35 | 0 |
| shear_1 | 198 | 2 | 470 | 8.77e-16 | 2.78e-17 | 0.235 | 0.043 | 0 |
| shearx_1 | 156 | 4 | 348 | 5.67e-16 | 2.78e-17 | 0.278 | 0.043 | 0 |
| stream_2 | 95 | 12 | 231 | 8.76e-15 | 5.55e-17 | 0.0107 | 7.35 | 0 |
| b2s_1 | 205 | 0 | 472 | 1.26e-14 | 2.22e-16 | 0.04 | 0.0134 | 0 |
| b3s_1 | 143 | 0 | 314 | 2.59e-15 | 1.11e-16 | 0.444 | 0.0355 | 0 |
| easys_1 | 343 | 1 | 774 | 1.89e-15 | 3.33e-16 | 0.251 | 0.00131 | 0 |
| hards_1 | 233 | 82 | 510 | 2.91e-14 | 2.22e-16 | 0.575 | 0.0767 | 0 |
| landaus_1 | 116 | 84 | 272 | 5.06e-12 | 3.33e-16 | 0.000448 | 6.68e-06 | 0 |
| shears_1 | 394 | 1 | 907 | 3.23e-14 | 5.55e-17 | 0.272 | 0.000868 | 0 |
| streams_1 | 147 | 56 | 332 | 1.19e-12 | 1.67e-16 | 0.0189 | 0.779 | 0 |
| cal_1 | 14 | 0 | 42 | 7.96e-16 | 2.17e-19 | 1.2 | 0.167 | 0 |
| landauz_1 | 36 | 58 | 75 | 1.15e-12 | 2.22e-16 | 0.000448 | 6.68e-06 | 0 |
| shearz_1 | 119 | 1 | 242 | 1.31e-14 | 5.55e-17 | 0.271 | 0.000805 | 0 |
| b2q_1 | 192 | 1 | 1024 | 6.69e-15 | 1.39e-17 | 0.326 | 0.371 | 0 |
| b2q_2 | 314 | 1 | 1512 | 6.69e-15 | 2.78e-17 | 0.25 | 0.301 | 0 |
| b3q_1 | 145 | 1 | 712 | 2.77e-15 | 2.78e-17 | 0.66 | 0.321 | 0 |
| easyq_1 | 208 | 0 | 976 | 2.91e-15 | 5.55e-17 | 1.16 | 0.172 | 0 |
| hardq_1 | 226 | 13 | 1032 | 4e-14 | 1.11e-16 | 1.26 | 0.588 | 0 |
| hardq_2 | 321 | 65 | 1444 | 2.81e-14 | 5.55e-17 | 1.26 | 0.588 | 0 |
| landauq_1 | 171 | 0 | 764 | 2.69e-11 | 4.16e-17 | 0.0761 | 1.39 | 0 |
| shearq_1 | 383 | 0 | 1736 | 4.25e-14 | 1.39e-17 | 0.226 | 0.0682 | 0 |
| streamq_1 | 183 | 0 | 852 | 1.3e-11 | 2.08e-17 | 0.0729 | 9.45 | 0 |

### Burgers 2D

#### Native grid

![Burgers 2D historical native](figures/b2-native.png)

![Burgers 2D historical native snapshots](figures/b2-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 65,536 | CC | 256 | 27 | newton 2.04, bicgstab 7.7 | 26.165 | 0.2701% | 0.333% | 0 | 0 | met |
| 512 | 262,144 | CC | 512 | 27 | newton 2.04, bicgstab 7.63 | 36.391 | 0.2701% | 0.332% | 0 | 0 | met |
| 512 | 262,144 | UB | 512 | 100 | newton 2.01, bicgstab 6.25 | 110.18 | 0.5291% | 1.597% | 1 | 1 | met |
| 1024 | 1,048,576 | CC | 1024 | 27 | newton 2.04, bicgstab 7.63 | 75.635 | 0.2701% | 0.3317% | 0 | 0 | met |
| 1024 | 1,048,576 | UB | 1024 | 100 | newton 2.01, bicgstab 6.26 | 229.82 | 0.4388% | 1.075% | 1 | 0 | met |
| 2048† | 4,194,304 | CC | 2048 | 27 | newton 2.04, bicgstab 7.63 | 265.41 | 0.2701% | 0.3317% | 0 | 0 | met |
| 2048† | 4,194,304 | UB | 2048 | 100 | newton 2.01, bicgstab 6.26 | 809.64 | 0.4102% | 0.8515% | 0 | 0 | met |
| 4096† | 16,777,216 | CC | 4096 | 27 | newton 2.04, bicgstab 7.59 | 1128 | 0.2701% | 0.3316% | 0 | 0 | met |
| 4096† | 16,777,216 | UB | 4096 | 100 | newton 2.01, bicgstab 6.26 | 3422.3 | 0.4004% | 0.7448% | 0 | 0 | met |
| 8192† | 67,108,864 | CC | 8192 | 27 | newton 2.04, bicgstab 7.59 | 4692.8 | 0.2701% | 0.3316% | 0 | 0 | met |
| 8192† | 67,108,864 | UB | 8192 | 100 | newton 2.01, bicgstab 6.26 | 14211 | 0.3968% | 0.6936% | 0 | 0 | met |
| 16384† | 268,435,456 | CC | 16384 | 27 | newton 2.04, bicgstab 7.59 | 20882 | 0.2701% | 0.3316% | 0 | 0 | met |
| 16384† | 268,435,456 | UB | 16384 | 100 | newton 2.01, bicgstab 6.25 | 62946 | 0.3953% | 0.6687% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| CC all | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8365 | 0.8341 to 0.8437 |
| UB all | 512, 1024, 2048, 4096, 8192, 16384 | 0.9389 | 0.9363 to 0.9465 |

#### Earlier step count

![Burgers 2D historical continuity](figures/b2-continuity.png)

![Burgers 2D historical continuity snapshots](figures/b2-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 65,536 | CC | 256 | 27 | newton 2.04, bicgstab 7.7 | 26.165 | 0.2701% | 0.333% | 0 | 0 | met |
| 256 | 65,536 | UB | 256 | 25 | newton 2.08, bicgstab 9.4 | 28.936 | 1.668% | 3.845% | 2 | 0 | above |
| 512 | 262,144 | CC | 512 | 27 | newton 2.04, bicgstab 7.63 | 36.391 | 0.2701% | 0.332% | 0 | 0 | met |
| 512 | 262,144 | UB | 512 | 25 | newton 2.08, bicgstab 9.48 | 40.403 | 1.566% | 3.075% | 2 | 0 | above |
| 1024 | 1,048,576 | CC | 1024 | 27 | newton 2.04, bicgstab 7.63 | 75.635 | 0.2701% | 0.3317% | 0 | 0 | met |
| 1024 | 1,048,576 | UB | 1024 | 25 | newton 2.08, bicgstab 9.56 | 85.818 | 1.532% | 2.703% | 2 | 0 | above |
| 2048† | 4,194,304 | CC | 2048 | 27 | newton 2.04, bicgstab 7.63 | 265.41 | 0.2701% | 0.3317% | 0 | 0 | met |
| 2048† | 4,194,304 | UB | 2048 | 25 | newton 2.08, bicgstab 9.56 | 306.09 | 1.519% | 2.523% | 2 | 0 | above |
| 4096† | 16,777,216 | CC | 4096 | 27 | newton 2.04, bicgstab 7.59 | 1128 | 0.2701% | 0.3316% | 0 | 0 | met |
| 4096† | 16,777,216 | UB | 4096 | 25 | newton 2.08, bicgstab 9.52 | 1299.1 | 1.514% | 2.435% | 2 | 0 | above |
| 8192† | 67,108,864 | CC | 8192 | 27 | newton 2.04, bicgstab 7.59 | 4692.8 | 0.2701% | 0.3316% | 0 | 0 | met |
| 8192† | 67,108,864 | UB | 8192 | 25 | newton 2.08, bicgstab 9.52 | 5401.8 | 1.512% | 2.391% | 2 | 0 | above |
| 16384† | 268,435,456 | CC | 16384 | 27 | newton 2.04, bicgstab 7.59 | 20882 | 0.2701% | 0.3316% | 0 | 0 | met |
| 16384† | 268,435,456 | UB | 16384 | 25 | newton 2.08, bicgstab 9.52 | 24061 | 1.511% | 2.37% | 2 | 0 | above |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| CC all | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8365 | 0.8341 to 0.8437 |
| UB all | 256, 512, 1024, 2048, 4096, 8192, 16384 | 0.8419 | 0.8375 to 0.8724 |

| Reason | Method | Output n |
| --- | --- | --- |
| source larger than output | UB | 256 |
| no eligible native schedule | UB | 256 |
| native and continuity budget cap | CC | 32768, 65536 |
| native and continuity budget cap | UB | 32768, 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 65536 | 64 | CC | projected memory | dense output 206.2 + initial field 3.38e-05 + coarse fields 0.0002028 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.000676 | 274.89 |
| 65536 | 512 | UB | projected memory | dense output 206.2 + initial field 0.002105 + coarse fields 0.01263 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.04211 | 274.94 |
| 65536 | 65536 | Model | projected memory | dense output 206.2 + initial field 34.36 + tile allowance 3.221 | 243.75 |

### Burgers 3D

These within-job comparisons use the original direct decoder and qualifying native CC runs.

| n | Direct ms | Model median / worst* | CC | CC n | CC ms | CC median / worst* | Direct / CC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 794.75 | 0.4042% / 0.6668% | native | 128 | 105.1 | 0.9724% / 1.122% | 7.56× |
| 256† | 6386.4 | 0.4042% / 0.6668% | native | 256 | 733 | 0.9618% / 1.106% | 8.71× |
| 512† | 50661 | 0.4042% / 0.6668% | native | 512 | 5882 | 0.9592% / 1.102% | 8.61× |

#### Native grid

![Burgers 3D historical native](figures/b3-native.png)

![Burgers 3D historical native snapshots](figures/b3-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 128 | 17 | newton 2.29, bicgstab 7.59 | 105.1 | 0.9724% | 1.122% | 1 | 0 | met |
| 256† | 16,777,216 | CC | 256 | 17 | newton 2.29, bicgstab 7.59 | 733 | 0.9618% | 1.106% | 1 | 0 | met |
| 512† | 134,217,728 | CC | 512 | 17 | newton 2.29, bicgstab 7.59 | 5882 | 0.9592% | 1.102% | 1 | 0 | met |
| 512† | 134,217,728 | UB | 512 | 50 | newton 2, bicgstab 6.54 | 14821 | 0.9108% | 1.01% | 1 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| CC all | 128, 256, 512 | 0.9678 | 0.9670 to 0.9700 |
| UB all | — | — | too few sizes |

#### Earlier step count

![Burgers 3D historical continuity](figures/b3-continuity.png)

![Burgers 3D historical continuity snapshots](figures/b3-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 128 | 27 | newton 2, bicgstab 6.63 | 144.69 | 0.3429% | 0.3912% | 0 | 0 | met |
| 128 | 2,097,152 | UB | 128 | 25 | newton 2.16, bicgstab 7.52 | 154.93 | 1.769% | 1.835% | 3 | 0 | above |
| 256† | 16,777,216 | CC | 256 | 27 | newton 2, bicgstab 6.63 | 1027.7 | 0.3319% | 0.3745% | 0 | 0 | met |
| 256† | 16,777,216 | UB | 256 | 25 | newton 2.16, bicgstab 7.6 | 1112 | 1.755% | 1.974% | 3 | 0 | above |
| 512† | 134,217,728 | CC | 512 | 27 | newton 2, bicgstab 6.63 | 8088.5 | 0.3291% | 0.3704% | 0 | 0 | met |
| 512† | 134,217,728 | UB | 512 | 25 | newton 2.16, bicgstab 7.6 | 8785.4 | 1.78% | 2.062% | 3 | 0 | above |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| CC all | 128, 256, 512 | 0.9675 | 0.9672 to 0.9696 |
| UB all | 128, 256, 512 | 0.9709 | 0.9682 to 0.9736 |

| Reason | Method | Output n |
| --- | --- | --- |
| no eligible coarse source | UB | — |
| no eligible native schedule | UB | 128, 256, 1024 |
| no eligible native schedule | CC | 1024 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1024 | CC, UB | projected memory | dense output 51.69 + initial field 8.615 + solver workspace estimate 172.3 | 232.61 |

### Navier–Stokes 2D · vortex pair

#### Native grid

![Navier–Stokes 2D · vortex pair historical native](figures/easy-native.png)

![Navier–Stokes 2D · vortex pair historical native snapshots](figures/easy-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 65,536 | Spectral | 256 | 10 | direct | 1.8415 | 0.5915% | 2.269% | 1 | 1 | met |
| 256† | 65,536 | FD-FFT | 256 | 10 | pressure 0, viscous 0 | 2.2107 | 0.5862% | 2.044% | 1 | 1 | met |
| 256† | 65,536 | FD MG-PCG | 256 | 10 | pressure 7.1, viscous 5 | 13.855 | 0.5862% | 2.044% | 1 | 1 | met |
| 256† | 65,536 | FD CG | 256 | 10 | pressure 243, viscous 21 | 81.301 | 0.5862% | 2.044% | 1 | 1 | met |
| 512† | 262,144 | Spectral | 512 | 10 | direct | 2.4306 | 0.5915% | 2.269% | 1 | 1 | met |
| 512† | 262,144 | FD-FFT | 512 | 10 | pressure 0, viscous 0 | 2.7089 | 0.5901% | 2.21% | 1 | 1 | met |
| 512† | 262,144 | FD MG-PCG | 512 | 10 | pressure 7.1, viscous 5.9 | 19.787 | 0.5901% | 2.21% | 1 | 1 | met |
| 512† | 262,144 | FD CG | 512 | 10 | pressure 490, viscous 42.5 | 166.15 | 0.5901% | 2.21% | 1 | 1 | met |
| 1024† | 1,048,576 | Spectral | 1024 | 10 | direct | 5.1158 | 0.5915% | 2.269% | 1 | 1 | met |
| 1024† | 1,048,576 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.4259 | 0.5911% | 2.254% | 1 | 1 | met |
| 1024† | 1,048,576 | FD MG-PCG | 1024 | 10 | pressure 7.2, viscous 6 | 37.896 | 0.5911% | 2.254% | 1 | 1 | met |
| 1024† | 1,048,576 | FD CG | 1024 | 10 | pressure 986, viscous 86 | 593.46 | 0.5911% | 2.254% | 1 | 1 | met |
| 2048† | 4,194,304 | Spectral | 2048 | 10 | direct | 16.404 | 0.5915% | 2.269% | 1 | 1 | met |
| 2048† | 4,194,304 | FD-FFT | 2048 | 10 | pressure 0, viscous 0 | 17.504 | 0.5914% | 2.265% | 1 | 1 | met |
| 2048† | 4,194,304 | FD MG-PCG | 2048 | 10 | pressure 7.3, viscous 6 | 104.73 | 0.5914% | 2.265% | 1 | 1 | met |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.371 | 0.5915% | 2.269% | 1 | 1 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.38 | 0.5914% | 2.268% | 1 | 1 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.59 | 0.5915% | 2.269% | 1 | 1 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.65 | 0.5915% | 2.269% | 1 | 1 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | 256, 512, 1024, 2048, 4096, 8192 | 0.7336 | 0.7329 to 0.7336 |
| FD-FFT all | 256, 512, 1024, 2048, 4096, 8192 | 0.7129 | 0.7088 to 0.7194 |
| FD MG-PCG all | 256, 512, 1024, 2048 | 0.4846 | 0.4699 to 0.4875 |
| FD CG all | 256, 512, 1024 | 0.7170 | 0.7164 to 0.7268 |

#### Earlier step count

![Navier–Stokes 2D · vortex pair historical continuity](figures/easy-continuity.png)

![Navier–Stokes 2D · vortex pair historical continuity snapshots](figures/easy-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256† | 65,536 | Spectral | 256 | 640 | direct | 30.236 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 256† | 65,536 | FD-FFT | 256 | 640 | pressure 0, viscous 0 | 53.316 | 0.02922% | 0.02927% | 0 | 0 | met |
| 256† | 65,536 | FD MG-PCG | 256 | 640 | pressure 5, viscous 2 | 432.7 | 0.02922% | 0.02927% | 0 | 0 | met |
| 256† | 65,536 | FD CG | 256 | 640 | pressure 211, viscous 2 | 3967.4 | 0.02922% | 0.02927% | 0 | 0 | met |
| 512† | 262,144 | Spectral | 512 | 640 | direct | 53.269 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 512† | 262,144 | FD-FFT | 512 | 640 | pressure 0, viscous 0 | 84.642 | 0.007278% | 0.007286% | 0 | 0 | met |
| 512† | 262,144 | FD MG-PCG | 512 | 640 | pressure 5.35, viscous 2 | 629.71 | 0.007278% | 0.007287% | 0 | 0 | met |
| 512† | 262,144 | FD CG | 512 | 640 | pressure 426, viscous 2.52 | 7985.5 | 0.007278% | 0.007287% | 0 | 0 | met |
| 1024† | 1,048,576 | Spectral | 1024 | 640 | direct | 185.47 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 1024† | 1,048,576 | FD-FFT | 1024 | 640 | pressure 0, viscous 0 | 250.13 | 0.001795% | 0.001799% | 0 | 0 | met |
| 1024† | 1,048,576 | FD MG-PCG | 1024 | 640 | pressure 5.92, viscous 2 | 1265.6 | 0.001796% | 0.001799% | 0 | 0 | met |
| 1024† | 1,048,576 | FD CG | 1024 | 640 | pressure 861, viscous 4.24 | 28037 | 0.001796% | 0.001799% | 0 | 0 | met |
| 2048† | 4,194,304 | Spectral | 2048 | 640 | direct | 718.11 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 2048† | 4,194,304 | FD-FFT | 2048 | 640 | pressure 0, viscous 0 | 957.03 | 0.0004244% | 0.000436% | 0 | 0 | met |
| 2048† | 4,194,304 | FD MG-PCG | 2048 | 640 | pressure 6, viscous 2 | 3564.9 | 0.0004248% | 0.0004362% | 0 | 0 | met |
| 4096† | 16,777,216 | Spectral | 4096 | 640 | direct | 2808.1 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 640 | pressure 0, viscous 0 | 3708.1 | 9.038e-05% | 0.0001093% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 640 | direct | 11922 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 640 | pressure 0, viscous 0 | 15822 | 6.527e-05% | 9.299e-05% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | 256, 512, 1024, 2048, 4096, 8192 | 0.8890 | 0.8882 to 0.8890 |
| FD-FFT all | 256, 512, 1024, 2048, 4096, 8192 | 0.8480 | 0.8479 to 0.8488 |
| FD MG-PCG all | 256, 512, 1024, 2048 | 0.5067 | 0.5043 to 0.5108 |
| FD CG all | 256, 512, 1024 | 0.7053 | 0.7048 to 0.7055 |

| Reason | Method | Output n |
| --- | --- | --- |
| native and continuity budget cap | CG | 2048, 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | MGPCG | 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | CNAB2 | 16384, 32768, 65536 |
| native and continuity budget cap | FD-FFT | 16384, 32768, 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 32768 | 32768 | Model | projected memory | dense output 103.1 + initial field 17.18 + complex FFT and frame workspaces 85.9 | 206.16 |
| 65536 | 16 | CNAB2 | projected memory | dense output 412.3 + initial field 4.096e-06 + coarse fields 2.458e-05 + scalar-frame transfer scratch 68.72 + solver workspace estimate 6.554e-05 | 481.04 |
| 65536 | 64 | CG, FD-FFT, MGPCG | projected memory | dense output 412.3 + initial field 6.554e-05 + coarse fields 0.0003932 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.001049 | 481.04 |
| 65536 | 65536 | Model | projected memory | dense output 412.3 + initial field 68.72 + complex FFT and frame workspaces 343.6 | 824.63 |

### Navier–Stokes 2D · double shear

#### Native grid

![Navier–Stokes 2D · double shear historical native](figures/shear-native.png)

![Navier–Stokes 2D · double shear historical native snapshots](figures/shear-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 262,144 | Spectral | 512 | 10 | direct | 2.6692 | 0.7784% | 0.9889% | 0 | 0 | met |
| 512 | 262,144 | Strip | 512 | 10 | direct | 1.936 | 0.7784% | 0.9889% | 0 | 0 | met |
| 1024 | 1,048,576 | Spectral | 1024 | 10 | direct | 5.3788 | 0.7942% | 1.003% | 1 | 0 | met |
| 1024 | 1,048,576 | Strip | 1024 | 10 | direct | 2.2995 | 0.7942% | 1.003% | 1 | 0 | met |
| 1024 | 1,048,576 | FD-FFT | 1024 | 10 | pressure 0, viscous 0 | 5.3133 | 0.993% | 1.139% | 1 | 0 | met |
| 1024 | 1,048,576 | FD MG-PCG | 1024 | 10 | pressure 6.4, viscous 4 | 28.189 | 0.993% | 1.139% | 1 | 0 | met |
| 1024 | 1,048,576 | FD CG | 1024 | 10 | pressure 433, viscous 5 | 217.09 | 0.993% | 1.139% | 1 | 0 | met |
| 2048† | 4,194,304 | Spectral | 2048 | 10 | direct | 16.557 | 0.7885% | 1.001% | 1 | 0 | met |
| 2048† | 4,194,304 | Strip | 2048 | 10 | direct | 3.3547 | 0.7885% | 1.001% | 1 | 0 | met |
| 2048† | 4,194,304 | FD-FFT | 2048 | 10 | pressure 0, viscous 0 | 17.34 | 0.8016% | 0.9689% | 0 | 0 | met |
| 2048† | 4,194,304 | FD MG-PCG | 2048 | 10 | pressure 6.8, viscous 4 | 80.151 | 0.8019% | 0.9697% | 0 | 0 | met |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.478 | 0.7884% | 1.001% | 1 | 0 | met |
| 4096† | 16,777,216 | Strip | 4096 | 10 | direct | 9.4351 | 0.7884% | 1.001% | 1 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.463 | 0.7835% | 0.9855% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.45 | 0.7884% | 1.001% | 1 | 0 | met |
| 8192† | 67,108,864 | Strip | 8192 | 10 | direct | 35.087 | 0.7884% | 1.001% | 1 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.44 | 0.7864% | 0.9965% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | 512, 1024, 2048, 4096, 8192 | 0.8360 | 0.8323 to 0.8460 |
| Strip all | 512, 1024, 2048, 4096, 8192 | 0.5198 | 0.5140 to 0.5542 |
| FD-FFT all | 1024, 2048, 4096, 8192 | 0.9408 | 0.9378 to 0.9418 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

#### Earlier step count

![Navier–Stokes 2D · double shear historical continuity](figures/shear-continuity.png)

![Navier–Stokes 2D · double shear historical continuity snapshots](figures/shear-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 65,536 | Spectral | 256 | 800 | direct | 37.768 | 2.139% | 2.145% | 3 | 0 | above |
| 256 | 65,536 | Strip | 256 | 800 | direct | 27.027 | 2.139% | 2.145% | 3 | 0 | above |
| 256 | 65,536 | FD-FFT | 256 | 800 | pressure 0, viscous 0 | 66.088 | 4.892% | 5.094% | 3 | 0 | above |
| 256 | 65,536 | FD MG-PCG | 256 | 800 | pressure 4.86, viscous 3 | 617.17 | 4.892% | 5.094% | 3 | 0 | above |
| 256 | 65,536 | FD CG | 256 | 800 | pressure 96.3, viscous 2 | 2318.7 | 4.892% | 5.094% | 3 | 0 | above |
| 512 | 262,144 | Spectral | 512 | 800 | direct | 67.495 | 0.2507% | 0.2655% | 0 | 0 | met |
| 512 | 262,144 | Strip | 512 | 800 | direct | 29.703 | 0.2507% | 0.2655% | 0 | 0 | met |
| 512 | 262,144 | FD-FFT | 512 | 800 | pressure 0, viscous 0 | 105.4 | 1.991% | 2.067% | 3 | 0 | above |
| 512 | 262,144 | FD MG-PCG | 512 | 800 | pressure 4.92, viscous 3 | 867.26 | 1.991% | 2.067% | 3 | 0 | above |
| 512 | 262,144 | FD CG | 512 | 800 | pressure 164, viscous 2 | 3931.8 | 1.991% | 2.067% | 3 | 0 | above |
| 1024 | 1,048,576 | Spectral | 1024 | 800 | direct | 231.1 | 0.003599% | 0.004034% | 0 | 0 | met |
| 1024 | 1,048,576 | Strip | 1024 | 800 | direct | 43.048 | 0.003599% | 0.004034% | 0 | 0 | met |
| 1024 | 1,048,576 | FD-FFT | 1024 | 800 | pressure 0, viscous 0 | 312.36 | 0.5959% | 0.6356% | 0 | 0 | met |
| 1024 | 1,048,576 | FD MG-PCG | 1024 | 800 | pressure 5, viscous 2 | 1440.3 | 0.5959% | 0.6357% | 0 | 0 | met |
| 1024 | 1,048,576 | FD CG | 1024 | 800 | pressure 306, viscous 2 | 12206 | 0.5959% | 0.6356% | 0 | 0 | met |
| 2048† | 4,194,304 | Spectral | 2048 | 800 | direct | 896.76 | 8.061e-05% | 9.836e-05% | 0 | 0 | met |
| 2048† | 4,194,304 | Strip | 2048 | 800 | direct | 114.16 | 8.061e-05% | 9.836e-05% | 0 | 0 | met |
| 2048† | 4,194,304 | FD-FFT | 2048 | 800 | pressure 0, viscous 0 | 1193.7 | 0.1671% | 0.1682% | 0 | 0 | met |
| 2048† | 4,194,304 | FD MG-PCG | 2048 | 800 | pressure 5, viscous 2 | 4065.4 | 0.1671% | 0.1682% | 0 | 0 | met |
| 4096† | 16,777,216 | Spectral | 4096 | 800 | direct | 3505.2 | 8.062e-05% | 9.832e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | Strip | 4096 | 800 | direct | 435.73 | 8.062e-05% | 9.832e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 800 | pressure 0, viscous 0 | 4634.1 | 0.0424% | 0.04348% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 800 | direct | 14902 | nonfinite | nonfinite | — | — | nonfinite |
| 8192† | 67,108,864 | Strip | 8192 | 800 | direct | 1804.1 | nonfinite | nonfinite | — | — | nonfinite |
| 8192† | 67,108,864 | FD-FFT | 8192 | 800 | pressure 0, viscous 0 | 19743 | 0.01064% | 0.01096% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | 256, 512, 1024, 2048, 4096 | 0.8402 | 0.8394 to 0.8402 |
| Strip all | 256, 512, 1024, 2048, 4096 | 0.4982 | 0.4978 to 0.4982 |
| FD-FFT all | 256, 512, 1024, 2048, 4096, 8192 | 0.8489 | 0.8489 to 0.8490 |
| FD MG-PCG all | 256, 512, 1024, 2048 | 0.4445 | 0.4444 to 0.4799 |
| FD CG all | 256, 512, 1024 | 0.5991 | 0.5940 to 0.6026 |

| Reason | Method | Output n |
| --- | --- | --- |
| source larger than output | CNAB2 | 256 |
| source larger than output | Strip | 256 |
| source larger than output | FD-FFT | 256, 512 |
| source larger than output | MGPCG | 256, 512 |
| source larger than output | CG | 256, 512 |
| no eligible native schedule | CNAB2 | 256 |
| no eligible native schedule | Strip | 256 |
| no eligible native schedule | FD-FFT | 256, 512 |
| no eligible native schedule | MGPCG | 256, 512 |
| no eligible native schedule | CG | 256, 512 |
| native and continuity budget cap | CG | 2048, 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | MGPCG | 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | CNAB2 | 16384, 32768, 65536 |
| native and continuity budget cap | Strip | 16384, 32768, 65536 |
| native and continuity budget cap | FD-FFT | 16384, 32768, 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 32768 | 32768 | Model | projected memory | dense output 103.1 + initial field 17.18 + complex FFT and frame workspaces 17.18 | 137.44 |
| 65536 | 512 | CNAB2, Strip | projected memory | dense output 412.3 + initial field 0.004194 + coarse fields 0.02517 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.06711 | 481.13 |
| 65536 | 1024 | CG, FD-FFT, MGPCG | projected memory | dense output 412.3 + initial field 0.01678 + coarse fields 0.1007 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.2684 | 481.42 |
| 65536 | 65536 | Model | projected memory | dense output 412.3 + initial field 68.72 + complex FFT and frame workspaces 68.72 | 549.76 |

### Navier–Stokes 3D · family B

#### Native grid

![Navier–Stokes 3D · family B historical native](figures/hard-native.png)

![Navier–Stokes 3D · family B historical native snapshots](figures/hard-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | Spectral | 128 | 80 | direct | 131.34 | 0.1262% | 3.783% | 1 | 1 | met |
| 256† | 16,777,216 | Spectral | 256 | 160 | direct | 1931.1 | 0.03023% | 0.03951% | 0 | 0 | met |
| 256† | 16,777,216 | FD-FFT | 256 | 80 | pressure 0, viscous 0 | 664.7 | nonfinite | nonfinite | — | — | nonfinite |
| 256† | 16,777,216 | FD MG-PCG | 256 | 80 | pressure 8.03, viscous 3.83 | 2864.7 | 0.289% | 2.131e+142% | 1 | 1 | error above unity |
| 512† | 134,217,728 | FD-FFT | 512 | 160 | pressure 0, viscous 0 | 10909 | 0.07186% | 0.07205% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| FD-FFT all | — | — | too few sizes |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

#### Earlier step count

![Navier–Stokes 3D · family B historical continuity](figures/hard-continuity.png)

![Navier–Stokes 3D · family B historical continuity snapshots](figures/hard-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | Spectral | 128 | 160 | direct | 258.35 | 0.03053% | 0.03978% | 0 | 0 | met |
| 128 | 2,097,152 | FD-FFT | 128 | 160 | pressure 0, viscous 0 | 187.23 | 1.234% | 1.25% | 3 | 0 | above |
| 128 | 2,097,152 | FD MG-PCG | 128 | 160 | pressure 7.81, viscous 3 | 760.01 | 1.234% | 1.25% | 3 | 0 | above |
| 128 | 2,097,152 | FD CG | 128 | 160 | pressure 163, viscous 3 | 2338.6 | 1.234% | 1.25% | 3 | 0 | above |
| 256† | 16,777,216 | Spectral | 256 | 160 | direct | 1931.1 | 0.03023% | 0.03951% | 0 | 0 | met |
| 256† | 16,777,216 | FD-FFT | 256 | 160 | pressure 0, viscous 0 | 1323.1 | 0.2993% | 0.3025% | 0 | 0 | met |
| 256† | 16,777,216 | FD MG-PCG | 256 | 160 | pressure 8.01, viscous 3 | 5053.2 | 0.2993% | 0.3025% | 0 | 0 | met |
| 512† | 134,217,728 | Spectral | 512 | 160 | direct | 14516 | nonfinite | nonfinite | — | — | nonfinite |
| 512† | 134,217,728 | FD-FFT | 512 | 160 | pressure 0, viscous 0 | 10909 | 0.07186% | 0.07205% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| FD-FFT all | 128, 256, 512 | 0.9774 | 0.9774 to 0.9774 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| no eligible coarse source | CG | — |
| source larger than output | FD-FFT | 128 |
| source larger than output | MGPCG | 128 |
| no eligible native schedule | FD-FFT | 128, 1024 |
| no eligible native schedule | MGPCG | 128 |
| no eligible native schedule | CG | 128 |
| native and continuity budget cap | CG | 256, 512, 1024 |
| no eligible native schedule | CNAB2 | 512, 1024 |
| native and continuity budget cap | MGPCG | 512, 1024 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 1024 | 64 | CNAB2 | projected memory | dense output 154.6 + initial field 0.006291 + coarse fields 0.03775 + scalar-frame transfer scratch 17.18 + solver workspace estimate 0.08808 | 171.93 |
| 1024 | 256 | FD-FFT, MGPCG | projected memory | dense output 154.6 + initial field 0.4027 + coarse fields 2.416 + scalar-frame transfer scratch 17.18 + solver workspace estimate 5.637 | 180.25 |
| 1024 | 1024 | CNAB2, FD-FFT | projected memory | dense output 154.6 + initial field 25.77 + solver workspace estimate 360.8 | 541.17 |
| 1024 | 1024 | Head, Span | projected memory | dense output 154.6 + initial field 25.77 + three complex frame workspaces 154.6 | 335.01 |

### Vlasov–Poisson 4D · Landau

#### Native grid

![Vlasov–Poisson 4D · Landau historical native](figures/landau-native.png)

![Vlasov–Poisson 4D · Landau historical native snapshots](figures/landau-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 64 | direct | 14.498 | 0.555% | 0.5875% | 0 | 0 | met |
| 64† | 16,777,216 | Spectral Strang | 64 | 64 | direct | 151.42 | 0.555% | 0.5875% | 0 | 0 | met |
| 96† | 84,934,656 | Spectral Strang | 96 | 64 | direct | 783.8 | 0.555% | 0.5875% | 0 | 0 | met |
| 96† | 84,934,656 | Centered Strang | 96 | 64 | direct | 783.07 | 0.8373% | 0.845% | 0 | 0 | met |
| 128† | 268,435,456 | Spectral Strang | 128 | 64 | direct | 2228.6 | 0.555% | 0.5875% | 0 | 0 | met |
| 128† | 268,435,456 | Centered Strang | 128 | 64 | direct | 2228.7 | 0.49% | 0.5036% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 160 | 64 | direct | 5416.4 | 0.555% | 0.5875% | 0 | 0 | met |
| 160† | 655,360,000 | Centered Strang | 160 | 64 | direct | 5416.5 | 0.468% | 0.4997% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 192 | 64 | direct | 11241 | 0.555% | 0.5875% | 0 | 0 | met |
| 192† | 1,358,954,496 | Centered Strang | 192 | 64 | direct | 11241 | 0.4835% | 0.5162% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral Strang below 192 | 32, 64, 96, 128, 160 | 0.9229 | 0.9228 to 0.9234 |
| Spectral Strang 192 and up | — | — | too few sizes |
| Centered Strang below 192 | 96, 128, 160 | 0.9447 | 0.9446 to 0.9447 |
| Centered Strang 192 and up | — | — | too few sizes |

#### Earlier step count

![Vlasov–Poisson 4D · Landau historical continuity](figures/landau-continuity.png)

![Vlasov–Poisson 4D · Landau historical continuity snapshots](figures/landau-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 64 | direct | 14.498 | 0.555% | 0.5875% | 0 | 0 | met |
| 32 | 1,048,576 | Centered Strang | 32 | 64 | direct | 14.621 | 8.459% | 8.48% | 3 | 0 | above |
| 64† | 16,777,216 | Spectral Strang | 64 | 64 | direct | 151.42 | 0.555% | 0.5875% | 0 | 0 | met |
| 64† | 16,777,216 | Centered Strang | 64 | 64 | direct | 151.27 | 1.994% | 1.996% | 3 | 0 | above |
| 96† | 84,934,656 | Spectral Strang | 96 | 64 | direct | 783.8 | 0.555% | 0.5875% | 0 | 0 | met |
| 96† | 84,934,656 | Centered Strang | 96 | 64 | direct | 783.07 | 0.8373% | 0.845% | 0 | 0 | met |
| 128† | 268,435,456 | Spectral Strang | 128 | 64 | direct | 2228.6 | 0.555% | 0.5875% | 0 | 0 | met |
| 128† | 268,435,456 | Centered Strang | 128 | 64 | direct | 2228.7 | 0.49% | 0.5036% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 160 | 64 | direct | 5416.4 | 0.555% | 0.5875% | 0 | 0 | met |
| 160† | 655,360,000 | Centered Strang | 160 | 64 | direct | 5416.5 | 0.468% | 0.4997% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 192 | 64 | direct | 11241 | 0.555% | 0.5875% | 0 | 0 | met |
| 192† | 1,358,954,496 | Centered Strang | 192 | 64 | direct | 11241 | 0.4835% | 0.5162% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral Strang below 192 | 32, 64, 96, 128, 160 | 0.9229 | 0.9228 to 0.9234 |
| Spectral Strang 192 and up | — | — | too few sizes |
| Centered Strang below 192 | 32, 64, 96, 128, 160 | 0.9216 | 0.9212 to 0.9230 |
| Centered Strang 192 and up | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| source larger than output | Centered | 32, 64 |
| no eligible native schedule | Centered | 32, 64, 224, 256, 288, 320 |
| no eligible native schedule | Strang | 224, 256, 288, 320 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 224 | 224 | Centered, Strang | projected memory | dense output 40.28 + solver workspace estimate 201.4 | 241.69 |
| 256 | 256 | Centered, Strang | projected memory | dense output 68.72 + solver workspace estimate 343.6 | 412.32 |
| 288 | 288 | Centered, Strang | projected memory | dense output 110.1 + solver workspace estimate 550.4 | 660.45 |
| 320 | 32 | Strang | projected memory | dense output 167.8 + coarse fields 0.01678 + last transform input and transpose 1.049 + solver excess above transfer peak 0 | 168.84 |
| 320 | 96 | Centered | projected memory | dense output 167.8 + coarse fields 1.359 + last transform input and transpose 3.146 + solver excess above transfer peak 0 | 172.28 |
| 320 | 320 | Model | projected memory | dense output 167.8 + factors and tile allowance 2.147 | 169.92 |
| 320 | 320 | Centered, Strang | projected memory | dense output 167.8 + solver workspace estimate 838.9 | 1006.6 |

### Vlasov–Poisson 4D · two-stream

#### Native grid

![Vlasov–Poisson 4D · two-stream historical native](figures/stream-native.png)

![Vlasov–Poisson 4D · two-stream historical native snapshots](figures/stream-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 96 | direct | 20.938 | 0.5711% | 0.5816% | 0 | 0 | met |
| 64† | 16,777,216 | Spectral Strang | 64 | 96 | direct | 226.52 | 0.5687% | 0.5789% | 0 | 0 | met |
| 96† | 84,934,656 | Spectral Strang | 96 | 96 | direct | 1177 | 0.5687% | 0.5788% | 0 | 0 | met |
| 128† | 268,435,456 | Spectral Strang | 128 | 96 | direct | 3352.2 | 0.5687% | 0.5788% | 0 | 0 | met |
| 128† | 268,435,456 | Centered Strang | 128 | 48 | direct | 1706.9 | 0.7458% | 0.7729% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 160 | 96 | direct | 8043.1 | 0.5687% | 0.5788% | 0 | 0 | met |
| 160† | 655,360,000 | Centered Strang | 160 | 64 | direct | 5412.9 | 0.3543% | 0.3552% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 192 | 96 | direct | 17017 | 0.5687% | 0.5788% | 0 | 0 | met |
| 192† | 1,358,954,496 | Centered Strang | 192 | 64 | direct | 11448 | 0.5716% | 0.5901% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral Strang below 192 | 32, 64, 96, 128, 160 | 0.9278 | 0.9266 to 0.9311 |
| Spectral Strang 192 and up | — | — | too few sizes |
| Centered Strang below 192 | — | — | too few sizes |
| Centered Strang 192 and up | — | — | too few sizes |

#### Earlier step count

![Vlasov–Poisson 4D · two-stream historical continuity](figures/stream-continuity.png)

![Vlasov–Poisson 4D · two-stream historical continuity snapshots](figures/stream-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1,048,576 | Spectral Strang | 32 | 64 | direct | 14.527 | 1.293% | 1.316% | 3 | 0 | above |
| 32 | 1,048,576 | Centered Strang | 32 | 64 | direct | 14.555 | 23.31% | 23.36% | 3 | 0 | above |
| 64† | 16,777,216 | Spectral Strang | 64 | 64 | direct | 152.7 | 1.292% | 1.315% | 3 | 0 | above |
| 64† | 16,777,216 | Centered Strang | 64 | 64 | direct | 152.84 | 5.536% | 5.536% | 3 | 0 | above |
| 96† | 84,934,656 | Spectral Strang | 96 | 64 | direct | 792.08 | 1.292% | 1.315% | 3 | 0 | above |
| 96† | 84,934,656 | Centered Strang | 96 | 64 | direct | 792.01 | 1.845% | 1.873% | 3 | 0 | above |
| 128† | 268,435,456 | Spectral Strang | 128 | 64 | direct | 2255.8 | 1.292% | 1.315% | 3 | 0 | above |
| 128† | 268,435,456 | Centered Strang | 128 | 64 | direct | 2255.6 | 0.7068% | 0.7577% | 0 | 0 | met |
| 160† | 655,360,000 | Spectral Strang | 160 | 64 | direct | 5412.8 | 1.292% | 1.315% | 3 | 0 | above |
| 160† | 655,360,000 | Centered Strang | 160 | 64 | direct | 5412.9 | 0.3543% | 0.3552% | 0 | 0 | met |
| 192† | 1,358,954,496 | Spectral Strang | 192 | 64 | direct | 11449 | 1.292% | 1.315% | 3 | 0 | above |
| 192† | 1,358,954,496 | Centered Strang | 192 | 64 | direct | 11448 | 0.5716% | 0.5901% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral Strang below 192 | 32, 64, 96, 128, 160 | 0.9232 | 0.9232 to 0.9234 |
| Spectral Strang 192 and up | — | — | too few sizes |
| Centered Strang below 192 | 32, 64, 96, 128, 160 | 0.9229 | 0.9228 to 0.9233 |
| Centered Strang 192 and up | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| source larger than output | Centered | 32, 64, 96 |
| no eligible native schedule | Centered | 32, 64, 96, 224, 256, 288, 320 |
| no eligible native schedule | Strang | 224, 256, 288, 320 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 224 | 224 | Centered, Strang | projected memory | dense output 40.28 + solver workspace estimate 201.4 | 241.69 |
| 256 | 256 | Centered, Strang | projected memory | dense output 68.72 + solver workspace estimate 343.6 | 412.32 |
| 288 | 288 | Centered, Strang | projected memory | dense output 110.1 + solver workspace estimate 550.4 | 660.45 |
| 320 | 32 | Strang | projected memory | dense output 167.8 + coarse fields 0.01678 + last transform input and transpose 1.049 + solver excess above transfer peak 0 | 168.84 |
| 320 | 128 | Centered | projected memory | dense output 167.8 + coarse fields 4.295 + last transform input and transpose 4.194 + solver excess above transfer peak 0 | 176.26 |
| 320 | 320 | Model | projected memory | dense output 167.8 + factors and tile allowance 2.147 | 169.92 |
| 320 | 320 | Centered, Strang | projected memory | dense output 167.8 + solver workspace estimate 838.9 | 1006.6 |

### Navier–Stokes 2D · vortex pair · tiled

#### Native grid

![Navier–Stokes 2D · vortex pair · tiled historical native](figures/easyx-native.png)

![Navier–Stokes 2D · vortex pair · tiled historical native snapshots](figures/easyx-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.341 | 0.5915% | 2.269% | 1 | 1 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.214 | 0.5914% | 2.268% | 1 | 1 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.89 | 0.5915% | 2.269% | 1 | 1 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.31 | 0.5915% | 2.269% | 1 | 1 | met |
| 16384† | 268,435,456 | FD-FFT | 16384 | 10 | pressure 0, viscous 0 | 1122.2 | 0.5915% | 2.269% | 1 | 1 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| FD-FFT all | 4096, 8192, 16384 | 1.0375 | 1.0371 to 1.0381 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

#### Earlier step count

![Navier–Stokes 2D · vortex pair · tiled historical continuity](figures/easyx-continuity.png)

![Navier–Stokes 2D · vortex pair · tiled historical continuity snapshots](figures/easyx-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 640 | direct | 2807.6 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 640 | pressure 0, viscous 0 | 3709.3 | 9.038e-05% | 0.0001093% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 640 | direct | 11920 | 7.22e-05% | 9.768e-05% | 0 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 640 | pressure 0, viscous 0 | 15817 | 6.527e-05% | 9.299e-05% | 0 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 16384 | 640 | pressure 0, viscous 0 | 67342 | 6.959e-05% | 9.635e-05% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| FD-FFT all | 4096, 8192, 16384 | 1.0456 | 1.0456 to 1.0456 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| native and continuity budget cap | MGPCG | 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | CG | 4096, 8192, 16384, 32768, 65536 |
| no eligible native schedule | CNAB2 | 16384, 32768 |
| no eligible native schedule | FD-FFT | 32768 |
| native and continuity budget cap | CNAB2 | 65536 |
| native and continuity budget cap | FD-FFT | 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 16384 | 16384 | CNAB2 | compiled memory | dense output 25.77 + initial field 4.295 + solver workspace estimate 68.72, compiled 133.1 before reserve | 98.784 |
| 32768 | 32768 | CNAB2, FD-FFT | projected memory | dense output 103.1 + initial field 17.18 + solver workspace estimate 274.9 | 395.14 |
| 65536 | 16 | CNAB2 | projected memory | dense output 412.3 + initial field 4.096e-06 + coarse fields 2.458e-05 + scalar-frame transfer scratch 68.72 + solver workspace estimate 6.554e-05 | 481.04 |
| 65536 | 64 | CG, FD-FFT, MGPCG | projected memory | dense output 412.3 + initial field 6.554e-05 + coarse fields 0.0003932 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.001049 | 481.04 |
| 65536 | 65536 | Model | projected memory | dense output 412.3 + initial field 68.72 + slabs and Fourier coefficients 4.295 | 485.33 |

### Navier–Stokes 2D · double shear · tiled

#### Native grid

![Navier–Stokes 2D · double shear · tiled historical native](figures/shearx-native.png)

![Navier–Stokes 2D · double shear · tiled historical native snapshots](figures/shearx-native-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 10 | direct | 61.437 | 0.7884% | 1.001% | 1 | 0 | met |
| 4096† | 16,777,216 | Strip | 4096 | 10 | direct | 9.2685 | 0.7884% | 1.001% | 1 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 10 | pressure 0, viscous 0 | 63.263 | 0.7835% | 0.9855% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 10 | direct | 259.57 | 0.7884% | 1.001% | 1 | 0 | met |
| 8192† | 67,108,864 | Strip | 8192 | 10 | direct | 35.011 | 0.7884% | 1.001% | 1 | 0 | met |
| 8192† | 67,108,864 | FD-FFT | 8192 | 10 | pressure 0, viscous 0 | 266.48 | 0.7864% | 0.9965% | 0 | 0 | met |
| 16384† | 268,435,456 | Strip | 16384 | 10 | direct | 148.93 | 0.7884% | 1.001% | 1 | 0 | met |
| 16384† | 268,435,456 | FD-FFT | 16384 | 10 | pressure 0, viscous 0 | 1119.8 | 0.7879% | 0.9998% | 0 | 0 | met |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| Strip all | 4096, 8192, 16384 | 1.0015 | 1.0003 to 1.0019 |
| FD-FFT all | 4096, 8192, 16384 | 1.0364 | 1.0361 to 1.0367 |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

#### Earlier step count

![Navier–Stokes 2D · double shear · tiled historical continuity](figures/shearx-continuity.png)

![Navier–Stokes 2D · double shear · tiled historical continuity snapshots](figures/shearx-continuity-snapshots.png)

| Output n | Points | Method | Source n | Steps | Iterations/step | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096† | 16,777,216 | Spectral | 4096 | 800 | direct | 3506.2 | 8.062e-05% | 9.832e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | Strip | 4096 | 800 | direct | 435.59 | 8.062e-05% | 9.832e-05% | 0 | 0 | met |
| 4096† | 16,777,216 | FD-FFT | 4096 | 800 | pressure 0, viscous 0 | 4636.6 | 0.0424% | 0.04348% | 0 | 0 | met |
| 8192† | 67,108,864 | Spectral | 8192 | 800 | direct | 14905 | nonfinite | nonfinite | — | — | nonfinite |
| 8192† | 67,108,864 | Strip | 8192 | 800 | direct | 1803.6 | nonfinite | nonfinite | — | — | nonfinite |
| 8192† | 67,108,864 | FD-FFT | 8192 | 800 | pressure 0, viscous 0 | 19765 | 0.01064% | 0.01096% | 0 | 0 | met |
| 16384† | 268,435,456 | Strip | 16384 | 800 | direct | 7843.9 | nonfinite | nonfinite | — | — | nonfinite |
| 16384† | 268,435,456 | FD-FFT | 16384 | 800 | direct | 83857 | nonfinite | nonfinite | — | — | nonfinite |

| Series | Fitted n | $\alpha$ | Case interval |
| --- | --- | --- | --- |
| Spectral all | — | — | too few sizes |
| Strip all | — | — | too few sizes |
| FD-FFT all | — | — | too few sizes |
| FD MG-PCG all | — | — | too few sizes |
| FD CG all | — | — | too few sizes |

| Reason | Method | Output n |
| --- | --- | --- |
| native and continuity budget cap | MGPCG | 4096, 8192, 16384, 32768, 65536 |
| native and continuity budget cap | CG | 4096, 8192, 16384, 32768, 65536 |
| no eligible native schedule | CNAB2 | 16384, 32768 |
| no eligible native schedule | Strip | 32768 |
| no eligible native schedule | FD-FFT | 32768 |
| native and continuity budget cap | CNAB2 | 65536 |
| native and continuity budget cap | Strip | 65536 |
| native and continuity budget cap | FD-FFT | 65536 |

| Output n | Source n | Methods | Stop | Buffer sizes in GB | Estimate GB |
| --- | --- | --- | --- | --- | --- |
| 16384 | 16384 | CNAB2 | compiled memory | dense output 25.77 + initial field 4.295 + solver workspace estimate 68.72, compiled 133.1 before reserve | 98.784 |
| 32768 | 32768 | CNAB2, FD-FFT, Strip | projected memory | dense output 103.1 + initial field 17.18 + solver workspace estimate 274.9 | 395.14 |
| 65536 | 512 | CNAB2, Strip | projected memory | dense output 412.3 + initial field 0.004194 + coarse fields 0.02517 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.06711 | 481.13 |
| 65536 | 1024 | CG, FD-FFT, MGPCG | projected memory | dense output 412.3 + initial field 0.01678 + coarse fields 0.1007 + scalar-frame transfer scratch 68.72 + solver workspace estimate 0.2684 | 481.42 |
| 65536 | 65536 | Model | projected memory | dense output 412.3 + initial field 68.72 + slabs and Fourier coefficients 4.295 | 485.33 |

### Burgers 3D · fresh cases

Separate fresh-case replication after the original Burgers miss. It used the original cases for development. Its clocks remain separate.

| n | Direct ms | Model median / worst* | CC | CC n | CC ms | CC median / worst* | Direct / CC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 799.95 | 0.2683% / 0.5781% | coarse | 32 | 25.752 | 0.4589% / 0.5022% | 31.06× |
| 256† | 6472.3 | 0.2683% / 0.5781% | coarse | 32 | 26.537 | 0.4589% / 0.5022% | 243.90× |
| 512† | 51244 | 0.2683% / 0.5781% | coarse | 32 | 32.454 | 0.4589% / 0.5022% | 1,578.97× |
| 1024† | 408,800 | 0.2683% / 0.5781% | coarse | 32 | 78.806 | 0.4589% / 0.5022% | 5,187.43× |

| Output n | Points | Method | Source n | Steps | Iterations/step | Solve ms | Interpolate ms | Total ms | Median* | Worst* | Over | Outliers | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2,097,152 | CC | 32 | 27 | newton 2, bicgstab 6.11 | 25.397 | 0.35626 | 25.752 | 0.4589% | 0.5022% | 0 | 0 | met |
| 128 | 2,097,152 | UB | 128 | 100 | newton 2, bicgstab 4.9 | 423.77 | 0 | 423.77 | 0.5402% | 0.691% | 0 | 0 | met |
| 256† | 16,777,216 | CC | 32 | 27 | newton 2, bicgstab 6.11 | 25.317 | 1.2289 | 26.537 | 0.4589% | 0.5022% | 0 | 0 | met |
| 256† | 16,777,216 | UB | 128 | 100 | newton 2, bicgstab 4.9 | 423.28 | 2.7663 | 426.04 | 0.5402% | 0.691% | 0 | 0 | met |
| 512† | 134,217,728 | CC | 32 | 27 | newton 2, bicgstab 6.11 | 24.979 | 7.474 | 32.454 | 0.4589% | 0.5022% | 0 | 0 | met |
| 512† | 134,217,728 | UB | 128 | 100 | newton 2, bicgstab 4.9 | 424.45 | 12.151 | 436.61 | 0.5402% | 0.691% | 0 | 0 | met |
| 1024† | 1,073,741,824 | CC | 32 | 27 | newton 2, bicgstab 6.11 | 24.958 | 53.848 | 78.806 | 0.4589% | 0.5022% | 0 | 0 | met |
| 1024† | 1,073,741,824 | UB | 128 | 100 | newton 2, bicgstab 4.9 | 423.02 | 71.198 | 494.2 | 0.5402% | 0.691% | 0 | 0 | met |

## Glossary

- **Family, case and seed** describe a problem distribution, one initial condition and the number used to reproduce the draw. Development cases select settings. Evaluation cases check the choices and can trigger a fallback.
- **Side $n$, source, output and points** give the count per axis, the solver grid, the requested return grid and $N=n^d$ for dimension $d$. Burgers counts intervals and returns both walls. Components and times do not multiply the plotted count. A dagger means the reference is no finer.
- **Bank, width and span** mean the frozen list of learned fields, its retained length $R$ and all their linear combinations. A head is a learned map from a smaller vector into coefficients. Encoding finds initial coefficients. Solving advances them. Decoding turns them into full fields.
- **Rule, quadrature and tests** specify how the equations are integrated and compared against smooth functions. $m$ counts integration sites and $M$ counts tests. Fibonacci, Gauss and lattice specify point placements. A coverage rule retains enough tests to see a prescribed share of each field. Compression removes redundant test directions.
- **Weak solve and LSPG** mean fitting the equations after integrating against tests. Least-squares Petrov–Galerkin minimizes the resulting residual. A residual measures the mismatch in the equations. Fixed sweeps are prescribed updates without a convergence certificate.
- **CC and UB** are centered differences with Crank–Nicolson time stepping and upwind differences with backward Euler. CC replaces its opening pair of steps with four half steps. Newton updates a nonlinear equation. BiCGStab iteratively solves the linear system in each update.
- **NS, spectral, strip and CN/AB2** refer to Navier–Stokes, solving in Fourier waves, using only the repeated part of the shear flow, and Crank–Nicolson diffusion with Adams–Bashforth transport. Fourier modes are periodic waves. Aliasing means a fine wave looks like a different wave on a coarse grid.
- **FD-FFT, FD CG and FD MG-PCG** use finite differences and respectively a fast Fourier transform, conjugate gradients or conjugate gradients aided by a hierarchy of grids. Pressure and viscous counts are mean iterations per step, then median over cases. Direct indicates no iterative linear solve.
- **VP, Strang and centered Strang** mean Vlasov–Poisson, an alternating transport and electric field update, and that split with a centered finite-difference transport symbol. Equilibrium is the unperturbed particle distribution. The ripple is the deviation from it.
- **Steps, iterations, source solve and interpolation** count actual time advances, solver updates per advance, time on the source grid and time to evaluate the answer on the requested grid. The nominal count precedes any startup subdivision. An identity transfer costs zero. Median stage times need not sum to the median total.
- **ms, total and gap** are milliseconds, independently measured complete latency and relative difference between the stage sum and that total. A missing group of bars indicates a failed timing check. The log axis places equal factors equally far apart.
- **Median, worst, over, outliers and gate** give the middle peak error, largest peak error, count over target, count above three times the median and whether the cell passed validation and accuracy. Starred errors are sampled against a finite reference. Dev denotes development. A solver gate checks residuals, iteration status and replay. A dash means unavailable. Nonfinite means a value was undefined or infinite.
- **Historical native, coarse and continuity** mean solving directly on the output grid, solving on the coarsest qualifying development grid with interpolation charged, and using the earlier nominal step count. The new comparison ranks all admissible schedules by time to the common grid.
- **Exponent $\alpha$ and case interval** describe a power fit against total grid count and the range of estimates when whole cases are resampled. These intervals cannot resolve hardware variation or represent the whole population.
- **Attempt, job, state, commit and GPU seconds** identify one isolated run, its scheduler ID, how it ended, the exact source revision and the time for which the graphics processor was allocated. GB uses decimal bytes. An estimated workspace includes temporary arrays. A projected stop is a planning limit.
- **Admitted, rejected, samples, maxima and minima** count validated cells, excluded cells and distinct archived returns used in verification. Maxima bound score or reconstruction differences. Minima measure the smallest score change after deliberately misassigning the case or output time. An affinity warning concerns CPU thread placement.
- **Transfer and direct** distinguish evaluating the bank on a smaller source with interpolation from evaluating it at the requested output size. In A4, decode included both bank evaluation and interpolation. In A7 these are timed separately. A tile or slab is a strip of the output array.
- **Own grid and charged input** mean the initial field is already on the solver's working grid or it has to be converted from the requested grid inside the clock. A persistence control returns the initial field at all times.
- **Aligned and shifted** refer to a regular subset of grid nodes and another subset displaced from the first. An anchor is the grid used to select settings. A source witness is a higher-resolution or longer-schedule development check. A bracket requires tested alternatives on both sides of the selected setting.
- **Fallback, ratio, margin and tie** mean switching to a replacement after an evaluation miss, standard time divided by model time, the percentage of standard time saved, and a difference inside the timing band. A negative margin means extra time spent. A case interval resamples the same evaluation cases across sizes.
- **Float64 and float32** denote double and single precision. Highest refers to the matrix multiplication setting. SHA256 is a file fingerprint. A cell ID locates the matching raw evidence within one job.

- **Before output, core or non-shared time** covers the work specific to one method, ending on the agreed grid of side $K$. Native time in the new split ends at that method's own source $m$. Convert changes $m$ to $K$. Shared output changes $K$ to the requested $n$. Both methods execute that last operation separately.
- **Setting** lists the method, optional bank width prefixed by R, then source side / nominal steps. Bank is a linear span of learned fields. Span uses no learned coefficient map. Head uses the learned map. Strip exploits a repeating piece of the shear layer.
- **Blind and optimistic** distinguish a choice locked before evaluation from one that can be replaced after seeing an evaluation miss. A double dagger marks a replacement. A diagnostic is the minimum-error development miss and cannot win.
- **Spread and band** give the typical range of repeated measurements relative to their median and the tolerance for calling two timings a tie. A verdict of “only” means only that method met the error rule. A timing ratio then has no interpretation at the target.
- **Batch, gain and ↑** describe simultaneous requests, single latency divided by per-request batch time, and sensitivity to overhead or low device utilization. “Same” in a stage chart means an identity conversion.
- **Reference disagreement and !** mean maximum relative difference from a second reference, and a warning where this exceeds the registered threshold. A shifted sample includes nodes displaced in each coordinate. Combined error takes a maximum across the two sample sets.
- **A4, A7, A8 and A9** identify the previous protocol, primary fresh comparison, wider Burgers square search and larger three-dimensional flow search. Their clocks stay separate. **Kinetic** refers to the Vlasov–Poisson problems. **Nyquist** is the highest frequency represented on an even grid.
