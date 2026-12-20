# Historical timing and dimension menus

These measurements are retained to document the earlier comparisons. See the [updated report](REPORT.md) for the common menus, the real-space solver and the new dimension test.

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

## Glossary

The [original solver menu](MENU.md) defines the method names, intervals and sources. The [original dimension menu](DIMENSION-MENU.md) defines the symmetry sweep.
