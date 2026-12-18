# Published harder-family control · seed zero

All 96 archived seed-zero matches reproduced, with maximum ratio difference 0. The replay of 6,144 trajectories differed in error by at most 2.99e-15. For the printed settings at the output times, median-matched speedups were 2.256–8.840× in published E1 and 2.224–6.643× in our native-grid repeat. Worst-case-matched speedups were 3.452–12.313× in E1 and 3.049–9.692× in the repeat.

These are complete control results for the published sample of 128 cases. The original and repeated timing blocks include only native-grid work for the classical solver. The repeat uses the same winners. All repeated stability checks passed. Timing changes include hardware and block composition. See the [fresh comparison](MATCHES.md) for output-grid interpolation and case intervals.

| Grid | Spacing | Width | Setting | Match | Target | Winner / grid / steps | Published × | Repeat × | Error gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 0.04 | 64 | accurate | median | 0.00389 | CN / 80 / 70 | 4.597 | 3.517 | 1.34e-15 |
| 64 | 0.04 | 64 | accurate | worst | 0.0131 | CN / 88 / 80 | 7.814 | 5.302 | 1.34e-15 |
| 64 | 0.04 | 64 | fast | median | 0.00561 | CN / 80 / 70 | 8.179 | 6.331 | 1.91e-15 |
| 64 | 0.04 | 64 | fast | worst | 0.0148 | CN / 88 / 80 | 13.903 | 9.545 | 1.91e-15 |
| 64 | 0.04 | 96 | accurate | median | 0.00187 | RK4 / 88 / 20 | 6.865 | 4.576 | 1.37e-15 |
| 64 | 0.04 | 96 | accurate | worst | 0.00577 | CN / 100 / 100 | 12.313 | 8.734 | 1.37e-15 |
| 64 | 0.04 | 96 | fast | median | 0.00337 | CN / 80 / 70 | 6.124 | 5.088 | 1.8e-15 |
| 64 | 0.04 | 96 | fast | worst | 0.00956 | CN / 96 / 90 | 14.652 | 11.323 | 1.8e-15 |
| 64 | 0.04 | 128 | accurate | median | 0.00119 | CN / 96 / 100 | 6.002 | 4.331 | 2.13e-15 |
| 64 | 0.04 | 128 | accurate | worst | 0.00439 | CN / 100 / 100 | 6.685 | 4.632 | 2.13e-15 |
| 64 | 0.04 | 128 | fast | median | 0.00128 | CN / 96 / 90 | 8.840 | 6.643 | 1.13e-15 |
| 64 | 0.04 | 128 | fast | worst | 0.00516 | CN / 100 / 100 | 10.904 | 7.856 | 1.13e-15 |
| 64 | 0.04 | 192 | accurate | median | 0.000647 | RK4 / 96 / 25 | 3.585 | 2.783 | 1.45e-15 |
| 64 | 0.04 | 192 | accurate | worst | 0.00283 | RK4 / 108 / 30 | 6.005 | 4.571 | 1.45e-15 |
| 64 | 0.04 | 192 | fast | median | 0.000913 | RK4 / 96 / 25 | 7.723 | 5.804 | 1.38e-15 |
| 64 | 0.04 | 192 | fast | worst | 0.00353 | CN / 108 / 100 | 10.480 | 8.357 | 1.38e-15 |
| 64 | 0.02 | 64 | fast | median | 0.0105 | CN / 64 / 50 | 2.259 | 2.048 | 2.3e-15 |
| 64 | 0.02 | 64 | fast | worst | 0.0156 | CN / 88 / 80 | 11.193 | 7.828 | 2.3e-15 |
| 64 | 0.02 | 96 | fast | median | 0.00777 | CN / 72 / 60 | 2.997 | 2.841 | 1.8e-15 |
| 64 | 0.02 | 96 | fast | worst | 0.0117 | RK4 / 88 / 20 | 8.213 | 5.904 | 1.8e-15 |
| 64 | 0.01 | 64 | accurate | median | 0.00975 | CN / 64 / 60 | 1.393 | 1.268 | 1.34e-15 |
| 64 | 0.01 | 64 | accurate | worst | 0.0142 | CN / 88 / 80 | 5.750 | 4.044 | 1.34e-15 |
| 64 | 0.01 | 96 | accurate | median | 0.00785 | CN / 72 / 60 | 1.768 | 1.639 | 1.37e-15 |
| 64 | 0.01 | 96 | accurate | worst | 0.0123 | CN / 88 / 80 | 4.753 | 3.686 | 1.37e-15 |
| 64 | 0.01 | 128 | accurate | median | 0.00691 | CN / 72 / 60 | 1.092 | 0.980 | 2.13e-15 |
| 64 | 0.01 | 128 | accurate | worst | 0.0107 | RK4 / 88 / 20 | 2.959 | 2.022 | 2.13e-15 |
| 64 | 0.01 | 128 | fast | median | 0.00698 | CN / 72 / 60 | 1.536 | 1.466 | 1.13e-15 |
| 64 | 0.01 | 128 | fast | worst | 0.0108 | RK4 / 88 / 20 | 4.164 | 3.027 | 1.13e-15 |
| 64 | 0.01 | 192 | accurate | median | 0.00463 | CN / 80 / 80 | 1.237 | 1.157 | 1.45e-15 |
| 64 | 0.01 | 192 | accurate | worst | 0.00745 | CN / 96 / 100 | 2.871 | 2.486 | 1.45e-15 |
| 64 | 0.01 | 192 | fast | median | 0.00501 | CN / 80 / 80 | 2.160 | 2.029 | 1.38e-15 |
| 64 | 0.01 | 192 | fast | worst | 0.00805 | CN / 96 / 100 | 5.011 | 4.361 | 1.38e-15 |
| 96 | 0.04 | 64 | accurate | median | 0.00536 | CN / 80 / 70 | 4.176 | 3.943 | 1.23e-15 |
| 96 | 0.04 | 64 | accurate | worst | 0.0147 | CN / 88 / 80 | 7.072 | 5.935 | 1.23e-15 |
| 96 | 0.04 | 64 | fast | median | 0.00563 | CN / 80 / 70 | 4.236 | 3.980 | 1.95e-15 |
| 96 | 0.04 | 64 | fast | worst | 0.0153 | CN / 88 / 80 | 7.174 | 5.991 | 1.95e-15 |
| 96 | 0.04 | 96 | accurate | median | 0.00189 | RK4 / 88 / 20 | 4.255 | 3.292 | 1.89e-15 |
| 96 | 0.04 | 96 | accurate | worst | 0.00638 | CN / 108 / 100 | 9.458 | 8.048 | 1.89e-15 |
| 96 | 0.04 | 96 | fast | median | 0.00339 | CN / 80 / 70 | 3.341 | 3.213 | 1.5e-15 |
| 96 | 0.04 | 96 | fast | worst | 0.0102 | CN / 96 / 90 | 7.813 | 7.126 | 1.5e-15 |
| 96 | 0.04 | 128 | accurate | median | 0.00117 | RK4 / 100 / 25 | 4.223 | 3.179 | 1.21e-15 |
| 96 | 0.04 | 128 | accurate | worst | 0.005 | CN / 112 / 120 | 6.884 | 5.844 | 1.21e-15 |
| 96 | 0.04 | 128 | fast | median | 0.00135 | RK4 / 96 / 25 | 6.068 | 4.886 | 1.73e-15 |
| 96 | 0.04 | 128 | fast | worst | 0.00564 | CN / 112 / 120 | 10.969 | 9.692 | 1.73e-15 |
| 96 | 0.04 | 192 | accurate | median | 0.000699 | RK4 / 108 / 30 | 4.555 | 3.734 | 2.01e-15 |
| 96 | 0.04 | 192 | accurate | worst | 0.00347 | RK4 / 120 / 30 | 6.132 | 4.967 | 2.01e-15 |
| 96 | 0.04 | 192 | fast | median | 0.000932 | RK4 / 100 / 25 | 5.157 | 4.256 | 1.8e-15 |
| 96 | 0.04 | 192 | fast | worst | 0.00385 | CN / 120 / 120 | 9.958 | 8.962 | 1.8e-15 |
| 96 | 0.02 | 64 | accurate | median | 0.0101 | CN / 64 / 50 | 0.986 | 1.113 | 1.23e-15 |
| 96 | 0.02 | 64 | accurate | worst | 0.0156 | CN / 88 / 80 | 4.786 | 4.254 | 1.23e-15 |
| 96 | 0.02 | 64 | fast | median | 0.0102 | CN / 64 / 50 | 1.001 | 1.121 | 1.95e-15 |
| 96 | 0.02 | 64 | fast | worst | 0.016 | CN / 88 / 80 | 4.862 | 4.283 | 1.95e-15 |
| 96 | 0.02 | 96 | fast | median | 0.00743 | CN / 72 / 60 | 1.387 | 1.558 | 1.5e-15 |
| 96 | 0.02 | 96 | fast | worst | 0.0113 | CN / 96 / 90 | 5.551 | 5.196 | 1.5e-15 |
| 96 | 0.01 | 96 | accurate | median | 0.00756 | CN / 72 / 60 | 0.809 | 0.888 | 1.89e-15 |
| 96 | 0.01 | 96 | accurate | worst | 0.012 | CN / 96 / 100 | 3.477 | 3.238 | 1.89e-15 |
| 96 | 0.01 | 128 | accurate | median | 0.00645 | CN / 72 / 60 | 0.541 | 0.572 | 1.21e-15 |
| 96 | 0.01 | 128 | accurate | worst | 0.00999 | CN / 96 / 100 | 2.324 | 2.086 | 1.21e-15 |
| 96 | 0.01 | 128 | fast | median | 0.00677 | CN / 72 / 60 | 0.688 | 0.768 | 1.73e-15 |
| 96 | 0.01 | 128 | fast | worst | 0.0105 | CN / 96 / 100 | 2.957 | 2.801 | 1.73e-15 |
| 96 | 0.01 | 192 | accurate | median | 0.00469 | CN / 80 / 80 | 0.720 | 0.738 | 2.01e-15 |
| 96 | 0.01 | 192 | accurate | worst | 0.00772 | CN / 100 / 120 | 2.199 | 2.018 | 2.01e-15 |
| 96 | 0.01 | 192 | fast | median | 0.00489 | CN / 80 / 80 | 0.956 | 1.017 | 1.8e-15 |
| 96 | 0.01 | 192 | fast | worst | 0.00795 | CN / 100 / 100 | 2.456 | 2.334 | 1.8e-15 |
| 128 | 0.04 | 64 | accurate | median | 0.00536 | CN / 80 / 70 | 2.256 | 2.398 | 9.47e-16 |
| 128 | 0.04 | 64 | accurate | worst | 0.0147 | CN / 88 / 80 | 3.824 | 3.619 | 9.47e-16 |
| 128 | 0.04 | 64 | fast | median | 0.00541 | CN / 80 / 70 | 2.271 | 2.412 | 1.28e-15 |
| 128 | 0.04 | 64 | fast | worst | 0.0157 | CN / 88 / 80 | 3.848 | 3.640 | 1.28e-15 |
| 128 | 0.04 | 96 | accurate | median | 0.00195 | RK4 / 88 / 20 | 2.622 | 2.224 | 1.01e-15 |
| 128 | 0.04 | 96 | accurate | worst | 0.00616 | CN / 108 / 120 | 7.008 | 6.469 | 1.01e-15 |
| 128 | 0.04 | 96 | fast | median | 0.00339 | CN / 80 / 70 | 1.815 | 1.948 | 1.39e-15 |
| 128 | 0.04 | 96 | fast | worst | 0.00921 | CN / 100 / 100 | 5.337 | 5.147 | 1.39e-15 |
| 128 | 0.04 | 128 | accurate | median | 0.00121 | CN / 100 / 100 | 3.267 | 2.772 | 2.99e-15 |
| 128 | 0.04 | 128 | accurate | worst | 0.00525 | CN / 112 / 120 | 5.430 | 4.788 | 2.99e-15 |
| 128 | 0.04 | 128 | fast | median | 0.0014 | CN / 96 / 100 | 3.606 | 3.418 | 2.02e-15 |
| 128 | 0.04 | 128 | fast | worst | 0.00586 | RK4 / 108 / 30 | 6.179 | 5.300 | 2.02e-15 |
| 128 | 0.04 | 192 | accurate | median | 0.000718 | RK4 / 108 / 30 | 2.571 | 2.282 | 1.19e-15 |
| 128 | 0.04 | 192 | accurate | worst | 0.00355 | RK4 / 120 / 30 | 3.452 | 3.049 | 1.19e-15 |
| 128 | 0.04 | 192 | fast | median | 0.000978 | RK4 / 100 / 25 | 3.080 | 2.691 | 1.91e-15 |
| 128 | 0.04 | 192 | fast | worst | 0.00455 | RK4 / 112 / 30 | 5.180 | 4.761 | 1.91e-15 |
| 128 | 0.02 | 64 | accurate | median | 0.00998 | CN / 64 / 50 | 0.517 | 0.622 | 9.47e-16 |
| 128 | 0.02 | 64 | accurate | worst | 0.0148 | CN / 88 / 80 | 2.438 | 2.372 | 9.47e-16 |
| 128 | 0.02 | 64 | fast | median | 0.01 | CN / 64 / 50 | 0.520 | 0.625 | 1.28e-15 |
| 128 | 0.02 | 64 | fast | worst | 0.0157 | CN / 88 / 80 | 2.452 | 2.382 | 1.28e-15 |
| 128 | 0.02 | 96 | fast | median | 0.00755 | CN / 72 / 60 | 0.750 | 0.859 | 1.39e-15 |
| 128 | 0.02 | 96 | fast | worst | 0.0111 | CN / 96 / 90 | 2.831 | 2.868 | 1.39e-15 |
| 128 | 0.01 | 96 | accurate | median | 0.00772 | CN / 72 / 60 | 0.430 | 0.487 | 1.01e-15 |
| 128 | 0.01 | 96 | accurate | worst | 0.012 | CN / 96 / 100 | 1.755 | 1.779 | 1.01e-15 |
| 128 | 0.01 | 128 | accurate | median | 0.00667 | CN / 72 / 60 | 0.325 | 0.360 | 2.99e-15 |
| 128 | 0.01 | 128 | accurate | worst | 0.0108 | CN / 96 / 100 | 1.326 | 1.315 | 2.99e-15 |
| 128 | 0.01 | 128 | fast | median | 0.00669 | CN / 72 / 60 | 0.355 | 0.410 | 2.02e-15 |
| 128 | 0.01 | 128 | fast | worst | 0.0107 | CN / 96 / 100 | 1.451 | 1.497 | 2.02e-15 |
| 128 | 0.01 | 192 | accurate | median | 0.00453 | CN / 80 / 80 | 0.361 | 0.397 | 1.19e-15 |
| 128 | 0.01 | 192 | accurate | worst | 0.00737 | CN / 108 / 100 | 1.130 | 1.155 | 1.19e-15 |
| 128 | 0.01 | 192 | fast | median | 0.00488 | CN / 80 / 80 | 0.475 | 0.530 | 1.91e-15 |
| 128 | 0.01 | 192 | fast | worst | 0.00788 | CN / 100 / 100 | 1.193 | 1.215 | 1.91e-15 |

## Glossary

Grid counts points per edge. Spacing is time between outputs. Width counts retained spatial patterns. Accurate and fast are the published settings. Match names the statistic across cases. Target is the model’s maximum-in-time relative error summarized by that statistic. Winner names the historical classical solver, its mesh and time steps. CN combines Crank–Nicolson and Adams–Bashforth. RK4 uses fourth-order Runge–Kutta. Published and repeat divide solver time by model time. Error gap is the maximum absolute difference in reproduced scores.
