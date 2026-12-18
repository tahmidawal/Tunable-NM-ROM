## 2026-12-17

### conv-ns2d — convergence and cost of the moving-coordinate span

Branch `exp/2026-12-17-conv-ns2d`, Tufts `/cluster/tufts/paralab/tawal01/conv-ns2d/`. Jobs were classical 8408749 (139 s), span 8408750 (70 s), span2 8408839 (619 s). The accepted jobs used GPU JAX, float64 and highest matmul precision. Checksums verified and job directories removed. See `experiments/conv-ns2d/DESIGN.md` and `experiments/conv-ns2d/REPORT.md`.

Brackets give 95% case-bootstrap intervals on 16 evaluation cases (8 timed).

- Spectral spatial error falls from 1.01e-02 to 8.34e-11. The registered CN/AB time order is 2.081 [2.080, 2.083] with measurable sensitivity to the finite reference. The post-data self-convergence check gives 2.004 [2.002, 2.006]. Finite differences give 1.995 [1.984, 2.002] in space and 2.0295 [2.0289, 2.0296] in time.
- Output-mesh error meets the flatness criterion for 6 of 6 settings. At width 32 the LSPG slope is 7.57e-11 [-2.81e-11, 2.19e-09].
- 48 of 48 halving pairs passed the solver check. At width 32, tight midpoint time orders are GAL 1.9998 [1.9995, 2.0001] and LSPG 0.977 [0.922, 0.986].
- At widths 8, 16, 32, the tight Galerkin medians are 2.54%, 1.72%, 1.73%. The all-width rate is -0.279 [-0.366, -0.254]. The median reaches its minimum at width 16.
- Cost exponents against grid points are 0.2572 [0.2570, 0.2577] for the spectral query, 0.050 [0.048, 0.053] for the model query, -0.001 [-0.001, 0.001] for evolution and 0.149 [0.147, 0.153] for decoding. Against step count the complete-query exponents are 0.916 [0.914, 0.916] for the spectral solver and 0.703 [0.694, 0.715] for the model.
- The descriptive quadrature slopes at widths 8, 16, 32 are -7.274 [-7.401, -7.148], -7.023 [-7.080, -6.923], -6.714 [-6.790, -6.624]. The final change in quadrature order strongly affects these slopes.

Job 8408750 stopped before any evaluation trajectory. The 64 × 64 Gauss tensor at width 8 differed from periodic integration by 1.19e-07 relative to its norm. Amendment A1 added 96 nodes per axis as the new finest rule, keeping the gate and base rule fixed. The earlier assumption that order 64 was a verified reference is withdrawn. No scores from the failed job enter a fit.

Independent scoring reproduced 20,208 frame errors. The largest absolute difference was 2.71e-16. The smallest breaks under case swaps and time shifts were 1.46e+00 and 9.18e-02. Of 3,368 records, 0 failed solver validity. All attempts consumed 0.2300 GPU-hours including the failure.

These intervals describe case variation for this trained bank, vortex family and horizon. Training-seed variation, longer horizons and accuracy-matched speedups remain open. The cost panel fixes different step counts for spectral and reduced queries. Quadrature slopes summarize the sampled rules and can include integration or solver floors.
