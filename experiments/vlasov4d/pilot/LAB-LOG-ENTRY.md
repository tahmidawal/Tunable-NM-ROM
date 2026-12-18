## 2026-12-17

### Four-dimensional Vlasov–Poisson study

Final for [this design](../DESIGN.md) on `exp/2026-12-17-vlasov4d` under `experiments/vlasov4d/`. The cluster namespace was `/cluster/tufts/paralab/tawal01/vlasov4d/`. [Generated report](REPORT.md) and [setup note for Hari](SETUP-FOR-HARI.md).

validate 8408646, ladder 8408774, model 8408775, cost 8408777, native 8408854. 5 completed jobs used 322 allocated GPU-seconds (0.089444 GPU-hours of 40). All job directories were removed after checksum verification.

For $a=0.0001, k=0.5$, damping was -0.1535640 and angular frequency 1.4153872, against -0.1533, 1.4156. Peak relative mass, energy and norm drifts were 8.26e-14, 3.31e-12, 1.67e-13. Halving gave orders 2.0130, 2.0032. The centred space order was 1.9081 [1.8971, 1.9095]. The model mesh slope was -0.0601 [-0.0661, -0.0581] and the main time order was 1.9964 [1.9960, 1.9964]. The conditional all-width slope was -2.1741 [-2.6062, -1.7591]. At $R'=16$ and 512 steps, the median maximum error on the common lattice was 0.060546% of the initial distribution norm, or 1.4222% of the initial wave norm. The lowest median was 0.059144% at $R'=12$.

At $64^4$ and 32 steps, the same-grid spectral solve took **305 ms** and the complete model took **9.84 ms**. The ratio of median times was 31.0×. The spectral solve was more accurate on the common lattice. Across the tested grids the cost exponents were 0.7358 for the spectral solver, -0.0097 for model evolution, 0.0694 for decoding and -0.0017 for the complete model.

In a separate **post-data** comparison on every $64^4$ node, the $16^4$ spectral solver with interpolation took 5.3 ms with 0.30624% median error. The model took 8.14 ms with 0.067118% median error. Interpolation was faster in 8 of 8 cases and more accurate in 0. Both met the 1% target in every case.

The registered descriptive slope of distance to the finest rule against $m$ was **-5.2548 [-5.6734, -5.1371]**. Adjacent slopes were -3.05, -5.99, -4.84, -8.97. At 9,604 and 15,876 points every case failed the 1% accuracy target. At 23,716 points every case passed.

The independent checks covered 6,216 values with maximum absolute discrepancy 6.24e-13. Case and time controls failed in 6,969 of 6,969 comparisons as intended. No result was retracted. The registered score misses coarse interpolation error between aligned nodes, which motivated amendment A1. The smallest width and coarse quadrature rules missed the accuracy target. Fixed hidden features, the short weak-wave family, the small cohort and the absence of a timed low-rank solver limit generalization. Longer horizons and offline cost recovery remain open.
