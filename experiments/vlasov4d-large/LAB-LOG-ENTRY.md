### Large-grid Vlasov–Poisson on Tufts

Branch `exp/2026-12-18-vlasov4d-large`, lane `experiments/vlasov4d-large/`, namespace `/cluster/tufts/paralab/tawal01/vlasov4d-large/`. 10 jobs, 4,517 allocated GPU-seconds (1.2547 GPU-hours).
pilot 8471467, train 8471568, ref0 8471774, ref1 8471775, ref2 8471777, ref3 8471779, ref4 8471780, ref5 8471781, scale 8471773, match 8471717.

The first passing sampled pilot grid was 64×80, or 26,214,400 points. Peak perturbation errors were 0.37029% and 0.26181%.

**No bank width beat the strongest eligible classical method** at either sampling frequency. Against nonlinear uniform grids alone, the bank was 25.11–30.11 times as fast at matched dense-time accuracy. A linearized solver exploited the small set of excited waves and won the full comparison.

At width 64, the bank took **126.7 ms** for the full trajectory. Dense-time peak error was **0.23941% median and 0.24285% worst**. The bank met the 1% target in 6 of 6 cases and passed the physics checks in 6 of 6.

The fastest classical match was the **fourth-order linearized solver** with 144 steps. It took 34.243 ms and reached 0.088683% median and 0.092202% worst error. Classical time divided by bank time was **0.2703× [0.2662×, 0.2723×]**. The classical solver was 3.70 times as fast as the bank.

The fastest uniform-grid match was the **nonlinear spectral solver on 64×88** with 288 steps. It took 3180.8 ms and reached 0.18856% median and 0.191% worst error. Classical time divided by bank time was **25.11× [24.53×, 25.39×]**. The bank was faster.

Fixed-step total cost exponents were fft 0.98948 [0.98681, 0.98996], linear 0.50171 [0.4977, 0.51731], w64 0.071117 [0.070453, 0.071543].
The bank's total exponent 0.071117 includes inaccurate sizes. The fixed 1152-step coefficient solve dominates. Decode alone scales with exponent 0.92298. The accurate interpolated decode was untimed.

**Direct off-lattice decoding failed at 3 of 5 scaling sizes.** At sides 72, 80, 112, median errors were 2.1806%, 2.2015%, 2.2199%, respectively. The untimed A1 interpolation kept median errors at or below 0.23817%. The matched comparison uses the training velocity nodes.

**This regime is effectively linear.** A linearized solution matched the nonlinear reference to 0.0078306% median dense-time error. V1 exercises the larger-grid part of the brief and leaves the harder nonlinear test open. The 25.11× gain over uniform grids relies on prior knowledge of the sparse spectrum. The bank hard-codes the same 4 input wave vectors exploited by the linearized solver.

All 1,312 registered independent comparisons passed with maximum scaled discrepancy 1.74e-13. All 353 swapped-case and 353 shifted-time trajectories broke agreement.

The coordinator corrected local admission. Synthetic checks caught and resolved a derivative endpoint error and an axis error in the independent score before acceptance. The first report build caught an outlier grouping error. Counts were recomputed by grid. No scientific result was retracted. The comparison remains conditional on a weak, sparse wave packet, one bank and the registered menus. Strong nonlinear coupling and generalization beyond this cohort remain open. [Generated report](REPORT.md).
