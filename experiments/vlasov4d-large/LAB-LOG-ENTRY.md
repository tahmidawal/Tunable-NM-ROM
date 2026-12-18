### V2 · Nonlinear Vlasov–Poisson on Tufts

V2 used 11 Tufts jobs and 3,171 GPU-seconds (0.88083 GPU-hours), including the excluded attempt. Across both studies the lane used 21 jobs and 2.1356 GPU-hours.

Runs and checks are under `experiments/vlasov4d-large/v2/` on the lane branch. v2p 8475129, v2t 8475154, v2m 8475180, v2s 8475181, v2r0 8475182, v2r1 8475183, v2r2 8475184, v2r3 8475185, v2r4 8475186, v2r5 8475187, v2ma 8475227.

The best linearized solver missed the 1% target by factors of 16.963 and 16.061 on the two development cases, above the required factor of 10. The smallest passing grid in the nonlinear pilot was 96×120, or 132,710,400 points. The wider, pre-registered test menu also included smaller grids. Its smallest passing nonlinear grid was real 64×128 / 8 (67,108,864 points), with 0.80492% worst dense error. That satisfies 1% but misses the bank’s error. The best linearized median on held-out dense frames was 15.967%.

**The bank was faster in the nonlinear beam test.** At width 16, the bank returned 8 full distributions with 205,520,896 points each in 54.211 ms. Dense-time peak error was 0.22103% median and 0.23245% worst. The fastest classical method matching both, the nonlinear real FFT solver on 80×128 with 8 steps, took 401.37 ms. Classical time divided by bank time was **7.404× [7.355×, 7.451×]**.

For output times the joint match was real 80×128 / 8, giving **7.404× [7.355×, 7.451×]**. Both comparisons charge the entire dense trajectory. The bank exceeded 1% on 0 of 6 dense trajectories. Physics flags affected 0 bank and 0 matching classical trajectories.

The classical method reached 0.068807% median and 0.072063% worst. The tighter matching margin was 0.15223%. The largest combined refinement diagnostic was 0.1144%. The margin exceeds that diagnostic. The selection is relative to the discrete reference. Refinement gaps do not bound continuum error.

Median early density slopes were -0.50947 for the reference, -0.50937 for the bank and -0.50953 for its classical match. Maximum bank drifts in mass, total energy and distribution norm were 3.1492e-08, 5.736e-08, 3.4515e-07, respectively.

Both methods met 1% at 5 of 5 scaling sizes. The worst bank error over all sizes was 0.22947%. The total exponents were 0.62759 [0.61951, 0.63849] for the bank and 0.90425 [0.90425, 0.90668] for the nonlinear real FFT. The timed bank decode alone had exponent 1.0168 [1.0032, 1.0187].

Independent V2 replay reproduced 1,305 comparisons, rejected all 392 case swaps and 392 time shifts, and reproduced 96,048 selections and 14,007 slope calculations including resamples. The largest scaled discrepancy was 1.3722e-13.

V2-A1 excluded job 8475180 in full after GPU memory allocation failures. Job 8475227 repeated the entire menu after moving the scoring reference off device during timing and changing the allocator settings. V2-A2 corrected the offline checker. Direct downsampling had discarded high frequencies, so the checker now upsamples to a common lattice and takes the requested nodes. The original Gram check failed and the corrected replay passed at the original tolerance. No solver, cohort, target or match rule changed.

This experiment tests a short, finite-amplitude interaction through $T=0.3$ with 4 prescribed initial waves and a narrow parameter range. It does not establish saturation, arbitrary-spectrum generalization, a break-even training volume, or superiority to every possible nonlinear solver. The bank learned its spatial functions from snapshots. The initial waves enter only through the family, initial projection and diagnostics.

[Registration](DESIGN-v2.md) · [Combined report](REPORT.md)

### V1 · Large-grid Vlasov–Poisson on Tufts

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

**This regime is effectively linear.** A linearized solution matched the nonlinear reference to 0.0078306% median dense-time error. V1 exercises the larger-grid part of the brief and does not test the harder nonlinear regime. The 25.11× gain over uniform grids relies on prior knowledge of the sparse spectrum. The bank hard-codes the same 4 input wave vectors exploited by the linearized solver.

All 1,312 registered independent comparisons passed with maximum scaled discrepancy 1.74e-13. All 353 swapped-case and 353 shifted-time trajectories broke agreement.

The coordinator corrected local admission. Synthetic checks caught and resolved a derivative endpoint error and an axis error in the independent score before acceptance. The first report build caught an outlier grouping error. Counts were recomputed by grid. No scientific result was retracted. The comparison remains conditional on a weak, sparse wave packet, one bank and the registered menus. V2 tests nonlinear coupling separately. Generalization beyond either cohort remains open. [Generated report](REPORT.md).
