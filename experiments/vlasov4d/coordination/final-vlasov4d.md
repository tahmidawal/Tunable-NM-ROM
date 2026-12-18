**Completed the full 4D Vlasov–Poisson study.** All five Tufts jobs passed verification. The worktree is clean, committed at `9a55282b09`, and mirrored to GitHub.

## Main finding

The model’s evolution cost stayed approximately constant as the grid grew. At \(64^4\), the complete model took **9.84 ms**, compared with **305 ms** for the same-grid spectral solver, a **31.0×** difference.

The stronger coarse-grid comparison qualifies this result. In a separate whole-grid check, interpolation took 5.3 ms with 0.30624% median error, while the model took 8.14 ms with 0.067118% error. Both met the 1% target on every case.

## Q1–Q6 results

| Question | Result |
|---|---|
| Q1 — Solver convergence | Centred spatial order 1.9081. Spectral and centred time-halving orders 2.00546 and 2.00544. |
| Q2 — Model mesh dependence | Slope −0.06013, 95% CI [−0.06607, −0.05813]. Passes the registered flatness criterion. |
| Q3 — Model time order | 1.99642 at width 16. All five halving pairs qualified. |
| Q4 — Width floor | Fitted rate −2.1741. Best median error 0.059144% at width 12. |
| Q5 — Grid cost exponent | Spectral 0.7358, model evolution −0.0097, decode 0.0694, complete model −0.0017. |
| Q6 — Quadrature convergence | Descriptive slope −5.2548. All cases passed 1% at 23,716 points. Both smaller rules failed. |

Landau validation gave \(\gamma=-0.1535640\) and \(\omega=1.4153872\), both within 1% of their targets. Peak relative mass drift was \(8.26\times10^{-14}\).

## Execution and verification

Jobs `8408646`, `8408774`, `8408775`, `8408777`, and `8408854` used **0.089444 GPU-hours** of the 40-hour budget.

- Independent checks reproduced 6,216 values with maximum absolute discrepancy \(6.24\times10^{-13}\).
- All 6,969 deliberately corrupted case/time comparisons failed as intended.
- Checksums, GPU preflights, precision, provenance and byte-identical report regeneration passed.
- All cluster job directories were removed. No measurements were retracted.

**Limitations.** The bank uses fixed Fourier–Hermite features with learned output weights. The main model’s 0.060546% distribution-relative error corresponds to 1.4222% relative to the initial wave. Longer horizons, offline cost recovery and specialised low-rank tensor comparisons remain open.

## Deliverables

- [DESIGN.md](experiments/vlasov4d/DESIGN.md)
- [SETUP-FOR-HARI.md](experiments/vlasov4d/SETUP-FOR-HARI.md)
- [REPORT.md](experiments/vlasov4d/REPORT.md)
- [LAB-LOG-ENTRY.md](experiments/vlasov4d/LAB-LOG-ENTRY.md)
- [Reproduction instructions](experiments/vlasov4d/README.md)

The coordinating session can forward Hari’s note and copy the lab-log entry. `main` and the canonical lab log remain untouched.