**Completed and mirrored.** Two production jobs passed acceptance. Total consumption was **0.2300 GPU-hours**, including one rejected attempt.

### Results

| Question | Finding |
|---|---|
| Q1 — Full-order convergence | Spectral spatial error fell from 1.01e-02 to 8.34e-11. CN/AB time order was 2.081 [2.080, 2.083], with a post-data self-convergence check of 2.004 [2.002, 2.006]. FD spatial order was 1.995 [1.984, 2.002]. |
| Q2 — Output mesh | All 6 configurations were flat across 64²–512². |
| Q3 — Model time order | All 48 halving pairs qualified. At width 32, Galerkin gave 1.9998 [1.9995, 2.0001] and LSPG 0.977 [0.922, 0.986]. |
| Q4 — Width floor | Galerkin median errors were 2.54%, 1.72%, 1.73% at widths 8, 16, 32. Fitted rate −0.279 [−0.366, −0.254]. |
| Q5 — Cost | Grid-point exponents were 0.2572 spectral, 0.050 complete model, −0.001 evolution and 0.149 decoding. Step-count exponents were 0.916 spectral and 0.703 model. |
| Q6 — Quadrature | Descriptive slopes were −7.274, −7.023 and −6.714 against the amended finest rule. |

Intervals use 2,000 paired case-bootstrap resamples.

### Verification and limitations

- Jobs `8408749` and `8408839` passed. Job `8408750` failed the original 64² quadrature tensor check. Amendment A1 introduced a verified 96² reference.
- Independent decoding reproduced **20,208 frame errors** within 2.71e-16. Both negative controls failed as required. No solver-invalid records remained.
- Checksums, GPU provenance, cluster cleanup and byte-identical report regeneration all passed.
- The width improvement plateaued at 16 functions. Quadrature slopes are sensitive to the finest comparison. Longer horizons, additional training seeds and accuracy-matched speedups remain open.

### Deliverables

- [DESIGN.md](experiments/conv-ns2d/DESIGN.md)
- [REPORT.md](experiments/conv-ns2d/REPORT.md)
- [LAB-LOG-ENTRY.md](experiments/conv-ns2d/LAB-LOG-ENTRY.md)
- [Six-panel convergence figure](experiments/conv-ns2d/checks/ladders.png)

Branch commit `75aaf1102e`, mirrored at `96a17f54f7`. The worktree is clean. Main and the canonical lab log remain untouched.