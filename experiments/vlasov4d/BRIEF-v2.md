# Follow-up brief (v2) from the coordinating session — vlasov4d

Your first pass is accepted as a PILOT: the solver validation is good (Landau rate within 1%, mass drift 8e-14)
and the pipeline is mechanically sound. It is not yet the result the paper needs:
1. The "bank" is fixed Fourier × Gaussian–Hermite features with learned output weights, not the project's
   trained coordinate-network bank.
2. The horizon T = 3.2 is under one plasma period; the error is 1.42% of the wave.
3. The 31× headline compares against a same-grid solver that is about 10× more accurate; at comparable work the
   coarse spectral route is faster (5.3 ms vs 8.1 ms) though less accurate on the full grid (0.31% vs 0.067% of
   the distribution). There is no accuracy-matched speedup.

Do a v2 study in the same lane (`experiments/vlasov4d/`), keeping every v1 file and labelling v1 as the pilot in
the report. All rules in `BRIEF.md` still apply (write only in the lane, DESIGN before production, Tufts gpu
partition, prefix `v4_`, namespace `vlasov4d`, sync after every commit, no hand-typed numbers, QUESTION.md on
blockers). Budget for v2: 40 GPU-hours more.

v2 requirements:
- **Trained bank as the primary arm:** an ordered coordinate-network bank trained on solver snapshots, following
  the project's recipe (`experiments/unified-head-span/`, `experiments/jcp-combined/`, paper
  `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/`), generalised to
  4D, with the span solve, test rule and off-mesh quadrature. Keep the v1 fixed-feature model as a labelled
  baseline arm.
- **Longer horizon:** several plasma periods (e.g. T ≈ 15–20 for linear Landau damping), plus a harder
  family — nonlinear Landau damping (α ≈ 0.5) and/or two-stream instability — with the filamentation criterion
  stated and references (64⁴, or 96⁴/128⁴ on an H200) verified converged over the horizon.
- **Error relative to the perturbation** $f-f_{\rm eq}$ (or to the electric-field energy history) as the primary
  metric; the distribution-relative number only as secondary.
- **Accuracy-matched comparison:** for each width, the cheapest classical configuration (coarse grid + its
  interpolation to the output grid, larger step, second-order solver) matching the model's median and worst-case
  error on the full output grid; median- and worst-case-matched speedups with intervals. State plainly if no
  speedup exists.
- **Q5 up to at least 96⁴** (128⁴ if memory allows), fitting exponents only where the GPU is saturated.
- Q1–Q4, Q6 rerun with the v2 model. Register `DESIGN-v2.md` before production. Update `SETUP-FOR-HARI.md` with the
  v2 setup, `REPORT.md` (generated) and `LAB-LOG-ENTRY.md`. Final message as before.
