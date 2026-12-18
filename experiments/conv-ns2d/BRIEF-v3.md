First copy this follow-up brief verbatim to experiments/conv-ns2d/BRIEF-v3.md, commit and sync. Then do it.

# Follow-up brief (v3) from the coordinating session — conv-ns2d: a HARDER 2D problem

v2 is accepted and stays as is. Its finding (a spectral solver on 128² is 8–25× faster at matched accuracy) is
real, but the problem was too easy for the classical solver: a few smooth vortices that a 128² spectral solve
advances in ~0.1 ms per step, while the reduced model's step costs 0.8–3 ms. The user wants a real, harder case.

Do a v3 study in the same lane, keeping v1 and v2:
- **Problem choice, registered before any model is trained on it, using classical-solver evidence only:** a 2D
  periodic incompressible flow at much lower viscosity — e.g. a double shear layer roll-up or decaying 2D
  turbulence with many interacting vortices — parametrised by a family (viscosity range, initial perturbations).
  Criterion: the coarsest pseudo-spectral grid that reaches 0.1% median relative error (max over the horizon) must
  be at least 512² (or a comparable requirement you justify), with references at ≥ 2× that grid verified converged.
  Record the pilot evidence that the criterion holds in `DESIGN-v3.md` before training.
- Model at paper fidelity as in v2 (dense frames, enough trajectories, widths up to what the problem needs).
- Q1–Q6 as before, Q5 on GPU-saturated grids.
- **Accuracy-matched comparison registered before any model timing is looked at:** classical menu fixed in
  DESIGN-v3.md (spectral and FD on coarser grids with interpolation to the output grid, step counts), matched on
  median and worst-case error, dense times and output times, held-out cohort sealed until model and menu are
  frozen, case-bootstrap intervals, decode/interpolation cost included for both sides.
- Fairness rules (non-negotiable): no post-data tuning of the problem, menu, matching rule or cohort; any post-data
  change is a labelled amendment and both versions are reported. If the model still is not faster, report it plainly
  — that is a valid result.
Budget: 40 GPU-hours more. All BRIEF.md rules still apply. Update REPORT.md and LAB-LOG-ENTRY.md; final message as before.
