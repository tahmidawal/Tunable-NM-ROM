# Follow-up brief (v2) from the coordinating session — conv-ns3d: the HARDER Navier–Stokes family

Your first pass (original, smoother family) is accepted and stays as is. On that family a classical CN/AB solver
with fewer steps reaches the model's error at about the same cost on 64³, consistent with the earlier E3 lane. The
paper's accuracy-matched speedups (3.3–12× at output times, E1 lane) are on the HARDER family, which you did not
test. The user wants the real, harder case.

Do a v2 study in the same lane (`experiments/conv-ns3d/`), keeping all v1 files, on the paper's harder NS family:
- Inputs: the E1 lane merged into this worktree — `experiments/unified-head-span/` (`hard/`, `ALLTIMES-PROTOCOL.md`,
  `HOAT-PROTOCOL.md`, `HARD-WIDE-PROTOCOL.md`, `CONSOLIDATED.md`), report
  `git show main:reports/2026-12-06-*` and the paper sections (`04-navier-stokes.tex`, `07-cost.tex`). The harder-family
  banks and seed-0 checkpoints referenced there (e.g. `rebuttal-ns3d-hard/{bankB,romdevB_*}` on the cluster) may be
  READ (never modified). If you cannot locate or read them, stop with QUESTION.md.
- Q1–Q6 as before on development cases (references verified converged; the harder family needs finer references —
  budget an H200 for 128³/256³ references if required).
- **Accuracy-matched comparison, registered before any model timing is looked at:** the E1 protocol — for every
  width, the cheapest classical configuration from a menu FIXED IN DESIGN-v2.md before seeing model results (same
  solver family on coarser grids with interpolation to the output grid, fewer/more steps, the second-order
  comparator), matched on median and on worst-case error, at the output times AND at every 0.01, on a held-out
  cohort that is sealed until the model and menu are frozen. Report median- and worst-case-matched speedups with
  case-bootstrap intervals, decode cost included for both.
- Fairness rules (non-negotiable): do not tune the comparator menu, matching rule or cohort after seeing results;
  any post-data change is a labelled amendment and both versions are reported. If the model is not faster, report
  that plainly. Reproduce the E1 published seed-0 numbers as a control first and report the agreement.
Budget: 40 GPU-hours more. All BRIEF.md rules still apply (lane-only writes, prefix `n3_`, namespace `conv-ns3d`,
sync after every commit, generated reports, QUESTION.md on blockers). Update REPORT.md and LAB-LOG-ENTRY.md; final
message as before.
