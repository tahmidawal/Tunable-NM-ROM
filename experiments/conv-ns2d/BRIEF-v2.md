First copy this follow-up brief verbatim to experiments/conv-ns2d/BRIEF-v2.md, commit and sync. Then do it.

# Follow-up brief (v2) from the coordinating session — conv-ns2d

Your first pass is accepted as a PILOT. It is mechanically sound (GPU logs, gates, byte-identical report), but it
is not yet usable in the paper, for these reasons:
1. The model is a small 2D port (widths 8/16/32, six frames per training trajectory), not the project's
   method at paper scale. The width floor plateaus at 16 with a 1.7% median error, which makes the floor rate (−0.28)
   meaningless. The paper's 3D NS span model reaches about 0.08% median error.
2. Q5 used 64²–512²: the spectral exponent 0.26 is the GPU-latency regime, not complexity.
3. There is no accuracy-matched comparison (the model against the cheapest classical solver that reaches the same error).

Do a v2 study in the same lane (`experiments/conv-ns2d/`), keeping every v1 file and labelling v1 as the pilot
in the report. All rules in `BRIEF.md` still apply (write only in the lane, DESIGN before production, Tufts gpu
partition, prefix `n2_`, namespace `conv-ns2d`, sync after every commit, no hand-typed numbers, QUESTION.md on
blockers). Budget for v2: 40 GPU-hours more.

v2 requirements:
- **Model at paper fidelity.** Follow how the paper's NS 3D bank is built and trained (read
  `experiments/unified-head-span/` — bank training, the 21-frame bank of the 2026-12-06 lanes, the energy/test
  rule, span solve, quadrature — and the paper's `04-navier-stokes.tex` + `appendices.tex`). Port that recipe to
  2D faithfully: dense training frames, enough training trajectories, widths spanning at least 4 values up to the
  paper's range (e.g. 32–192 or as the recipe dictates), test rule as in the paper. Target: a width floor clearly
  falling with width and a best median error near or below 0.1%. If the faithful port cannot get below ~0.5%,
  report it as a finding with what you tried rather than tuning endlessly.
- **Q5 at sizes that load the GPU:** output/reference meshes up to at least 2048² (4096² if memory allows); fit
  the exponents only on the range where the GPU is saturated and say which range that is.
- **Accuracy-matched comparison:** for each width, the cheapest classical configuration (coarse spectral grid
  and/or larger step, plus the second-order FD solver) whose median and worst-case error on the same output mesh
  match the model's; report median- and worst-case-matched speedups with intervals, as the E1 lane did
  (`experiments/unified-head-span/` HOAT/ALLTIMES protocols).
- Q1–Q4, Q6 rerun with the v2 model. Register `DESIGN-v2.md` before production.
- Update `REPORT.md` (generated) and `LAB-LOG-ENTRY.md`. Final message as before.
