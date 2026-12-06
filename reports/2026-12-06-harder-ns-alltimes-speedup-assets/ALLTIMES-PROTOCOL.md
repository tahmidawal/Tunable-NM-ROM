# Matched-solver speedup of the harder-family models at the output times and at all times — registered 2026-12-06 before any run

User request (2026-12-06): "finish the rest" — the open item from `reports/2026-12-05-harder-ns-dense-bank.md`: the
paper's headline speedup on the harder Navier-Stokes family is measured at the six output times, where the frozen
head's error is about a quarter of its error over all times. Lane `exp/2026-12-05-hard-dense-bank`; namespace
`hard-alltimes-20261206`. Development cohort only (seed 2026111112, first 32 cases), mesh 64^3, seed-0 models.

## What is measured

- References: the 32 cases regenerated at 192^3, dt 2.5e-4, with output every 0.01 (21 frames), truncated to 64^3;
  control: the six output frames reproduce the stored references (gap < 1e-8).
- Classical ladder (the benchmark's solver, `ns3d_fom.make_solver`, initial field truncated to the solver mesh):
  meshes 48, 56, 64, 72, 80, 88, 96, 104, 112, 128; CNAB2 at 40, 80, 120, 160, 240 steps; RK4 at 20, 40, 80 steps
  (80 configurations; step counts restricted to multiples of 20 so that every configuration produces all 21 frames).
  Errors at the evaluation mesh 64 with the benchmark's spectral formula (`pipeline.fom_ladder`).
- Reduced arms: the frozen heads `r96_head`, `r128_head`, `r128_head_fast` (the benchmark arms whose step counts give
  all 21 frames; `r96_head_fast` with 10 steps cannot and is excluded), and the 21-frame-bank span at widths 96 and 128,
  20 and 40 steps x 3 sweeps (bank of job C, SHA256 in `BANK-MANIFEST.json`).
- Timing: every callable returns its 21-frame trajectory; warm, median of 5 calls after 2 burn-in calls, on 4 timing
  cases (0, 8, 16, 24); median over the timing cases. Same function for classical and reduced calls.

## What is reported (fixed now)

For each reduced arm and each of four statistics — worst-case or median over cases, of the largest error over the five
evolved output times or over all 20 times after t = 0 — the cheapest classical configuration at least as accurate and
the speedup (its time / the arm's time). The benchmark's statistic is the worst case at the output times; the paper
will quote the worst-case speedups at the output times and at all times side by side, labelled development, 64^3,
seed 0. No pass/fail bar. The output-times numbers are compared descriptively with the published table (held-out, three
seeds, 450-entry ladder), not used as a control.

## Smoke

2 cases, meshes 48 and 64, one CNAB2 and one RK4 setting, one head and one span arm: code path only.
