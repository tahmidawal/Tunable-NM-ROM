# All methods side by side (2D Burgers, viscosity 0.001, target about 1% error)

Compiled by hand on 2026-12-03 from the generated reports: `results/RESULTS.md`, `results/study/earlier_methods_2d.json` and
`nonlinear/SUMMARY.md`. Those files are the source of every number; if they disagree with this page, they are right.

| Method | What kind | Error reached | Solve time | Unknowns | Needs training? |
|---|---|---|---|---|---|
| **This repository: tree with a trained decoder** (`nonlinear/`) | nonlinear reduced model on a tree | 0.9-1.0% (2.0% on the ridge case) | 0.4-0.5 s | about 1,000 | yes, once: 31 minutes |
| **This repository: tree with polynomial patches** (`atree/`) | adaptive tree, nothing learned | 1% | 0.2-0.8 s | 1,300-5,000 | no |
| Basilisk | classical adaptive quadtree | 1% | 0.6-1.5 s | 3,500-8,200 cells | no |
| POD + LSPG (own implementation, no hyper-reduction) | linear reduced model | 0.4-1.5% | 36-128 s | 2,048-4,096 | yes, 504 solved cases |
| CROM-style network (own implementation) | nonlinear reduced model | 2.6-2.8%, never reaches 1% | 49 s | 64 | yes, over an hour |
| Autoencoder NM-ROM (own implementation) | nonlinear reduced model | 18-25%, never reaches 1% | 3-8 s | 64-256 | yes, minutes |
| Uniform spectral solver | classical, simple boxes only | 1% | 0.07-0.23 s | 4,000-16,000 | no |

## In one line each

- **Against the reduced models:** both trees reach 1% in under a second; the autoencoder and CROM-style models never reach 1%, and POD takes 36-128 s.
- **Against the classical adaptive quadtree:** faster at equal accuracy (also on one CPU core each for the polynomial tree), with fewer unknowns.
- **Trained-decoder tree against polynomial tree:** a tie on time; the decoder tree uses fewer unknowns and 2.5-9 times fewer time steps.
- **Against the uniform spectral solver:** it is 3-10 times faster on this simple box. It cannot handle a cylinder or other shapes.

## Read with care

- **Hardware differs.** The polynomial tree, the reduced models and the spectral solver were timed on one A100 GPU; the trained-decoder
  tree on a local GB10 GPU (where the polynomial tree takes 0.28-0.80 s for these cases); Basilisk on one CPU core.
- **The reduced-model rows are the study's own implementations.** The authors' original codes have not been trained on this benchmark.
- **The trained-decoder tree** row is the fixed-tree version: single-precision network evaluation, and 2% rather than 1% on the ridge case. The adaptive version (`nonlinear/adaptive/SUMMARY.md`), timed against the adaptive polynomial tree on the same A100 at equal error: 1.4-4.2 times fewer unknowns on front cases; solve time between equal and 1.35 times faster at viscosity 0.001, about equal at 0.00025, slower on the smooth case; sensitive to thresholds.
- **Development cases only.** The study's sealed test cohort has not been scored.
- Other problems (3D Burgers, Navier-Stokes, flow past a cylinder) are in `results/RESULTS.md`; the trained decoder has only been tried on 2D Burgers.
