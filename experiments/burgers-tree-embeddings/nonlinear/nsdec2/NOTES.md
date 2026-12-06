# Incompressible trained leaves: running notes

## 2026-12-05 — scope and first experiment

Authorized continuation in the existing tree-study worktree. Only this folder and
the specified ns2 cluster bookkeeping are writable. This narrower instruction
supersedes the general instruction to append to the canonical lab log. No new
branch, worktree, delegation, merge, or sealed-data access. Budget: 40 allocated
GPU-hours; at most three owned jobs, one local wrapped smoke process.

Read the lane rules, prior nsdec reports and source, released method and scorer,
and the successful Burgers designs. Prior velocity leaves have a representation
advantage but lose it under acoustic dynamics. Those reported numbers are prior
evidence, not new measurements.

First route: incompressible vorticity, periodic FFT Poisson solve. A trained shared
nonlinear map predicts scalar leaf coefficients in an orthonormal polynomial
integration basis. The neural weights are fixed online; each leaf stores latent,
mean and scale. Polynomial and equal-size POD leaves use the same evolution and
adaptation machinery. The primary first integrator will evolve short physical
intervals on an auxiliary spectral grid, then conservatively project onto the
tree. This is a projected evolution method, not an acoustic DG method. All FFT
evolution, representation evaluation, projection, tree updates and initial fit
must be charged. Auxiliary grid size and workspace will be reported separately
from evolved leaf unknowns. No claim of mesh-independent cost is intended.

Training uses newly generated nsgen training flows only. Independent validation
flows monitor representation; development cases are reserved for diagnostic
scoring and choices. Initial candidates: compact coefficient autoencoders with
8 and 16 latents, followed if necessary by the continuous coordinate decoder,
tangent/rate training, or a slow/acoustic split in the prior formulation.

Every failure and sweep stays in saved JSON. Final tables are generated from
those JSONs. No success claim until the complete adaptive solves, equal-error
comparison against both polynomial formulations, and equal-size POD control are
measured together on one A100 with repeated warm timings and contention checks.

### First design amendment, before any solver run

The projected full-grid evolution idea above is not the primary method: its
intermediate evolved grid would make a leaf-only unknown count ambiguous.
Instead evolve only the leaf parameters at every RK stage. Reconstruct their
field on the common FFT quadrature grid, invert the periodic Poisson operator,
form the Fourier weak transport/diffusion action, and project the rate into the
polynomial/POD/decoder tangent using the matching discrete mass matrix. The grid
is scratch space at every stage, never an independently evolved solution.
The original projected-evolution idea remains an unimplemented option/control.

Data generation job ns2data1 (7917596), source 80dfb40ce, has passed GPU preflight
on an A100 80GB PCIe. Training uses double precision; saved sample coefficients
are float32 storage and converted back to double before use (storage precision
must be checked separately if it matters at the final tolerances).

### Implementation and qualification

`spectral.py` supplies the periodic Poisson inverse and a symmetrically filtered
skew transport action plus diffusion. `solver.py` advances only the leaf state
with RK4 and a matching discrete tangent mass matrix. It rebuilds an unbalanced
quadtree from a short rate predictor; the FFT coupling does not require face
balance. Current-state fitting uses old leaf latents as candidates, so unchanged
leaves do not incur an avoidable repeated-fit bias. Polynomial, decoder, and POD
leaves share the action, time-step rule, tree criterion, and scoring path.

The arithmetic fixtures are saved in `out/smoke.json` and `out/smoke_mixed.json`.
They check a heat eigenfunction, Nyquist diffusion, divergence, mean conservation,
enstrophy dissipation, decoder projection identity, and a mixed-level tree's weak
action. These are numerical checks on the local GPU, not benchmark timings.
The first smoke exposed Boolean negation of the spectral mask; fixed. Code
inspection then found the Nyquist diffusion coefficient had incorrectly shared
the first-derivative convention; fixed and given an explicit checkerboard test
before any development solve.

Job ns2train8 (7917669), dependent on ns2data1, trains the first compact decoder.
The initial solve harness retains every cold and warm invocation's own errors,
physical-time-weighted unknown counts, timings, and GPU-process contention
samples. The released solver's original chunk-weighted count is retained too.
No measured development performance or success claim yet.
