## How to read this, and what it does not show

**Formulation (`dsolve.py`).** Unknowns per leaf: the latent z, the offset a and the scale s of the stage 0 decoder (not retrained).
Their time derivative is the per-leaf Galerkin projection of the discontinuous-Galerkin form onto the decoder tangent space: a
small dense solve per leaf, no global system. Volume term in strong form (first and second derivatives of the decoder in the leaf
coordinate by automatic differentiation), local Lax-Friedrichs correction on faces, interior penalty for diffusion, mirrored state
at the walls, explicit RK4. The z columns of the Jacobian are scaled by s; a relative Tikhonov term guards the solve. Initial
latents: encoder guess plus the stage 0 per-leaf fit of the initial field. The reference is used only for scoring.

**What the tables say, in words.**
- It runs and is stable with explicit RK4 on level 3 leaves at time steps several times larger than the polynomial tree takes,
  and where it works the time integration adds little to the stage 0 representation floor.
- There is a step limit that scales with the leaf width (level 4 needs about half the level 3 step), so the gain in step size
  comes from the larger leaves, as stage 0 hoped.
- A handful of quadrature points per axis is enough on some cases: the error stops changing well below the count a front of that
  width would need for honest integration. The projection is constrained by the small tangent space, not by the quadrature.
  This is not uniformly robust (see the quadrature table: non-monotone entries, and the fastest settings lose accuracy late).
- Failure mode found: **a front entering a leaf that was flat** (anatomy table). The latent of a flat leaf is undetermined
  (s is near zero, so z has no effect), and when the front arrives the latent must jump to a new shape; it overshoots, and one
  leaf then carries most of the error. Conditioning of J^T W J measured with scaled columns does not flag it. Re-fitting the
  latents from the solver's own field is tested in table 4; read its effect and its cost there.
- The thin ridge (case C) is the hard case at level 3: the solve error is well above the representation floor.
- Cost: almost all time is network evaluation at quadrature points, and the Laplacian (second derivatives) is the larger half.
  Double precision is several times slower than single on this GPU for these networks; the polynomial tree is tiny and
  overhead-bound, so its right-hand side is far cheaper. The per-leaf initial fit alone costs more than a whole polynomial solve.

**Caveats.**
- Fixed uniform tree only; no adaptivity, no mixed leaves. The polynomial tree it is compared with IS adaptive, so the
  comparison flatters the polynomial tree in unknowns per front and the decoder in simplicity.
- "Single precision" rows evaluate the network in single precision (state, 10x10 solves and scoring stay double). The
  polynomial tree was run in double only. Compare double with double for the like-for-like claim.
- Stability was probed on a coarse ladder of steps (each must divide the output interval), not bisected.
- One penalty value and one damping value were used for the main runs; table 4 has the sensitivity runs that were made.
- Timing is one machine, warm, second solve in the process; cold compile times are in the JSON.

**Reproduce.** `run_stage1.py CASE LEVEL NQ DT [key=value]`; batches in `sweep1.sh` .. `sweep5.sh`; `profile1.py`;
`anatomy1.py`; polynomial tree by `scripts/run_burgers.py --out nonlinear/out/polytree --refs /home/tahmid/Dev/patch-tree-refs/burgers2d
--dim 2 --cases devA,devB,devC,devD --plan "3:1e-2:8;3:3e-3:8;2:1e-2:8;3:3e-2:8" --repeats 2`; then `report1.py`.
