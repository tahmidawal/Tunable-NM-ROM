# Brief: 4D Vlasov–Poisson example (2D in space, 2D in velocity), full study

- Worktree: `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-vlasov4d`
  (branch `exp/2026-12-17-vlasov4d`, forked from the Burgers convergence lane at `4dd136b97`)
- LANE = `vlasov4d` (write only in `experiments/vlasov4d/`; sync script already there)
- Cluster namespace NS = `/cluster/tufts/paralab/tawal01/vlasov4d/`; job-name prefix `v4_`

## Why

Coauthor Hari (2026-12-11 meeting) asked for a 4D example: "the empirical quadrature stuff will win out only in
terms of higher dimension ... look at the Vlasov–Poisson example ... it's not terribly complicated", a plasma
case where the extra dimensions are velocity. A toy version is acceptable to him, and he offered to check the setup.
The point to test: the full-order solver's cost grows with the 4D grid, the model's does not.

## Problem (default; justify any change in DESIGN.md)

Electrostatic Vlasov–Poisson, one species (electrons), fixed neutralising ion background, dimensionless units:
$$\partial_t f + v\cdot\nabla_x f - E\cdot\nabla_v f = 0,\qquad E=-\nabla_x\phi,\qquad -\Delta_x\phi = 1-\int f\,dv,$$
$x\in[0,L_x]\times[0,L_y]$ periodic, $v\in[-v_{\max},v_{\max}]^2$ truncated ($v_{\max}\approx 6$). Parametric
family: weak Landau damping $f_0 = (1+\alpha\cos(k_x x)+\alpha\cos(k_y y))\,e^{-|v|^2/2}/(2\pi)$ with parameters
($\alpha$, $k$, maybe thermal speed) drawn from a stated distribution; short horizon (before filamentation reaches
grid scale at the coarsest production grid; state the criterion). Optional second family: two-stream instability.

## Phases (each ends with a commit + sync)

1. **Full-order solver.** Strang-split semi-Lagrangian or Fourier pseudo-spectral (FFT shifts in x and v), JAX, GPU,
   float64. Validate: linear Landau damping rate and frequency for $k=0.5$ ($\gamma\approx-0.1533$,
   $\omega\approx1.4156$) within 1%; mass conserved to round-off; energy and $L^2$ drift reported; order in Δt
   (Strang = 2) by halving. Grids 16⁴, 32⁴, 64⁴ (64⁴ ≈ 1.7·10⁷ points; check memory), maybe 96⁴ for references.
2. **Setup note for Hari.** Write `experiments/vlasov4d/SETUP-FOR-HARI.md`: equations, domain, parameters and their
   distribution, discretisation, validation results (generated figure + numbers). Commit + sync and CONTINUE
   (do not wait for him); the coordinating session forwards it.
3. **Model.** The project's current method in 4D: ordered coordinate-network bank trained on solver snapshots,
   span solve with the test rule, off-mesh quadrature (Gauss or lattice rules in 4D). The current implementations
   are 2D/3D: Burgers `experiments/jcp-combined/` and `experiments/conv-complexity/c2order.py`, NS 3D
   `experiments/unified-head-span/`. Generalise to 4D inside your lane, with unit tests (e.g. reproduce a 3D result
   with the 4D code restricted, or an exactly representable field). Training cases and test cases disjoint, seeds
   recorded; a held-out test cohort fixed in DESIGN.md before it is first evaluated.
4. **Study Q1–Q6** as in the common rules, with emphasis on Q5 (cost vs n in 4D for solver and model) and Q6
   (quadrature points m in 4D). Comparators: same-grid solver, coarse-grid solver, second-order solver, spectral
   solver where available. Mention in the report (no runs needed) that specialised low-rank tensor Vlasov solvers
   exist as a stronger comparator.

If the model cannot reach a useful accuracy (say worse than 1% median relative error) within the budget, do not
tune indefinitely: report the negative result honestly with what was tried, and stop with QUESTION.md.

Follow the common rules below exactly.
