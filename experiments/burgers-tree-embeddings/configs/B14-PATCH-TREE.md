# B14: non-overlapping patch tree, 3D Burgers and Navier-Stokes

Registered 2026-12-02. User request (2026-12-02): "try it for the 3D Burgers problem, and then ... the Navier-Stokes
problem as well. Also, create a fresh repository ... that can be reproduced by my coworkers or co-authors."
"Continue autonomously, get it all done."

## Why the architecture changes

A local test on a real 2D tree of the B12 method (473 stacked overlapping patches, 9,933 unknowns) showed
that 2,871 of the mass matrix's eigenvalues (29%) are below 1e-6 of the largest. Conjugate gradients with a
per-patch preconditioner, and with exact per-level solves swept over the levels, both stall near 0.3-0.5%
field error after 20-160 iterations. The stacked overlapping basis therefore needs a dense factorization,
whose cost grows with the cube of the unknowns; that cannot reach 3D.

B14 keeps the tree, the shared local polynomial shapes and the solution-driven refinement, and changes the
patches: they no longer overlap and are orthonormal on their own cell, and neighbours are coupled by face
fluxes (a discontinuous Galerkin discretization). The mass matrix becomes the identity, time stepping is
explicit (RK4), and one step costs a fixed amount of work per leaf in any dimension. Children receive the
parent's polynomial exactly on refinement. Code: `atree/` (tree.py, dg.py, solver.py).

## Runs

- 2D benchmark v1 development cases, viscosity 0.001: degrees 2-5, tolerances 3e-2 to 3e-4.
- 3D benchmark cases, viscosity 0.002: degrees 2-4.
- Navier-Stokes: defined in the B14 review once the Burgers runs are in.
- Scoring unchanged: relative L2 on a uniform grid against the benchmark's spectral reference.
- Sealed test cohort not read.

Budget: within the existing cumulative ceiling of 153468 allocated GPU-seconds (25237 s unused at registration).
