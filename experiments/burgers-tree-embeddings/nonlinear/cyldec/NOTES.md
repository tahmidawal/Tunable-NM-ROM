# Cylinder decoder experiment log

## 2026-12-07 — start

Working alone in the existing authorized worktree, writing only this folder and owned `cy*` cluster bookkeeping. The task-specific write restriction supersedes the general canonical lab-log append rule. No new branch, worktree, or merge is requested. Training excludes Reynolds 100 and 95; the sealed cohort remains unopened.

Read the canonical lab-log current state and relevant learned-tree review entries, paper rules, periodic incompressible and acoustic-failure reports, released cylinder implementation and result tables, earlier cylinder ROM report, and Burgers learned/POD patterns. Prior incompressible learned leaves save coordinates in some regimes but do not beat polynomial runtime; the periodic tree Poisson is costly. Cylinder forces depend on mask placement, so agreement at one mask is insufficient verification.

Implementation starts with a mixed-degree velocity–pressure projection on the nonperiodic tree. Pressure uses the actual discrete divergence and its mass-adjoint gradient; this makes the projection residual measurable rather than assuming a separate Laplacian is compatible. Geometric multilevel preconditioning, warm starts, weak DG transport/diffusion, and implicit local Brinkman damping are planned. Polynomial force verification precedes training.

No results or performance claims yet. Local GPU work is restricted to short fixtures under one `jaxrun`; allocation limit is 50 GPU-hours, at most three owned A100 jobs. Cluster queue initially empty; paralab disk has room.

### Compatible projection fixtures

Uniform and mixed-level tests pass; numerical evidence is in `evidence/check_projection.json`. The no-cylinder Poiseuille run is retained in `evidence/poiseuille.json`. These are local correctness fixtures, not comparative timings. Local accounting conservatively charges one minute per fixture, including initialization. The first cylinder pilot will measure levels 2 and 3 with polynomial degree 3 and unchanged released mask parameters. Full developed statistics are not yet available.
