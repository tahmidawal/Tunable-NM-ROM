# Cylinder decoder experiment log

## 2026-12-07 — start

Working alone in the existing authorized worktree, writing only this folder and owned `cy*` cluster bookkeeping. The task-specific write restriction supersedes the general canonical lab-log append rule. No new branch, worktree, or merge is requested. Training excludes Reynolds 100 and 95; the sealed cohort remains unopened.

Read the canonical lab-log current state and relevant learned-tree review entries, paper rules, periodic incompressible and acoustic-failure reports, released cylinder implementation and result tables, earlier cylinder ROM report, and Burgers learned/POD patterns. Prior incompressible learned leaves save coordinates in some regimes but do not beat polynomial runtime; the periodic tree Poisson is costly. Cylinder forces depend on mask placement, so agreement at one mask is insufficient verification.

Implementation starts with a mixed-degree velocity–pressure projection on the nonperiodic tree. Pressure uses the actual discrete divergence and its mass-adjoint gradient; this makes the projection residual measurable rather than assuming a separate Laplacian is compatible. Geometric multilevel preconditioning, warm starts, weak DG transport/diffusion, and implicit local Brinkman damping are planned. Polynomial force verification precedes training.

No results or performance claims yet. Local GPU work is restricted to short fixtures under one `jaxrun`; allocation limit is 50 GPU-hours, at most three owned A100 jobs. Cluster queue initially empty; paralab disk has room.

### Compatible projection fixtures

Uniform and mixed-level tests pass; numerical evidence is in `evidence/check_projection.json`. The no-cylinder Poiseuille run is retained in `evidence/poiseuille.json`. These are local correctness fixtures, not comparative timings. Local accounting conservatively charges one minute per fixture, including initialization. The first cylinder pilot will measure levels 2 and 3 with polynomial degree 3 and unchanged released mask parameters. Full developed statistics are not yet available.

### First cluster pilot and next cost lever

`cypilot01`, job 7971999, source `708098737`, A100, submitted through the owned wrapper and immediately recorded in `2069beec9`. The degree-three level-two startup pilot reaches time 0.2, with mean CG iterations near six per pressure solve. This is not developed flow and supports no force claim. The explicit penalty limits steps even on coarse meshes; the retained pilot will remain a control while an implicit-viscosity/penalty projection is implemented and checked against the identical weak spatial operator. No timing comparison across jobs will be made.

A divergence-free polynomial complement for the prospective learned leaves passes volume divergence, zero-normal-trace and mixed-face weak-divergence checks (`evidence/complement.json`). It is an architectural constraint only. There is no trained model yet. A syntax typo in the fixture was fixed before it ran; no numerical result was discarded.

### Waiting for developed-flow verification

The implicit polynomial run `cypoly02` (7972431, source `1edd0baa7`) and same-allocation scheme check `cyscheme02` (7972451, source `98f9bdbba`; identical solver code) are queued. Scheduler estimates at the last check are around 20:37 and 21:02 UTC; estimates can move. The owned pending-job limits and conservative GPU accounting remain enforced. The explicit startup pilot was checksum-collected into this folder and its remote job directory deleted; retained JSON and manifest are committed.

Added prospective extraction and training code, but have not generated training data or trained a flow model. Exact parent moments pass a cubic transfer fixture; extraction rejects both scored Reynolds numbers. The shared homogeneous decoder and fused tangent pass arithmetic/gradient checks on synthetic inputs, explicitly not a learned-flow result. Training requires a polynomial Re100 result with all four force targets met; Re80 is reserved for training-validation selection. Final force and step/Poisson admission remains stricter.

`REPORT.md` and `SUMMARY.md` are generated provisional status documents; every absent result is marked pending. They must be regenerated and rewritten around the completed experiment before closeout.
