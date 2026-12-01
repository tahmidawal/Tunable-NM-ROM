# B12: speed and accuracy round for the adaptive tree solver

Registered 2026-12-01 before any B12 job. User instruction: keep pushing on speed and accuracy, aiming to beat both NM-ROM-type models and classical solvers; "get everything done"; more GPU-hours allowed.

## Questions

1. Can a better refinement rule reach the same error with fewer unknowns? The dense factorization at each tree change costs the cube of the unknown count, so this is the main speed lever left after B11.
2. How far below 1% can the solver go, and how does its error-against-work curve compare with Basilisk and the uniform solvers at equal error?
3. Does a faster, larger-memory GPU change the picture?

## What is tried

- An L2-weighted sensor (leaf amplitude times leaf width) against the amplitude sensor of B11.
- Less frequent regridding with a wider buffer.
- Tighter tolerances and deeper trees where memory allows.
- An iterative, matrix-free solve with a per-patch preconditioner was tried first and rejected before registration of any job: GMRES stalled near 1e-4 relative residual on a local test. The code is kept and marked experimental.

## Rules

Same as B11: benchmark v1 unchanged, development cases only, sealed test cohort not read, reduced-model baselines stay labelled as best-fit floors, timings reported warm and never compared across GPU types except as orders of magnitude.

## Compute

B12 tranche: 16 additional GPU-hours from 95868 allocated seconds (cumulative ceiling 153468), at most two concurrent jobs.
