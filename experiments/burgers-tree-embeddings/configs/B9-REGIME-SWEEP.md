# B9: classical-only viscosity regime sweep

Registered 2026-11-30 before any B9 job, at the user's explicit instruction after the B8 closeout (`configs/B8-REVIEW.md`).

## Question

At which viscosity, if any, does a **uniform** classical solve of the study's Burgers equation need a fine grid to reach 1% error at the five evolved output times? Local refinement can only save cost where a coarse uniform solve fails. At the viscosities used so far (0.02, 0.01, 0.005) the retained reference ladders already agree between 128 and 256 modes to better than 0.001%, so the regime tested so far gives refinement nothing to save.

## Design

Driver: `regime_sweep.py`. No ROM, no network, no training, no sealed cohort; the four named development definitions in `neural/named_cases.json` (broad smooth field, compact pulse, thin diagonal ridge, two unequal pulses) are the only inputs.

- Viscosities: 0.005 (current), 0.002, 0.001, 0.0005, 0.00025. Same domain, boundary, end time 0.25 and output times.
- Spectral sine / ETDRK4 (the study's verified reference integrator, `neural.named_references.trajectory`) at 32, 64, 128, 256, 512, 1024 modes per axis, time step at most 1/(8N). Levels up to 512 are repeated at half the time step. The ladder climbs to 2048 when 512 and 1024 differ by more than 0.02%, and to 4096 when 1024 and 2048 differ by more than 0.1% and the job's time budget allows.
- Reference: the finest finite level. Allowance: its difference from the next level plus the 512-mode half-time-step change. `reference_converged` requires the allowance at or below 0.1%.
- Finite differences (`fd_reference.make_solver`, central and sign-upwind, Crank-Nicolson with Rannacher start) at 64 to 2048 intervals, time step at most 1/(2L), scored at their own nodes against the spectral reference.
- Reported per case and viscosity: smallest resolution meeting 1%, 0.5% and 0.1% (worst of the five evolved times plus allowance); actual 4096-square witness of the 64-mode solve and of the coarsest passing solve; warm solve seconds; the area fraction holding 90% of the squared error of a coarse solve (is the hard part localized?); maximum gradient and a front-thickness estimate.

## Decision rule (fixed before running)

- If every case and viscosity is met at 1% by 128 modes or fewer: refinement has no job on this equation in this range; recommend leaving this Burgers family.
- If some regime needs 1024 modes or more for 1% **and** the coarse-solve error is localized (small area fraction): that regime is a legitimate test bed for local refinement.
- Anything in between is reported as measured, without advancing a method.

An unconverged reference at the top level is itself reported as "needs more than the finest level run", never as a pass.

## Limits

- Timings are single-GPU solver seconds from one allocation, warm where a repeat was affordable. They exclude output synthesis at 4096 square and are not a paired runtime benchmark.
- Finite-difference errors are nodal; interpolation to a finer output grid would add error.
- Spectral methods are the strongest uniform comparator for these smooth-boundary problems; low-order adaptive codes would need more cells for the same error. No adaptive-mesh classical solver is run here.
- This sweep says where refinement could matter. It does not test any tree or neural model.

## Compute

Two jobs (cases 0,1 and cases 2,3), 90 minutes maximum each, one A100 each. B9 cap 10800 allocated GPU-seconds; cumulative ceiling lowered to 73761 seconds (inside the previously authorized 78863). At most two concurrent jobs.
