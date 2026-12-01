# B11: adaptive tree solver and NM-ROM-side baselines

Registered 2026-11-30 before any B11 job. User instruction: continue autonomously, fix the listed weaknesses, and compare against NM-ROM methods; the user also allowed more GPU-hours if needed.

## Framing (user, 2026-11-30)

The contribution is adaptive refinement brought to reduced models. The primary comparison is against other reduced models trained on the same data (POD, autoencoder NM-ROM, coordinate-network NM-ROM, a fixed non-adaptive tree). Classical solvers (spectral, finite differences, Basilisk) stay in the tables as context.

## What B11 builds and measures

1. `adaptive_tree.py`: the stacked patch tree as a time-stepping Galerkin solver. Refinement and removal during the solve come from a smoothness sensor on the current numerical solution only. All integrals are on the leaves. No reference enters a solve.
2. `adaptive_tree_solve.py`: runs it on the benchmark v1 development cases at viscosity 0.001; scores afterwards against the frozen references.
3. Ablation: the same solver with the tree frozen after initialization.
4. Reduced-model baselines trained on an extended training cohort, reported as best-fit (projection) errors, which are lower bounds on the error any solve with that model could reach.

## Rules

- Benchmark v1 definitions and references are unchanged. Extra training cases are an appended cohort and are never used for scoring.
- The sealed test cohort is not read.
- Tolerance, level and time-step settings are chosen on the development cases; this is development evidence, not confirmation.
- A baseline's best-fit error is not its solve error and is labelled as a floor. No cost claim is made against a baseline that was not solved.

## Compute

B11 tranche: 16 additional GPU-hours from 69618 allocated seconds (cumulative ceiling 127218), at most two concurrent jobs.
