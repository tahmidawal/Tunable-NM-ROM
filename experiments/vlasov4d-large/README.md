# Larger-grid Vlasov–Poisson

Read [the combined report](REPORT.md), [the original registration](DESIGN.md), [the nonlinear registration and amendments](DESIGN-v2.md), [the lane brief and scheduling correction](BRIEF.md), [the nonlinear follow-up](BRIEF-v2.md) and [the lab entry](LAB-LOG-ENTRY.md).

## Check the evidence

Run these commands in this directory on the project GB10. The first checks the generated documents and plot against the recorded data. The second also recomputes the numerical gates, compares archived sources with local Git history, and repeats the bootstrap and its independent replay. Source verification needs this experiment's original Git history. The code-only backup has different commit identifiers.

```bash
bash local.sh publish.py --check
bash reproduce.sh
```

All local commands use the coordinator's admission wrapper. No new cluster jobs or simulations run during verification. `audit.py` checks the reference hierarchies, logs, digests and job directories. `verify_panels.py` reconstructs readouts and trajectories from compact evidence in `runs/`. The timing and physical data come from the same calls. Each case's timing arrays are in `output/result.json` alongside the compact NumPy arrays. The independent replay reads the raw timing and error arrays, rechecks the menu and seeded order, sorts eligible solvers by time and refits the exponents using polynomial regression.

## Execution order

The nonlinear solver and pilot are in `physics.py`. The learned bank and weak solve are in `neural.py`. The matched and scaling paths are in `measure.py`. `driver.py` binds each cluster invocation to the Slurm job and staged configuration. The stage script copies committed bytes, then the submission script verifies digests and enforces separate directories and the queue cap. Collection requires terminal accounting and checksum verification before deleting the corresponding job directory.

The original registration precedes the pilot. Its verified evidence precedes training. The frozen checkpoint precedes every held-out request. `cluster/evaluation.tsv` lists the original held-out job identifiers for provenance. Do not reuse those identifiers or attempt names for a new run. The archive includes the actual batch scripts, code, logs, source revisions, data generation parameters and hardware.

## Nonlinear extension

The V2 sources and data live in [v2](v2/). The combined verification command replays V1 and then [the nonlinear checks](v2/reproduce.sh). The original coordinator check is archived unchanged in [coordination/verify](coordination/verify/). Its paths refer to the coordinator's working environment.

For V2, [the classical pilot](v2/checks/pilot.json) precedes the frozen nonlinear design. The ordered bank was learned from the reference snapshots. [The independent decoder](v2/verify_panels.py) rebuilds the trained spatial and velocity functions, evaluates their full trigonometric interpolants with a common refined lattice, and reconstructs the relative norm via orthogonal projections. [The fit code](v2/fits.py) uses common passing grids only. [The second implementation](v2/crosscheck.py) checks the seeded timing order, paired bootstrap selection, conditional intervals and all scaling slopes.

The original matching attempt was excluded on the GPU memory gate. Its partial outputs are preserved under [v2m](v2/runs/v2m/) and reported separately. [The retry](v2/cluster/retry.tsv) supersedes only the matching row of [the original allocation list](v2/cluster/evaluation.tsv). V2 does not reuse the V1 timing results or network. All source paths in the staged manifests refer to their original commit. Full history is necessary for provenance verification.

## V2-A3 · Post-data fairness amendment

The [coordinator verification directory](coordination/verify-v2/) is a verbatim archive, including the coordinator's original paths. Reproduction uses the checked-in JSON and NumPy evidence directly. The coordinator's serialized table is not loaded.

The [amendment](DESIGN-v2.md) retains the original registered estimates and expands the classical menu on the already observed cases. [The solver](v2/delta.py) evolves the perturbation, applies the known analytic background change during the kick, and zero pads its Fourier spectra for output. [The validation gate](v2/validate_delta.py) compares to the full solution on a finer grid before timing. The [allocation list](v2/cluster/amendment.tsv) identifies the validation and timing jobs. The [new fit script](v2/amendment.py) checks the original and expanded menus on a common GPU and writes its analyses separately from the registered tables. The main reproduction command includes these checks.
