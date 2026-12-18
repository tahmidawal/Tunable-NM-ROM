# Larger-grid Vlasov–Poisson

Read [the report](REPORT.md), [the registration and pilot](DESIGN.md), [the lane brief and correction](BRIEF.md) and [the lab entry](LAB-LOG-ENTRY.md).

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
