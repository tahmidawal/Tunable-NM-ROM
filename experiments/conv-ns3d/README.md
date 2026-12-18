# Three-dimensional Navier–Stokes convergence studies

The [harder-family report](REPORT.md) includes the fresh matched comparison. See the [v2 reproduction guide](v2/README.md) for the full audit with `bash v2/finalize.sh --check`. The [original-family report](REPORT-v1.md) is preserved byte for byte. The instructions below describe the original experiment.

## Original-family Navier–Stokes convergence lane

Read `BRIEF.md` and `DESIGN.md` for the scope and registered comparisons. The original network is read from the parent cost study, with the hash in `plan.json`. The two production drivers use the same bank and solver. The mesh job owns every timed ladder. It compares different input sizes for the full and reduced solvers, so its cost exponents are not matched speedups.

Run from this directory. The smoke and local analysis wrapper uses one memory-limited process at a time.

- `bash local.sh smoke.py` checks a tiny divergence-free bank, both shifted rules and independent decoding. `bash local.sh smoke_driver.py core` and `bash local.sh smoke_driver.py mesh` cover the case pipelines at reduced sizes. `bash local.sh test_stats.py` exercises the bootstrap and both-end qualification.
- The original launches used `bash local.sh cluster/stage.py mesh1` then `bash cluster/submit.sh mesh1` and the same commands with `core1` and the amended retries `core2` and `mesh2`. The stager takes the committed sources from Git and verifies local identity. Attempt directories cannot be reused.
- `bash process.sh mesh1`, `bash process.sh core2` and `bash process.sh mesh2` collect a terminal job if necessary and verify it, including a comparison with archived development scores. The independently evaluated per-frame scores are retained in the result JSON, alongside the hashes of coefficient, centre and stationarity archives. Full fields are regenerated on the cluster from the seed, not transferred. Collection verifies output and log checksums before remote cleanup.
- `bash finalize.sh` rechecks the acceptance records and fits all six questions, then regenerates the report and the entry for the coordinator. `bash local.sh make_report.py --check` compares both documents and the generated SVG byte for byte.

The staged input directory is disposable. `archive/PROVENANCE.json` identifies every staged source by git revision and content hash. Keep the source branch for reproduction. Only the code-only mirror is pushed.
