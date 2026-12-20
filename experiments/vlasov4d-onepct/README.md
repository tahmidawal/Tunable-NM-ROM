# Vlasov–Poisson accuracy and cost

Start with the generated [report](REPORT.md) and [design](DESIGN.md). Changes to the production plan follow the original registration. [BRIEF.md](BRIEF.md) contains the original request.

## Replay

From this directory run `bash reproduce.sh --check` for source, job, checksum, coefficient, negative-control, aggregation and report checks. Use `bash reproduce.sh --write` to regenerate audited summaries, figures and Markdown. The verifier reads the original cost-split archives from the sibling worktree specified in the brief. It reads the original network weights from the studies in this worktree. Each job also contains the staged copy in `runs/<attempt>/weights.npz`. Large archives listed in `LARGE_FILES.sha256` must be present locally. No data are generated on the CPU.

For fresh cluster runs, the signed-off settings, source files and submission script are archived together in each attempt. Stage from the corresponding committed source, with a fresh alphanumeric attempt name and an idle lane slot. For example, from this directory the diagnostic path is

```bash
bash cluster/stage.sh newL diagL a100 45 48
bash cluster/submit.sh newL
# Use the numeric ID returned by submit.
bash cluster/await.sh newL "$job_id"
```

The last arguments of stage are GPU type, minutes and host memory in GiB. Submission checks queue, cap, unique directory and source bytes. Collection requires terminal accounting, verifies checksums and removes that attempt's cluster directory. The archived batch file identifies the commit, configuration and execution environment. The H100 diagnostics were changed to A100 in the pending queue as recorded in `checks/queue.txt`. The first cold-beam comparison bN is excluded by amendment B2.

## Evidence

- `diagnose.py` changes one timing parameter at a time. `audit.py` independently evaluates neural features and replays the original cost-split samples and the fresh full-grid controls.
- `study.py` times the trained bank and exports orthogonal projections, residual norms, coefficients, field samples, density and error blocks. `verify_model.py` reconstructs the error and moments without importing JAX.
- `schemes.py` implements the uniform solvers. `compare.py` uses the exact same query timer for bank and comparators. `verify_match.py` checks the scores, density and decoded samples. `matched.py` repeats the pass and minimum-time selection on paired case draws.
- `dimensions.py` implements the separate symmetry experiment. `verify_dim.py` checks the additive-field inner products on the complete grid.
- `report.py` generates the report and coordinator log entry. `figures.py` regenerates the figures. All accepted summaries and negative-control counts are in `checks/`.
- The stretch experiment uses `long_fit.py` and `longer.py`. The new checkpoint and training evidence are in `runs/fitN/output/`. The original and retrained models share the same fresh evaluation cases in `runs/longN/`. See `verify_long.py` for the separate best-in-span projection.

## Follow-up verification

- [COMMON-MENU.md](COMMON-MENU.md) contains the common grid and step searches. The final cold-beam refinement reports every first-case rejection and the timed survivors. [HISTORY.md](HISTORY.md) keeps the earlier unequal menus separate.
- [COUPLED-MENU.md](COUPLED-MENU.md) gives the dimension-specific development sweeps, solver timings, native and transfer rankings, errors and intervals. The two oblique cohorts have distinct seeds. The second development search reuses the first learned basis.
- `real.py` implements the conservative local update. `revision.py` contains the common menu and field tests. `framewise.py` retains separate native output buffers. `focus.py` implements the additional cold-beam screen.
- `revise.py --check` replays bank values and errors using raw samples without loading reference projections. `verify_revision.py` checks field orders, screen failures and sample corruption tests. Full-grid checks still use archived sums and projections. `verify_oblique.py` independently reconstructs the ordered representation and replays all saved development solutions.
- `oblique.py` runs both the Cartesian marginal control and the coupled studies. `plots_revision.py` draws single-job timing figures with an aligned worst-error row for each method. The full CPU reproduction command above checks all archives including these additions.
