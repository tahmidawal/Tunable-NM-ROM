# Problem gallery

Open [the field report](REPORT.md) for the results and full-size images. The [brief](BRIEF.md), [registration and amendment](DESIGN.md), [frozen plan](plan.json) and [lab entry](LAB-LOG-ENTRY.md) belong to this lane. The coordinator owns the canonical log. [LARGE_FILES.sha256](LARGE_FILES.sha256) records that no committed lane file exceeds 50 MB.

## Read or rebuild the report

Run from `experiments/problem-gallery/`. The CPU wrapper selects the project interpreter and keeps caches in this directory. The report check needs only the committed lane. It compares both generated Markdown files byte for byte.

```bash
bash cpu.sh report.py --check
```

The following commands verify the evidence against the source worktrees. They use the full local research checkout, including archived arrays and the manuscript at the recorded revision.

```bash
bash cpu.sh audit.py --check
bash cpu.sh verify_fields.py --check
bash cpu.sh sources.py --check
```

- `audit.py` checks logs, hashes, per-frame errors, swapped cases and shifted times. It also fits the wave rates and compares them with the dispersion relation. [Amendment A2](DESIGN.md#a2--post-run-correction-after-independent-verification) supersedes the archive's absolute-change control test. See [the per-case tables](REPORT.md#negative-controls-by-case) for the true peak, wrong peaks, ratios and verdicts. The audit prints the failed controls. Its `--check` option verifies that the saved findings, including failures, reproduce.
- `verify_fields.py` evaluates the frozen plasma factors from the saved coefficients and checks the slices and density histories used for the plots. It also compares checkpoints, reconstructs the initial fit, and re-scores the wave coefficients against [r2l](../vlasov4d/runs/r2l/output/) and [r2t](../vlasov4d/runs/r2t/output/). [The field checks](checks/fields.json) include upstream sample digests and frame scores. Only the samples have an independent archived reference.
- `sources.py` checks printed percentages against the underlying runs and records the source file digests. It reads this checkout and the neighboring worktrees for `vlasov4d-large`, `ns2d-width`, `joint-refinement` and `jcp-paper`. See [the source index](checks/context.json).
- To regenerate the evidence JSON files, run the checks in that order without `--check`. Review any differences before rebuilding. `register.py` was used once before production to freeze the case ranks in `plan.json`. Changing those ranks would change the study.

To rebuild the figures and documents from the archived evidence, run

```bash
bash cpu.sh plots.py
bash cpu.sh report.py
bash cpu.sh report.py --check
```

For an individual family, pass its tag to `plots.py`. The available tags are `b2`, `b3`, `easy`, `shear`, `hard`, `landau`, `stream` and `beam`. No training or new GPU solves are needed to view or redraw these figures.

## Follow a figure to its source

Look up the family under `panels` in [the audit](checks/audit.json). The `folder` points to the successful attempt's `archive/output/`. The image name contains the case ID, which indexes `parameters` in `result.json` and selects `case<ID>.npz`. The run record preserves seeds, grid and step settings, device, precision, job ID and source commit.

- For Burgers and the fluids, `ref` and `model` include the initial state. Both arrays use the same scoring nodes. Coefficients and shifts are stored alongside the fields.
- For the plasma, `ref` contains the initial and evolved slices and `density` contains the corresponding electron densities. Per-setting slices and `_rho` arrays contain evolved outputs. `_dense` stores more frequent density frames for the weak waves. The separate coefficient files store `W` and `start`. `_blocks` records squared norms by frame, spatial block, lattice and statistic. The statistics cover the reference perturbation, prediction error, re-decoding gap, wrong case and wrong time. [signal_check.py](signal_check.py) defines the layout.
- The full phase-space grids were streamed during the jobs. Recomputing a full reference requires the cluster. Each archive includes input and collection checksums and the scheduler logs. The first failed spatial attempts retain their logs separately from the successful outputs.

## Replaying the solver jobs

The original job source revision was `7116436276277e71d563e8f193dd891cffe7afd7`. [The staging script](cluster/stage.sh) lists the source paths and checkpoints taken by content from the research checkout. Large inherited inputs such as `jcp-combined/inputs/model_W1024/bank.pkl` are covered by the job input manifests. The 3D fluid loader checks the external read-only bank, operator and head files listed in [MODELS.sha256](../conv-ns3d/v2/MODELS.sha256). The small nonlinear checkpoint is stored in `beam/`.

The two guarded local smoke commands are `bash local.sh smoke.py` and `bash local.sh smoke_io.py`. Their logs are under `checks/`. Full runs use Tufts. The cluster scripts take an attempt name formed from the family tag, an underscore and an unused integer. Staging additionally takes the GPU type. The sequence is `cluster/stage.sh`, `cluster/submit.sh` and, after termination, `cluster/collect.sh`, each through Bash. Never reuse a recorded attempt. The submission script checks the mirror, budget, queue and exclusive job directory. Collection checks the archive before removing the private remote directory. The audit expects a single accepted attempt per family in this frozen study.
