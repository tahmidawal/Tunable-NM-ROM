# Cost versus mesh size

The [brief](BRIEF.md), [pre-registration](DESIGN.md) and [machine-readable plan](plan.json) specify the study. The authoritative inputs for the published curves are the hash-checked per-job archives under `runs/`. Each timed panel uses one allocation and one GPU. The output grid counts physical points or Dirichlet intervals per axis.

## From the archived evidence

The plotting and analysis programs require NumPy and Matplotlib. The reference rendering environment is the Tufts virtual environment. The cluster wrapper stages the committed archives, extracts the original source bytes for each attempt from its Git revision and compares those bytes against each manifest. It then tests the statistics, runs the fits, generates the report and figures and runs each generator again with `--check`. Auxiliary rendering job time is tracked separately from simulation time in `checks/accounting.json`. The rendering does not rerun any simulation.

|Program|Input|Output|
|---|---|---|
|`analyze.py`|Job IDs, accounting, source and result manifests, logs, individual calls and diagnostic arrays|Summary JSON and one JSON per figure|
|`make_report.py`|Summary and offline basis JSON|Report, coordinator entry and comparison JSON|
|`figures.py`|Per-figure JSON files|PNG files|
|`test_stats.py`|Synthetic case effects and deliberately corrupted samples|Bootstrap, window and archive assertions|

The first three scripts support `--check`. PNG byte identity depends on the renderer version and fonts. Markdown byte identity requires only the retained JSON and the renderer source.

## From the frozen models

Use the production source revision listed in each archive. Stage a fresh numeric attempt suffix for a rerun. The original job names and directories must never be reused. Run the shell scripts from this directory. The existing simulation attempts are the records for the study.

- `local.sh smoke.py` runs the tiny solver checks on the GB10 when the launch guard admits the process. Keep the resulting `checks/smoke.log`. No job can be submitted without a passing smoke.
- `cluster/stage.sh` takes an attempt such as `b2_2` and a GPU type. It copies selected committed dependencies as they appear in the source tree. Large checkpoints remain in their original archive and are referenced by their SHA256 in the staged manifest. The NS cube uses the read-only seed-zero checkpoint paths in the predecessor's `MODELS.sha256`. Each simulation regenerates its cases from the recorded seeds.
- `cluster/submit.sh` takes the same attempt, checks the lane budget and active job count, then submits once under a lock. `cluster/eligibility.sh` records amendment A1 for the eligible pending jobs. `cluster/collect.sh` checks terminal accounting, downloads outputs and logs, verifies hashes and removes only the corresponding verified directory.
- `cluster/report.sh` stages an isolated `report_N` attempt from the committed archives. Follow with the same submit and collect scripts. `cluster/publish-local.sh` copies the checked documents and figures into this lane and aggregates scheduler accounting. It does not publish externally.

## Reading an archive

Each successful `archive/output/result.json` lists the complete plan, source commit, job and device, measured parameters, solver validation and method-by-side rows. Each row points to the exact returned samples and diagnosis arrays of every repetition. Identical files are reused only after exact array comparison. `Model_*.npz` also holds the reduced state and moving centers when applicable. `references.npz` contains the score-grid reference for each case. Phase-space `equilibrium.npy` supplies the background distribution. The independent reconstruction runs on the node after reopening the files. Timing arrays are in seconds. The report converts to milliseconds.

The code-only mirror carries the lane and raw evidence below the size cap. The original source history and referenced models are required for a full source audit or a fresh simulation.

## Coordinator follow-up

The raw query archives, resampling draws and registered windows are unchanged. The generated [comparison data](checks/comparisons.json) distinguish the ratio of endpoint median errors from the post-data comparison of different native grid sizes. The latter excludes upsampling. The [basis benchmark](checks/basis.json) records the separate preparation of each Burgers grid. See [the coordinator's original scripts](coordination/verify/README.md) for the independent checks.

Use `bash cluster/report.sh report_N` with a fresh numeric suffix to replay the stored setup measurements, followed by the submit, collect and install steps above. The A6 measurement used `--basis` on the staging command to request one H200 for at most one hour and run `basis_build.py` before regenerating the report. The shared constructor has a tiny local check in `smoke_basis.py`. `make_report.py --check` checks both Markdown documents and the derived comparisons JSON. `figures.py --check` checks all rendered images, and `analyze.py --check` checks the original results summary and figure data.
