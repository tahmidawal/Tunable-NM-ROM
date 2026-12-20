# Maximum resolution study

Read [the registered design and amendments](DESIGN.md), [the report](REPORT.md), [the point table](points.csv) and [the paired comparisons](comparisons.csv). Only jobs with a successful local verification contribute to timing plots. Screens that failed a numerical gate stay in the point table. Files in `checks/` cover tiny smoke tests and earlier development checks.

The primary protocol is A7 in [delivery7.json](delivery7.json) with the exact schedule expansion in [menu7.py](menu7.py). Jobs end in `q_1`. A8 (`b2q_2`) expands the Burgers 2D search at the cheap end. A9 (`hardq_2`) raises the 3D flow source limit after the primary spectral solver had no strict development pass. These checks reuse cases in separate H200 allocations and contribute no additional primary comparisons. The earlier reports are archived in Git at `155c7072eb` and `09381df4f3`. Their headline verdicts are superseded. The first study's coarse Vlasov errors did not test the interpolated field.

## Reading the results

Filter `comparisons.csv` to `study=A7`, `selection=blind`, `rule=median`, `series=single` and `part=core` for the eight primary comparisons. The two 3D flow models share a comparator. A strict rule independently reselects both sides with the worst case also at target. Optimistic rows permit evaluation-informed replacements. The replacement columns mark which choices changed. The total rows show what happens when returning each requested output size using the same choices. Rows labelled batch record per-request time for a vectorized batch on the common grid.

Each clock is in milliseconds. In `points.csv`, `native_ms` covers the computation on side `mesh`, including bank evaluation when applicable. `convert_ms` charges each method to reach the agreed side `K`. Together these constitute `core_ms`. The fixed operator from `K` to `n` costs `output_ms` and is timed separately for each method. Component medians need not sum to `total_ms`. The direct float32 probes use `series=highest` or `series=default` for the decoder precision. The job-wide precision stays highest.

Join the model or standard cell to `points.csv` by job and cell. The `choice` field identifies the development cell within the job. The `evidence` path locates all repetition arrays. In each JSON record `runs[].lattices` stores the errors on aligned and, when applicable, shifted nodes. A case contributes its maximum over evolved times and lattices. All CSV errors, spreads, bands, shares and margins are fractions. Ratio is standard time divided by model time. Margin is the fraction of standard time saved. Both are blank unless both sides qualify.

## Rebuild

From this lane, run the CPU-only report and compare the resulting Markdown, CSV and PNGs byte for byte.

```bash
bash report.sh make_report.py --check
bash report.sh check_results.py
```

Omit `--check` to regenerate. The report and plots need the per-job JSONs, verification summaries and the same Matplotlib environment and fonts. The second command reads the repetitions independently of the generator and checks both tables, report links and PNG resolution. To repeat the checks with the full local evidence packs, use the following commands in this lane.

```bash
sha256sum -c LARGE_FILES.sha256
for job in runs/*/job.id; do
  attempt=${job%/job.id}
  bash report.sh verify.py "${attempt#runs/}" || exit 1
done
bash report.sh make_report.py --check
```

Every attempt has a submission log, a Slurm accounting line and a removal receipt. `archive/MANIFEST.sha256` covers the exact staged source files and inputs. `archive/ARCHIVE.sha256` covers log and output members at collection. `evidence.tar` holds the raw sample, reference, state and diagnostic arrays under their original output paths. The large packs stay in the local worktree with their SHA256 entries committed. The code-only mirror carries the small result and verification files. Rechecking the raw evidence also requires access to the original Git objects, including the pre-existing large frozen checkpoints.

## Workflow

`local.sh` runs each tiny smoke under the shared slot guard. Production uses `cluster/stage.sh`, `cluster/submit.sh` and `cluster/collect.sh` in order with one unique attempt name. `cluster/progress.sh` fetches a provisional snapshot only. The collector requires terminal accounting, checks the logs and hashes and removes the matching remote directory. `archive.sh` packs the downloaded arrays, then `verify.py` checks the jobs against Git and independently scores those arrays. For the new jobs `pack_checked.sh` removes redundant loose arrays after verifying exact contents against the local pack. No script here appends to the canonical lab log.

```mermaid
flowchart LR
    A[Frozen bank] --> B[Development cases]
    B --> C[Select model and standard settings]
    C --> D[Time held-out trajectories]
    D --> E[Replay and perturb saved outputs]
    E --> F[Verify pulled samples]
    F --> G[Tables and figures]
    classDef frozen fill:#ddebf7,stroke:#264f76
    classDef measured fill:#d7f1e9,stroke:#087777
    classDef checked fill:#fce6bc,stroke:#bf7a19
    class A,C frozen
    class B,D measured
    class E,F,G checked
```
