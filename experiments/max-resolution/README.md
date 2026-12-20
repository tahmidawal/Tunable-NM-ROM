# Maximum resolution study

Read [the registered design and amendments](DESIGN.md), [the report](REPORT.md) and [the point table](points.csv). The point table stores errors as fractions. Only runs with a successful local verification contribute to timing plots. The files in `checks/` cover local smoke tests and the early development snapshot, which has no role in the analysis.

## Rebuild

From this lane, run the CPU-only report and compare the resulting Markdown, CSV and PNGs byte for byte.

```bash
bash report.sh make_report.py --check
```

Omit `--check` to regenerate. The report and plots need the per-job JSONs, the verification summaries and the same Matplotlib environment and fonts. To repeat the independent checks with the full local evidence packs, use the following commands in this lane.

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

`local.sh` runs each tiny smoke under the shared slot guard. Production uses `cluster/stage.sh`, `cluster/submit.sh` and `cluster/collect.sh` in order with one unique attempt name. `cluster/progress.sh` fetches a provisional snapshot only. The collector requires terminal accounting, checks the logs and hashes and removes the matching remote directory. `archive.sh` packs the downloaded arrays, then `verify.py` checks the jobs against Git and independently scores those arrays. No script here appends to the canonical lab log.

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
