# Maximum resolution study

Start with [the sealed comparison](REPORT.md), [the design](DESIGN.md), [the timed settings](points.csv) and [the paired comparisons](comparisons.csv). The [historical supplement](DELIVERY.md) keeps older size ladders separate. A10 measures one requested size per family. Attaching an earlier output time to a new setting would mix allocations.

## Reading the results

The [A12 boundary checks](edge12.json) are separate. Their tables are [boundary-points.csv](boundary-points.csv) and [boundary-comparisons.csv](boundary-comparisons.csv). These jobs use the same difficult development cases with new evaluation cohorts. They retest the development passes and extend the grid and width ranges. They use larger intermediate grids. Do not pool them with A10 or use them to fill primary misses.

Use `selection=blind` and `rule=strict` in `comparisons.csv`. Each batch size then has one row per comparison. The two three-dimensional flow models use the same cases and standard solver. Every ratio uses times from one job on one H200. A missing ratio means the pair lacks a qualifying measurement. The two gate columns explain why.

The [exact menus](selection10.json) and [expansion](menu10.py) define A10. Within each family, both sides use the same fresh development cohort and the same separate evaluation cohort. After the guarded screen, the runner writes `frozen.json` before drawing the evaluation cases. It evaluates each development pass once in order, retaining all misses. The blind setting stays fixed. The optimistic oracle takes the fastest measured evaluation pass from that complete list. The secondary median-only test uses the same development pool. The choices stay fixed at every batch size.

Join each side’s cell to `points.csv` by job and cell. The `choice` field identifies its development cell. In development rows this is the cell itself and the field is empty. The `evidence` path locates all repetition arrays. In each JSON record `runs[].lattices` stores errors on aligned and displaced nodes. Each case contributes its maximum over positive times, repetitions and lattices. CSV errors, spreads, bands, shares and margins are fractions. Ratio divides standard time by model time. Margin is the fraction of standard time saved by the model. `accepted` records numerical admission. `gate` in the points file describes numerical status and the median target. Use `dev_pass` for the guarded screen and `strict` for the combined median and worst evaluation gate.

Each clock is milliseconds per request. In `points.csv`, `native_ms` covers computation on side `mesh`, including bank evaluation where applicable. `convert_ms` charges each side to reach the agreed side `K`. Together these constitute `core_ms`. The fixed operator from `K` to `n` costs `output_ms` and is timed separately on each single request. Component medians need not sum to `total_ms`. The batch clock ends on the common grid. Each member is then delivered and scored separately. Each batch row in the paired CSV also links the corresponding single-query output and total. The largest batch repeats the same paired inputs, adding no independent cases.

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

## Workflow and history

`local.sh` runs each tiny smoke under the shared slot guard. Production uses `cluster/stage.sh`, `cluster/submit.sh` and `cluster/collect.sh` with a unique attempt name. A10 jobs end in `p_1`. Amendment A11 repeats Landau with fresh seeds in `landaup_2` after the original memory failure. Collection requires terminal accounting, hashes each streamed array, verifies logs and removes only the matching remote directory. `archive.sh` records the pack hash. Then `verify.py` checks the staged sources against Git, the timing order against the frozen record, and numerical evidence against the original samples. In A10 the saved byte planes encode the bitwise difference between each sample and its reference. Reversing the same exclusive-or restores the exact sample bits. The coordinator uses `LAB-LOG-ENTRY.md` to update the canonical lab log.

A7 jobs end in `q_1`. A8 and A9 were checks on the earlier cases. The previous report and historical CSVs are at Git revision `ab6a204b75`. The earlier versions are at `155c7072eb` and `09381df4f3`. Their headline verdicts are superseded. The first study's coarse Vlasov scores omitted interpolation error. A7 replacements could skip faster passing settings. The report recomputes the fastest observed A7 passes from those raw records.
