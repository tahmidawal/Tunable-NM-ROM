# Joint refinement at fixed output resolution

Read the [report](REPORT.md) for the results, [registration and dated amendments](DESIGN.md) for the protocol and [plan](plan.json) for the exact seeds, widths, rules, reference pairs and full-solver menus. [LAB-LOG-ENTRY.md](LAB-LOG-ENTRY.md) is the coordinator handoff. The [brief](BRIEF.md) includes the corrected local launch procedure. [QUESTION.md](QUESTION.md) records the resolved admission issue.

## Reproduce the published analysis

Run from this lane in the original worktree with the local research environment and full git history.

```bash
bash check.sh
```

The check makes no submissions. Every local invocation uses [local.sh](local.sh), the coordinator's slot script and an exclusive lane lock. [test_fits.py](test_fits.py) checks synthetic fits, ties, support, paired resampling and failed configurations. [process.py](process.py) verifies the archived attempts, recomputes the paired bootstrap and byte-compares [checks/fits.json](checks/fits.json). [shear_context.py](shear_context.py) checks the [separate shear study extract](checks/ns2d-width.json) against its committed JSON and report at `f8cccd3db6`. [make_report.py](make_report.py) byte-compares the report, handoff and every SVG generated from those two JSON files. To regenerate the files use

```bash
bash local.sh process.py
bash local.sh shear_context.py
bash local.sh make_report.py
bash check.sh
```

[crosscheck.py](crosscheck.py) also rebuilds the width and time fits from the invocation arrays using separate sorting, median, least-squares and percentile code. It checks the point estimates, time-front membership, interval endpoints and missing draws. For the shared targets, it verifies both prices and the ratio intervals by looking up costs over the entire valid menu.

The [coordinator's verification script](coordination/verify/recompute.py) is archived unchanged and uses the original absolute worktree path. To inspect its front and price calculations there, run

```bash
bash local.sh coordination/verify/recompute.py b2_1 b3_1 n2_1 n3_2 sh_1 vl_1 vt_1
```

The code-only mirror is enough for the last rendering step with the same plotting environment. Source verification requires each job's original git objects, including the larger upstream training assets. Hard NS loads the original frozen bank and head files read-only on Tufts and checks them against the merged lane's `MODELS.sha256`. The local audit verifies the recorded hashes against the same manifest.

## Trace a number to its measurements

* The family key in `plan.json` selects a panel in `checks/fits.json`. Each group contains all configurations under `rows` and the selected identifiers under the respective cost front's `keys`. The iteration and step fronts can differ from the time front.
* Under `runs/<attempt>/`, `COMMIT`, `MANIFEST.sha256`, `run.sbatch`, queue snapshots, accounting and removal receipts identify the exact launch. The `archive/` subdirectory contains logs and transferred outputs. The failed launch remains in the accounting and has no finished output manifest.
* In `archive/output/result.json`, `decision` and `dev` duplicate the separate development decision file frozen before test generation. `menu` describes each configuration. `held[i].rows[key]` has the timing repetitions in seconds, nonlinear update counts, solver flags, frame scores and independent checks in invocation order. `witnesses` points to compressed coefficient files and their SHA256 values. Unscored finite divergences retain separate diagnostics under `rejected`.
* In the additional Burgers 3D job, each held-out row has a `corrected` record from the same measured fields, using the Richardson reference of amendment A5. The separate summaries are under `dual` in the fitted JSON. No primary estimate uses the repeat.
* [study.py](study.py) runs both methods on the same GPU in each panel. The adapters in [burgers.py](burgers.py), [ns2.py](ns2.py), [ns3.py](ns3.py) and [kinetic.py](kinetic.py) independently reconstruct each saved model trajectory in the job. A separate reduction checks the actual scored fields. [accept.py](accept.py) rechecks evidence, identities, counts, provenance and corruption controls locally. The local analysis never reruns the production PDEs.
* [fits.py](fits.py) implements the registered fits and separate sensitivities. [figures.py](figures.py) uses the same medians and front membership as the tables. All timing comparisons stay within job.

## Execution

The original registration was committed at `0371d38f8d`. [cluster/snapshot.sh](cluster/snapshot.sh) stages committed dependencies into lane-local storage. It lists each source, bank and rule copied from the merged worktree. The adapters reuse the Burgers common solver files from the convergence study, the vortex and shear solvers from NS 2D, the hard-family package from NS 3D and the neural and spectral solvers from Vlasov. No fresh data directory or trained model was produced.

Local fixtures use `bash smoke.sh <key>` and the checks under [checks/smoke](checks/smoke/) document their reduced menus. The hard NS smoke uses a synthetic bank. Smoke cases labeled held in the driver use a separate fixture seed. Their timing and accuracy do not enter the study.

[cluster/submit.sh](cluster/submit.sh) reserves the requested limit against elapsed allocations and live reservations and refuses a reused attempt. [cluster/job.sh](cluster/job.sh) sets precision, checks GPU availability, runs the panel and seals output hashes. [cluster/collect.sh](cluster/collect.sh) compares hashes after transfer, checks the scheduler state and removes only that job's isolated directory. No launch is needed to verify the archived study.
