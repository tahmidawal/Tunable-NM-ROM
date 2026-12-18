# Periodic Navier–Stokes convergence study

The current [harder-flow report](REPORT.md) and [coordinating entry](LAB-LOG-ENTRY.md) use the [v3 protocol](DESIGN-v3.md). See [v3 reproduction](v3/README.md).

## Archived smooth-family study

The paper-scale study is in [v2](v2/README.md). See the [follow-up brief](BRIEF-v2.md), [v2 design](DESIGN-v2.md), [v2 report](REPORT-v2.md) and [v2 log entry](LAB-LOG-ENTRY-v2.md). To verify the archived v2 report and entry run `cd v3 && bash local.sh check_prior.py`.

## Archived pilot

The [brief](BRIEF.md) specifies the lane. [DESIGN.md](DESIGN.md) registers the six questions and dates the amendments. Read the generated [pilot report](REPORT-v1.md) for the results. [LAB-LOG-ENTRY-v1.md](LAB-LOG-ENTRY-v1.md) is the coordinating session's insert.

### Pilot reproduction

Run the following inside `experiments/conv-ns2d` in the original worktree. The local wrapper applies the GB10 cgroup and precision settings. None of these commands submits a job.

```bash
bash local.sh make_report.py --check
bash local.sh test_fits.py
bash local.sh test_panels.py
bash finalize.sh
```

The first command regenerates both Markdown files and the figure in memory from the committed `checks/fits.json` and compares bytes. It uses the project environment, including Matplotlib. The last command verifies the large archives, rechecks source and result manifests against the original branch history, refits from accepted data and regenerates both documents and the figure. The original local worktree holds the two large Fourier files listed in `LARGE_FILES.sha256`. The code-only mirror carries their digests, the fitted JSON, per-case distances, errors, timings, coefficient histories and the learned bank. The mirror alone cannot replay the large-field audit. The original commit IDs in the provenance manifests refer to the experimental branch.

## Computation

* `flow.py` and `fd.py` implement the spectral and Newton–Krylov paths. The latter is the September lane's solver, copied without edits.
* `bank.py`, `reduced.py` and `lm.py` implement the ordered learned bank, quadrature tensor and moving-frame midpoint solves. The LM kernel comes from the unified NS lane. `smoke.py`, `smoke_io.py` and `check_rule.py` are independent small local checks. The recorded I/O smoke inventory predates A1.
* `plan.py` expands `study.json` to the expected records. The A1 order is explicit in `QUAD`. `run.py` dispatches one job per panel, including seeded regeneration, scoring, saved coefficients and interleaved timing. `audit.py` reopens the archives in a separate process on the compute node and uses NumPy to check the network and all frame scores.
* `cluster/submit.sh` combines the Burgers staging and locked submission steps. It stages committed source directly to the lane, checks the queue, reserves the full wall limit and refuses existing paths. `cluster/collect.sh` pulls terminal jobs, compares checksums and removes successful directories after local verification. For a rejected attempt it keeps the remote directory for review before verified cleanup. The accounting table in each local attempt records actual consumption. A new attempt needs a new suffix and a separate acceptance decision. The report builder deliberately admits only the designated attempts.
* `accept.py` verifies job identity, manifests, provenance, control failures, step validity metadata and exact case coverage. `selfconv.py` compares shifted coefficient trajectories using Parseval's identity. `fits.py` calculates case summaries and resamples. `test_fits.py` compares vectorized requalification to an independent scalar loop including draws with too few pairs. `make_report.py` and `plots.py` render the outputs.
