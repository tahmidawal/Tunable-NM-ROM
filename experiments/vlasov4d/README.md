# Vlasov–Poisson study

Start with [the results](REPORT.md), [the setup note for Hari](SETUP-FOR-HARI.md) or [the registration and amendment](DESIGN.md). The [lab entry](LAB-LOG-ENTRY.md) is for the coordinating session. The source worktree is `exp/2026-12-17-vlasov4d` and the GitHub backup uses `codeonly/exp/2026-12-17-vlasov4d`.

## Reproduce from the archive

From this directory run `bash finalize.sh --check`. It checks committed sources against each job's recorded revision, verifies input, output and log hashes, reruns each independent check, refits, and checks the generated Markdown and SVG files byte for byte. Omit `--check` to regenerate those files. The archive checks need the source Git history of the original experiment branch. In a code-only mirror use the renderer below with the retained `checks/fits.json`.

```bash
source /etc/profile.d/jax-mem.sh
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python make_report.py --check
```

For tiny local GPU smoke tests substitute `vp.py`, `bank.py` or `study.py` for `make_report.py --check`, one at a time. Production simulations belong on Tufts.

## Trace a result

- `vp.py` implements the two transport discretisations, the Poisson field and validation diagnostics. `driver.py` contains the validation fit and records the runtime environment.
- `bank.py` trains and orders the coordinate network, assembles the weak operators, and advances a prefix of the bank. `study.py` builds the solver, model, timing and whole-grid panels.
- Each `runs/<attempt>/` contains the exact source and batch script, logs, scheduler accounting and manifests. The attempted configurations and per-case scores are in `output/result.json`. Panel archives `case*.npz` contain case parameters, reference samples and fields or coefficients. In the model panel the keys encode width, velocity order, step count and tolerance index in that order. Timing labels encode method, mesh side and step count. Native-grid checks use sufficient statistics for the field norm.
- `accept.py` and `score.py` reconstruct scores without the JAX driver. `selfconv.py` recomputes the per-case distances. `fits.py` writes the data used by `make_report.py` and `plot.py`. `make_setup.py` uses the validation JSON and `setup.json`.
- `cluster/stage.py` accepts a fresh attempt name, panel, GPU type and hour limit. It stages committed blobs. `cluster/submit.sh` checks the lane cap, queues and remote directory. `cluster/collect.sh` takes an attempt name and numeric job ID. The analysis inventory is deliberately restricted to the completed attempts in this study.

The staging, collection, processing and fit conventions and formatting helpers were adapted from `experiments/conv-complexity/`. The model follows the Galerkin thin-QR and prefix test-count conventions of `experiments/jcp-combined/`. The new problem uses fixed coordinate features and a fitted linear output layer, with Poisson coupling specific to the electron equation.
