# Vlasov–Poisson study

Start with [the long-horizon results](REPORT.md), [the setup note for Hari](SETUP-FOR-HARI.md), [the v2 registration and amendments](DESIGN-v2.md) or [the pilot](pilot/REPORT.md). The [lab entry](LAB-LOG-ENTRY.md) is for the coordinating session. The source branch is `exp/2026-12-17-vlasov4d` and the backup uses `codeonly/exp/2026-12-17-vlasov4d`.

## Reproduce from the archive

From this directory run `bash finalize.sh --check`. It checks committed sources against each job's recorded revision, verifies input, output and log hashes, reruns each independent check, refits, and checks the generated Markdown and SVG files byte for byte. Omit `--check` to regenerate those files. The archive checks need the source Git history of the original experiment branch. In a code-only mirror use the renderer below with the retained `checks/fits.json` and `checks/fits-v2.json`.

```bash
source /etc/profile.d/jax-mem.sh
JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python make_report.py --check
```

For tiny local GPU smoke tests substitute `physics.py`, `neural.py`, `measure.py` or their pilot equivalents for `make_report.py --check`, one at a time. Production simulations belong on Tufts.

## Trace a pilot result

- `vp.py` implements the two transport discretisations, the Poisson field and validation diagnostics. `driver.py` contains the validation fit and records the runtime environment.
- `bank.py` trains and orders the coordinate network, assembles the weak operators, and advances a prefix of the bank. `study.py` builds the solver, model, timing and whole-grid panels.
- Each `runs/<attempt>/` contains the exact source and batch script, logs, scheduler accounting and manifests. The attempted configurations and per-case scores are in `output/result.json`. Panel archives `case*.npz` contain case parameters, reference samples and fields or coefficients. In the model panel the keys encode width, velocity order, step count and tolerance index in that order. Timing labels encode method, mesh side and step count. Native-grid checks use sufficient statistics for the field norm.
- `accept.py` and `score.py` reconstruct scores without the JAX driver. `selfconv.py` recomputes the per-case distances. `fits.py` writes the data used by `make_report.py` and `plot.py`. `make_setup.py` uses the validation JSON and `setup.json`.
- `cluster/stage.py` accepts a fresh attempt name, panel, GPU type and hour limit. It stages committed blobs. `cluster/submit.sh` checks the lane cap, queues and remote directory. `cluster/collect.sh` takes an attempt name and numeric job ID. The analysis inventory is deliberately restricted to the completed attempts in this study.

The staging, collection, processing and fit conventions and formatting helpers were adapted from `experiments/conv-complexity/`. The model follows the Galerkin thin-QR and prefix test-count conventions of `experiments/jcp-combined/`. The pilot uses fixed coordinate features and a fitted linear output layer, with Poisson coupling specific to the electron equation.

## Trace a v2 result

- [DESIGN-v2.md](DESIGN-v2.md) sets the cases, fitter, rules and budget. It includes dated amendments for the failed attempt, fine-step and quadrature sensitivities, and the challenge to the classical solver menu.
- `physics.py` supplies rectangular Strang flows, statistics and reference panels. `neural.py` trains both hidden layers and the joint coordinate map, orders the span, selects tests and assembles weak operators. `measure.py` runs all accuracy and timing panels. Training checkpoints and selected tests are in the learning archives. Timing and sensitivity panels include their frozen checkpoint and its hash.
- `cluster/stage2.py` takes a fresh alphanumeric name, a panel such as `refL`, `learnT`, `matchL`, `scaleL`, `extraT` or `challengeT`, a device type and a time limit in hours. The shared submit and collection scripts use isolated paths. The original job inputs, including the exact version of the design available on submission, are under `runs/`. See the report's job inventory for all IDs. The failed `n2l` attempt has no valid result JSON. Its partial outputs have their own SHA256 manifest.
- In the JSON each accuracy key encodes width, velocity rule order, steps and tolerance index (main then tight). Width zero designates the refitted pilot baseline. Timing keys give method, position side, velocity side and steps. Model timing arrays retain total, evolution and decode in seconds for each synchronized repetition. Classical arrays contain total seconds. Score columns are relative to perturbation and distribution, respectively.
- `audit2.py` checks archive hashes, job identity, exact menus, solver convergence and score reproduction. `cross2.py` checks the failure record and shared reference and weight data. `fits2.py` writes [checks/fits-v2.json](checks/fits-v2.json). `test_stats.py` exercises bootstrap requalification. `test_matching.py` checks tie-breaking, missing matches and saturation. `reselect.py` independently sorts the classical panel on each paired draw.
- `publish2.py --check` checks the report, setup note, lab entry and v2 figures from the fitted JSON. `make_report.py --check` includes those checks and the archived pilot report, entry and plot. The pilot setup and damping trace are checked with `make_setup.py --check`. The pilot tables and figures are retained under `pilot/` with links adjusted for the subdirectory. The original root-level SVGs remain available.
