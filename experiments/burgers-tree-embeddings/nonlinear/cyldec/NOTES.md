# Cylinder decoder experiment log

## Current continuation state

The goal is active and far from complete. No real decoder training or developed-force qualification has occurred. Continue autonomously; do not mark the goal achieved from startup pilots.

- Running: `cypoly02` (7972431, p3/L4/end8) and `cypoly03` (7972812, p2/L5/end8), both implicit polynomial verification on A100. Last observed physical times were approximately two and one-and-a-half. Read their logs for current progress and eventual force statistics.
- Queued: `cysteps04` (7973632), same-allocation implicit step factors .4/.8/1.6/3.2, p3/L4/end.3. This should identify a larger usable step before expensive training and final sweeps; it does not replace developed half-step checks.
- Completed and retained/deleted remotely: `cypilot01` (7971999) and `cyscheme02` (7972451). The latter's same-A100 startup warm implicit/explicit comparison and final field gap are in `evidence/cyscheme02.json`.
- Mixed code now exists in `mixed.py`, `adapt.py`, `space.py`, `hp_flux.py`, `mixed_viscous.py`, with `job_mixed.py` for full sweeps. Polynomial and synthetic algebra checks pass, including an adaptive short cylinder smoke. Gather-only-reduced evaluation is implemented and equals full padded evaluation in `evidence/sparse.json`. A trained/POD time-step fixture with one nonzero reduced leaf also passes; synthetic weights only (`evidence/reduced_step.json`).
- Important scheme: low polynomial coordinates use implicit LDG/body damping and BDF2; high trained/POD solenoidal coordinates use AB2 with an explicit high-order diffusion limit. Pressure acts only on the low space. Full higher-order weak quadrature costs are included. Test reduced maximum levels because high leaves may otherwise limit the step. No learned win is known.
- `job_data.py` gates data generation on polynomial Re100 force admission and matching physics hashes, rejects Re95/Re100, and now retains full parent moments so both base orders can be trained without regenerating trajectories. `job_train.py --base 3` or `--base 4` fits a shared homogeneous decoder and equal-size per-level POD. Re80 is validation; other planned donor Reynolds numbers exclude both scored flows. None has run.
- Remaining high-priority work: inspect developed forces; establish time/space/Poisson/mask reliability; generate admitted donor trajectories; train/freeze models; run every trained/POD/polynomial threshold and final repetitions in the same allocation; score frozen Re95 against a converged Re95 reference; finish generated reports and final verdict. Add cycle amplitude drift and proper developed-window timings with host/regrid cost, numerical sensitivity gates, outlier counts and mean pressure storage to the final driver/report. Existing generated reports explicitly say provisional.
- Budget and ownership are in `evidence/accounting.json` and the submit wrapper. At most three owned jobs; 50 GPU-hours. All local GPU fixtures use one `jaxrun`; sixteen invocations conservatively charged one minute each. Current code must be committed and mirrored before any new submission; immediate commit of each new sbatch/ledger remains mandatory.


## 2026-12-07 — start

Working alone in the existing authorized worktree, writing only this folder and owned `cy*` cluster bookkeeping. The task-specific write restriction supersedes the general canonical lab-log append rule. No new branch, worktree, or merge is requested. Training excludes Reynolds 100 and 95; the sealed cohort remains unopened.

Read the canonical lab-log current state and relevant learned-tree review entries, paper rules, periodic incompressible and acoustic-failure reports, released cylinder implementation and result tables, earlier cylinder ROM report, and Burgers learned/POD patterns. Prior incompressible learned leaves save coordinates in some regimes but do not beat polynomial runtime; the periodic tree Poisson is costly. Cylinder forces depend on mask placement, so agreement at one mask is insufficient verification.

Implementation starts with a mixed-degree velocity–pressure projection on the nonperiodic tree. Pressure uses the actual discrete divergence and its mass-adjoint gradient; this makes the projection residual measurable rather than assuming a separate Laplacian is compatible. Geometric multilevel preconditioning, warm starts, weak DG transport/diffusion, and implicit local Brinkman damping are planned. Polynomial force verification precedes training.

No results or performance claims yet. Local GPU work is restricted to short fixtures under one `jaxrun`; allocation limit is 50 GPU-hours, at most three owned A100 jobs. Cluster queue initially empty; paralab disk has room.

### Compatible projection fixtures

Uniform and mixed-level tests pass; numerical evidence is in `evidence/check_projection.json`. The no-cylinder Poiseuille run is retained in `evidence/poiseuille.json`. These are local correctness fixtures, not comparative timings. Local accounting conservatively charges one minute per fixture, including initialization. The first cylinder pilot will measure levels 2 and 3 with polynomial degree 3 and unchanged released mask parameters. Full developed statistics are not yet available.

### First cluster pilot and next cost lever

`cypilot01`, job 7971999, source `708098737`, A100, submitted through the owned wrapper and immediately recorded in `2069beec9`. The degree-three level-two startup pilot reaches time 0.2, with mean CG iterations near six per pressure solve. This is not developed flow and supports no force claim. The explicit penalty limits steps even on coarse meshes; the retained pilot will remain a control while an implicit-viscosity/penalty projection is implemented and checked against the identical weak spatial operator. No timing comparison across jobs will be made.

A divergence-free polynomial complement for the prospective learned leaves passes volume divergence, zero-normal-trace and mixed-face weak-divergence checks (`evidence/complement.json`). It is an architectural constraint only. There is no trained model yet. A syntax typo in the fixture was fixed before it ran; no numerical result was discarded.

### Waiting for developed-flow verification

The implicit polynomial run `cypoly02` (7972431, source `1edd0baa7`) and same-allocation scheme check `cyscheme02` (7972451, source `98f9bdbba`; identical solver code) are queued. Scheduler estimates at the last check are around 20:37 and 21:02 UTC; estimates can move. The owned pending-job limits and conservative GPU accounting remain enforced. The explicit startup pilot was checksum-collected into this folder and its remote job directory deleted; retained JSON and manifest are committed.

Added prospective extraction and training code, but have not generated training data or trained a flow model. Exact parent moments pass a cubic transfer fixture; extraction rejects both scored Reynolds numbers. The shared homogeneous decoder and fused tangent pass arithmetic/gradient checks on synthetic inputs, explicitly not a learned-flow result. Training requires a polynomial Re100 result with all four force targets met; Re80 is reserved for training-validation selection. Final force and step/Poisson admission remains stricter.

`REPORT.md` and `SUMMARY.md` are generated provisional status documents; every absent result is marked pending. They must be regenerated and rewritten around the completed experiment before closeout.

### Implementation continuation checklist

All authoritative narrative and results are in NOTES.md and generated REPORT.md/SUMMARY.md. This file is an implementation checklist for resuming this long experiment.

- Current branch/worktree is authorized; write only `nonlinear/cyldec` and own `cluster/cy*.sbatch`, ledger, retention-cy manifests. No subagents, no new branches, no canonical lab-log edits under the task-specific boundary.
- Read NOTES.md and `evidence/accounting.json`, then inspect owned scheduler jobs. At most three owned jobs, 50 GPU-hours, A100 only. Local runs only one short `jaxrun` at a time. The local usage file conservatively charges one minute per successful fixture; keep it current.
- Use `submit.py`, copied from the prior approved lane wrapper, after source commit and WORKTREE ROOT `bash experiments/burgers-tree-embeddings/sync_github.sh`. It invokes the lane tool, same lock/ledger, additionally enforces `cy` ownership and budget. Immediately commit the new sbatch and ledger with explicit pathspecs and Codex trailer.
- `collect.py` executes the original lane collector with ONLY its local results destination redirected to `nonlinear/cyldec/out/cluster`, honoring the task write boundary. It retains original checksum and terminal-state checks. `cleanup.py NAME` verifies retention again and deletes exactly that owned terminal remote directory, then marks the manifest.
- `cypilot01` is terminal, retained and removed remotely. Explicit startup only. `cypoly02` is the first implicit developed-flow attempt (p3, tol .01, level4, end8); `cyscheme02` repeats explicit/implicit p3 level3 startup on one allocation. These are pending as of the last note. Their final metrics must be inspected, not assumed.
- Solver pressure uses compatible weak divergence and adjoint. Local algebra and Poiseuille tests pass. Implicit viscosity/penalty matches the explicit spatial action to roundoff. BDF2 incremental pressure projection is preliminary; check final/tentative force differences, divergence, complete cycles, half steps, tighter Poisson and spatial/mask convergence before admitting a result.
- `job_poly.py` writes progress checkpoints and complete raw histories/states. Each repeated solve begins anew. Full-run force statistics use the released cycle estimator. Non-Re100 rows intentionally do not compare to Re100 reference values. Current driver timing includes initialization/regridding; final reports still need separate developed-window cost with regridding included, amplitude drift, outlier counts and at least three warm repeats.
- New `job_data.py` rejects Re95/Re100 and refuses to generate data until a developed Re100 polynomial row meets every 2% force target and period spread, with matching physics source hashes. Training-data generation must wait for that admission; final force qualification also needs numerical sensitivity checks. Default planned train flows: 60,90,110,120,150; Re80 for model validation.
- `data.py` extracts exact parent moments without a uniform grid, stores a seeded per-level sample reservoir, and tests exclusion of scored Reynolds numbers. `model.py` provides the trainable homogeneous encoder/decoder with correct fused tangent; `job_train.py` trains it and matched per-level POD controls on the same data. No real training run has occurred yet.
- `solenoidal.py` constructs the shared polynomial constraint space: divergence-free, zero normal trace, orthogonal to low velocity modes. This is architecture only, not learned shapes. The trained nonlinear map into its coordinates remains to be fitted and integrated. Its mixed-tree constraint fixture passes.
- Mixed learned/POD time integration and adaptive switching are NOT implemented yet. Plan: independent low polynomial velocity plus trained solenoidal complement, preserving the pressure constraint; same-size POD; batched encoder and tangent; hysteresis and economical enrichment; matched degree-aware weak diffusion. Do not describe the prototype as completed trained leaves.
- Final task still requires the full threshold ladders, independent half-step and tight-Poisson checks, held-out Re95 against a separately converged Re95 polynomial reference, same-A100 repeated timing panels, retained/cited released/Basilisk/FE/global-ROM context, generated final reports and clear verdict. No learned win can be claimed without beating both qualified controls in count and time.

### Mixed implicit prototype and same-allocation startup comparison

The two developed polynomial jobs started earlier than the scheduler forecast and are advancing. `cypoly03` is job 7972812, source `02b187fac`, quadratic velocity with maximum level five. `cyscheme02` completed, was checksum-collected and its owned remote directory removed. Its generated comparison evidence is `evidence/cyscheme02.json`; startup-only, not developed force accuracy.

Added a mixed prototype: independent low polynomial velocity with implicit LDG viscosity/body damping, a trained/POD divergence-free complement advanced explicitly, and pressure projection on the low coordinates. The explicit complement has its own degree/width-dependent step limit. This avoids making body damping explicit on the learned path. The richer-gradient low implicit block matches the full weak action in pure polynomial, mixed and rich fixtures (`evidence/mixed_viscous.json`). The low all-polynomial action and pressure compatibility fixtures also pass (`evidence/space.json`). The topology selector uses only current moments and a weak-rate predictor, exact ancestor transfers, balanced top-down selection and hysteresis. Real trained evolution, its convergence and its benefit remain unmeasured.

A new mixed Poiseuille fixture initially failed its roundoff gate: starting incremental projection at zero pressure creates a small startup layer even for a steady channel. The failed numeric attempt is retained in `evidence/mixed_smoke_attempt.json`. Initial pressure in the mixed prototype is now computed from the instantaneous weak momentum rate; the channel is preserved to roundoff (`evidence/mixed_smoke.json`). The existing polynomial cluster jobs retain their original startup treatment; no retained run was silently rewritten.

Next: run the committed short step ladder in one allocation, collect the full developed polynomial histories, qualify forces, then generate independent training flows. The mixed implementation currently evaluates the decoder on padded leaf batches including polynomial leaves; gather-only-reduced batching is still a cost improvement to implement before final timing. Model/coordinate checkpoints and every full threshold setting are supported by `job_mixed.py`; this driver must not run trained/POD rows without a real independent artifact.

### Reduced batching and adaptive smoke

Gathered neural/POD value and tangent work now excludes polynomial leaves; the sparse/full fixture is exact for empty and nonempty reduced batches. The all-polynomial mixed path also completes a short adaptive cylinder smoke (`evidence/mixed_cylinder_smoke.json`). These remain correctness checks, not accuracy or performance claims. Donor datasets now retain full coefficient moments, permitting alternate low orders to be fitted from the same independently generated data.

### Active reduced-step and measurement checks

Nonzero reduced coordinates evolve through the mixed integrator in both synthetic nonlinear and POD fixtures, retaining the pressure constraint (`evidence/reduced_step.json`). This is not training or a force test. Source `0b7e081d5` was mirrored as `5a313fafe`. Developed polynomial jobs continue; the step ladder is still queued.

Future drivers now retain complete sample wall-clock traces, including host diagnostics/adaptation and final state retention, developed-window cost, per-cycle amplitudes and explicit force-admission reasons. Earlier rows retain their original timing definition and are not silently upgraded. Polynomial physics files are unchanged. Admission still requires independent numerical sensitivity checks even when the four force errors pass.

The pending owned step ladder `cysteps04` time limit was reduced from 35 to 15 minutes using its verified numeric job ID, to improve backfill eligibility. The original submitted script remains retained; the explicit allocation amendment is in its ledger row. The same-setting startup pilot took approximately two minutes; the four-factor panel should fit, with all partial outputs retained if it does not. No other job was changed.

### Prospective donor allocation and diagnostic snapshots

To keep the complete threshold and sensitivity comparisons inside the compute ceiling, begin with Re90 and Re110 training donors and Re80 validation. Re60, Re120 and Re150 remain optional augmentation, decided from donor-validation reconstruction and tangent behavior before scored reduced runs. Both scored Reynolds numbers remain excluded. This replaces the earlier implicit assumption that every listed donor must be generated immediately; it does not remove any scored threshold.

Checksum-verified live polynomial snapshots were rendered and checked with pure NumPy. The wake has alternating shed vortices and finite pressure/velocity. Snapshot diagnostics are retained under `out/live/cypoly02/t3.5` and `out/live/cypoly03/t2.5`; these isolated forces are not cycle maxima or admitted results. The coarser cubic snapshot already has lift above the benchmark maximum, so spatial refinement may be necessary even if drag looks close. Wait for full histories before deciding.

`analyze_run.py` derives force and cycle qualification from named retained raw histories, preserving their hashes and original result provenance. Donor admission now also requires the explicit cycle-amplitude check; it cannot consume an unassessed startup or incomplete history.

### Local developed-state step stress

A short restart from the owned cubic checkpoint tests step factors through 6.4. All five settings remain finite and retain weak incompressibility; exact step/force differences and checkpoint hash are in `evidence/steps_restart.json`. This uses only a short local horizon, so it supports trying larger steps on the cluster but admits no full-trajectory accuracy or timing claim. The queued complete startup step ladder and later developed half-step checks remain required. The helper intentionally reports an unweighted coefficient gap, not a spatial $L^2$ error.

`job_panel.py` can run natural polynomial and mixed polynomial/trained/POD drivers in one allocation from a committed list of explicit argument arrays. It indexes each original invocation, its configuration and result hash without pairing timings and force values from different runs.

### Cited FE timing correction

The released table's FE time per unit is not supported by the original timing workload. `baseline_audit.py` reads the exact archived `R5-TIMING.json` from the earlier ROM branch and generates `evidence/baseline-audit.json`; the raw JSON is retained here too. The original workload is 0.1 simulated units at Re105 on 16 CPU threads, while the release divides its roughly 647-second time by the separate 1.7-unit accuracy window and pairs it with Re100 benchmark errors. The derived warm time is therefore about 6472 seconds per unit, not 381. No equal-accuracy or same-invocation speedup can be inferred from this mixed-protocol row. Earlier generated reports copied the release table; that unqualified copying is now corrected inline, while the source row remains visible for audit. No source outside the assigned folder was modified.

### Force estimator correction before the first developed result

An analytic fixture demonstrated artificial period spread near 0.45% from the released estimator's piecewise-linear resampling of the native 0.002 output cadence. That is close to the 0.5% stationarity threshold even for an exactly periodic signal. The retained initial fixture is `evidence/cycle-sampling.json`. Before either full polynomial history completed, `measure.assess` was changed to quadratic extrema of the native samples; the same analytic cases then have period spread below 1e-6, and a drifting signal still fails. Both estimators are retained for every assessed run (`legacy_statistics` and `statistics`); the numeric acceptance threshold is unchanged. This is an estimator correction established on analytic data, not a relaxed gate after a flow failed.

The donor training driver also supports smaller output orders projected from retained full moments and reports full-field reconstruction floors/errors, in addition to normalized complement errors. Architecture choices remain prospective and must be selected using donor validation before scored reduced runs.

### Step-sweep failure and qualification-panel amendment

`cysteps04` completed all four attempts: factors through 1.6 completed; factor 3.2 failed at time 0.006. It was checksum-collected and remotely deleted. Full retained rows and source/log audit are in `evidence/cysteps04-forces.json`. The short local developed-state restart had missed this startup failure; it is not evidence that large complete-run steps are admissible.

A local initial-pressure probe also failed at factor 6.4, while consistent pressure at factor 3.2 reached the endpoint with an anomalously large step count. Its strict JSON write failed on the failed solve's NaN residual. Exact printed rows were recovered from the tool transcript, explicitly marked in `evidence/startup-step-recovered.json` and `evidence/startup-step-stdout.txt`; no timing or full metadata claim is made for that probe. It does not justify changing the production pressure initialization.

Before submitting the finer panel, amend `plans/qual05.json` from factors 6.4/3.2/6.4 to 1.6/0.8/1.6, keeping the pressure-tolerance change and complete trajectories. The former plan is retained in git. A fine primary run may be submitted separately so independent donors need not wait for the entire sensitivity panel. No solver physics file changed.

### Fine primary submission and prospective startup schedule

`cyfine05` (7974423) is queued from source `ac27289e6`, mirrored as `b221fd844`: cubic velocity, level five, threshold 0.01, constant step factor 1.6, full time eight. Its sbatch and ledger were immediately committed in `1e3c6eedb`. The two original complete polynomial runs are nearing completion.

A separate prospective step schedule is implemented only in the drivers: keep a smaller declared factor through startup, then increase it gradually, with each change recorded. This uses elapsed simulation time only. The existing solver physics and queued runs are unchanged. `plans/fast06.json` proposes a full ramped solve, its half-step counterpart (including startup) and its tighter-pressure counterpart. None has run. The initial cap addresses the observed impulsive-start failure; it does not establish that larger steps are stable later. Full trajectories and sensitivity gates will decide that.

Derived force JSONs may omit large within-run arrays, explicitly naming them and linking their original result hash; all raw interval clocks, changes, force gaps and samples remain in checksum-retained output. Every whole-run timing repetition remains in the derived evidence.
