# DHEAD: a head trained on the 21-frame harder-family bank

Registered before non-smoke work on 2026-12-06. This is Task E2, in
`exp/2026-12-06-hard-dense-head`, namespace `hard-dhead-20261206`. Budget:
144000 allocated GPU-seconds, including smoke and failed jobs. No sealed
reference data are read. All results remain in this experiment lane.

## Question and models

Does a head trained on the dense bank beat the paper's frozen head and the
dense-bank span, separately at output times and at every sampled time?
Use the saved 21-frame, rank-128, centred POD bank, mesh $64^3$, with prefixes
$R=96,128$. Verify the SHA256 recorded in `BANK-MANIFEST.json` in every job
using it. No bank refitting. The original head code and rank training routine
are byte-identical to branch `exp/2026-11-11-ns3d-hard-rank`.

The new heads have $k=8$, two width-256 SiLU layers and a linear skip. Use
`pipeline.HEAD` and `rank.cmd_rdev`'s recipe: weighted PCA initialisation,
seed 20260931, full-batch Adam with clipping, 100000 steps, warm-up and cosine
learning rate from 0.001 to 0.00001, code penalty 0.000001. Retain the final
iterate and refit stored training codes as the original routine does. No
training-seed search or head architecture selection.

## Cohorts and controls

Training: family B, first 512 trajectories of seed 2026111111, regenerated at
$192^3$, $\Delta t=0.00025$, horizon 0.2, every 0.01. Fourier truncate to
$64^3$, centre and project exactly as `cmd_headdata`. Split regeneration into
four disjoint shards of 128 cases. Validation is every eighth case (indices
7,15,...): 448 training / 64 validation, all 21 frames. Verify shard indices,
parameters, shapes and finiteness before concatenation. Keep coefficients,
energies, outside-bank squared norms, hashes and generation settings.

Control: apply the identical training routine at both widths to the existing
six-frame-bank coefficient shards `rebuttal-ns3d-hard-rank/hd_s0_0` and
`hd_s0_256`. Compare training-validation fit summaries to
`rdev_s0_64/output/romdev.json`. Approximate reproduction means each validation
median and maximum is within 5% of its stored value; report actual ratios
and any failure. This threshold is registered before training. Also re-fit
the frozen heads on the same validation data to distinguish training
variation from data or evaluation mismatch.

Development: seed 2026111112, all 64 cases, regenerate dense references and
check six stored frames against `rebuttal-ns3d-hard/genB_dev` (relative gap
below $10^{-8}$). Frozen-head development errors must reproduce the earlier
dense development run to relative $10^{-6}$. Operator checks use the existing
alias-free tensor constructor and require relative discrepancies below
$10^{-9}$. Smoke jobs use only small training/development slices and never
held-out cases; their numbers do not support claims.

## Development selection and freezing

For each new head evaluate the paper appendix grid: $M=292,584,1168,2336$,
steps 10,20,40, three sweeps per step. Select the smallest worst error over
the five evolved output times, then the cheapest within 5%, using the
original rank selector's cost order (steps times sweeps, then M). Sweeps
remain fixed at three, as in the appendix. The 10-step calls have states
only every 0.02: their output-time errors remain eligible for selection;
their every-0.01 errors are recorded as unavailable rather than interpolated.
If 10 steps wins, a dense-output-compatible amendment must be registered
before final confirmation, without choosing on held-out data.

Freeze the selected settings, checkpoint hashes and development source hashes
in `DHEAD-FROZEN.json`, commit and mirror before generating held-out fields.
No held-out-driven adjustments. Any change after development observations
requires an amendment here before the affected runs.

## Held-out and criteria

Use 64 new family-B cases, seed **2026120622**. Before any fields are generated,
check their parameters against 512 draws from each known seed: 2026111101,
2026111102, 2026111111, 2026111112, 2026111113 (parameters only), 2026111131,
2026111141, 2026111151, 2026120501, and 2026120601. Require no coincident row
within absolute tolerance $10^{-12}$. Run the cohort once after freezing.

At each width compare the new head, frozen paper head, 21-frame-bank rule
span at 40 steps × 3 sweeps, and six-frame-bank rule span at 20 steps × 3
sweeps (the job-C comparator). Span tests use the existing 98% relative
capture rule and compression tolerance $10^{-6}$, identical to job C.

Per case, error is $\|u(t)-u_{ref}(t)\|_2/\|u_{ref}(0)\|_2$, with the
maximum over (a) five evolved output times and (b) twenty evolved sampled
times at every 0.01. Report initial errors separately, per-time medians,
medians and maxima over cases, paired ratios, nonfinite counts, and counts
with error above 1% and with paired error ratio above two.

For **each width, comparator and time measure separately**, declare the new
head better only when its paired median error ratio is strictly below 1
and its largest-error ratio is at most 1. A claim across both widths requires
both widths to pass; all eight decisions are shown, including failures.
There is no timing threshold and no pooled claim chosen after seeing results.

Timing follows job C: warm complete six-output-frame calls, eight cases
(0,8,...,56), five randomly interleaved repetitions, at least two warm-ups
per arm and explicit GPU burn-in before each timed block. Every timed call
also yields its error; retain per-invocation error and time arrays. Record
21-frame call timing separately where available. Compare time only within
the same job/GPU. Report medians, tails and outlier counts.

## Evidence and stopping

Every job must pass GPU/f64/highest-precision checks, record hardware, job,
commit/config, seed and hashes, and have its own directory. Pull terminal
runs with remote/local checksum comparison before deletion. Retain failures.
Stop new submissions before budget exhaustion. Generate `report/DHEAD.md`
and `report/DHEAD-aggregates.json` exclusively from run evidence with
`report/DHEAD.py`; report provisional status until all required work passes.
Delete the owned namespace only after all inputs/results are retained and
verified locally. Do not modify the canonical lab log or main's reports.
