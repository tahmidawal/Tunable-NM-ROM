# Incompressible trained leaves: running notes

## 2026-12-05 — scope and first experiment

Authorized continuation in the existing tree-study worktree. Only this folder and
the specified ns2 cluster bookkeeping are writable. This narrower instruction
supersedes the general instruction to append to the canonical lab log. No new
branch, worktree, delegation, merge, or sealed-data access. Budget: 40 allocated
GPU-hours; at most three owned jobs, one local wrapped smoke process.

Read the lane rules, prior nsdec reports and source, released method and scorer,
and the successful Burgers designs. Prior velocity leaves have a representation
advantage but lose it under acoustic dynamics. Those reported numbers are prior
evidence, not new measurements.

First route: incompressible vorticity, periodic FFT Poisson solve. A trained shared
nonlinear map predicts scalar leaf coefficients in an orthonormal polynomial
integration basis. The neural weights are fixed online; each leaf stores latent,
mean and scale. Polynomial and equal-size POD leaves use the same evolution and
adaptation machinery. The primary first integrator will evolve short physical
intervals on an auxiliary spectral grid, then conservatively project onto the
tree. This is a projected evolution method, not an acoustic DG method. All FFT
evolution, representation evaluation, projection, tree updates and initial fit
must be charged. Auxiliary grid size and workspace will be reported separately
from evolved leaf unknowns. No claim of mesh-independent cost is intended.

Training uses newly generated nsgen training flows only. Independent validation
flows monitor representation; development cases are reserved for diagnostic
scoring and choices. Initial candidates: compact coefficient autoencoders with
8 and 16 latents, followed if necessary by the continuous coordinate decoder,
tangent/rate training, or a slow/acoustic split in the prior formulation.

Every failure and sweep stays in saved JSON. Final tables are generated from
those JSONs. No success claim until the complete adaptive solves, equal-error
comparison against both polynomial formulations, and equal-size POD control are
measured together on one A100 with repeated warm timings and contention checks.

### First design amendment, before any solver run

The projected full-grid evolution idea above is not the primary method: its
intermediate evolved grid would make a leaf-only unknown count ambiguous.
Instead evolve only the leaf parameters at every RK stage. Reconstruct their
field on the common FFT quadrature grid, invert the periodic Poisson operator,
form the Fourier weak transport/diffusion action, and project the rate into the
polynomial/POD/decoder tangent using the matching discrete mass matrix. The grid
is scratch space at every stage, never an independently evolved solution.
The original projected-evolution idea remains an unimplemented option/control.

Data generation job ns2data1 (7917596), source 80dfb40ce, has passed GPU preflight
on an A100 80GB PCIe. Training uses double precision; saved sample coefficients
are float32 storage and converted back to double before use (storage precision
must be checked separately if it matters at the final tolerances).

### Implementation and qualification

`spectral.py` supplies the periodic Poisson inverse and a symmetrically filtered
skew transport action plus diffusion. `solver.py` advances only the leaf state
with RK4 and a matching discrete tangent mass matrix. It rebuilds an unbalanced
quadtree from a short rate predictor; the FFT coupling does not require face
balance. Current-state fitting uses old leaf latents as candidates, so unchanged
leaves do not incur an avoidable repeated-fit bias. Polynomial, decoder, and POD
leaves share the action, time-step rule, tree criterion, and scoring path.

The arithmetic fixtures are saved in `out/smoke.json` and `out/smoke_mixed.json`.
They check a heat eigenfunction, Nyquist diffusion, divergence, mean conservation,
enstrophy dissipation, decoder projection identity, and a mixed-level tree's weak
action. These are numerical checks on the local GPU, not benchmark timings.
The first smoke exposed Boolean negation of the spectral mask; fixed. Code
inspection then found the Nyquist diffusion coefficient had incorrectly shared
the first-derivative convention; fixed and given an explicit checkerboard test
before any development solve.

Job ns2train8 (7917669), dependent on ns2data1, trains the first compact decoder.
The initial solve harness retains every cold and warm invocation's own errors,
physical-time-weighted unknown counts, timings, and GPU-process contention
samples. The released solver's original chunk-weighted count is retained too.
No measured development performance or success claim yet.

### First polynomial pilot retained

The paired incompressible polynomial pilot is complete and retained under `out/ns2poly1`. All rows are generated in SUMMARY.md. This is not a decoder result. The thin case is nonmonotone with FFT-grid refinement at the same maximum tree level:
- N=128, threshold=0.0003: 1.04295% error, 13128 mean unknowns, 0.802263 warm seconds.
- N=128, threshold=0.0001: 0.838684% error, 16004 mean unknowns, 0.806032 warm seconds.
- N=256, threshold=0.0003: 2.15391% error, 11768 mean unknowns, 1.56752 warm seconds.
- N=256, threshold=0.0001: 2.15463% error, 13048 mean unknowns, 1.53628 warm seconds.
The fine tree limit is restrictive here. At the smaller FFT grid a finest polynomial leaf has as many polynomial coefficients as quadrature samples; grid changes also change this effective space. Do not interpret the smaller-grid result as a converged quadrature result. The next learned/control pilot raises the maximum tree level and sweeps coarser refinement thresholds relevant to equal-error comparisons.
A training submission was refused by the lane cleanliness guard while the newly collected owned retention manifest was uncommitted. No job was created or GPU time charged; the manifest was committed before retrying.

### Scalar decoder evolution and refinement sensor

The representation sweep `ns2repr8` supports a coarse-threshold scalar decoder
advantage, but the first evolution sweep `ns2solve8` loses most of it during
refinement. The run remains in progress; its complete tables will be generated
from the retained JSON. No learning-specific gain is inferred from the much
larger improvement caused by changing the PDE formulation.

Added an optional tangent predictor sensor: fit the current state and project
the increment onto that state's decoder tangent, instead of fitting a finite
Euler-extrapolated field. A finite extrapolation can penalize manifold curvature
even for a tangent rate; this is a hypothesis to test, not an established cause.
The existing Euler sensor remains available and is the default. The mixed-tree
fixture now compares this projection with the actual solver rate's directional
derivative (`out/smoke_mixed.json`); it passes. The wider latent decoder training
`ns2train16` is complete, checksummed, retained, and its job staging removed.

Prepared an additional solver-relevant training option before seeing the full
finer-grid sweep: independent generated trajectories supply the physical
vorticity rate as well as the state. The optional loss matches the directional
derivative of the autoencoder reconstruction along the normalized physical
rate. State and rate receive identical symmetry augmentation. The POD control
receives the same state/rate covariance weighting. New rate data will use
float64 storage; existing v1 training remains reproducible. A finite-difference
check of the training loss gradient passes (`out/smoke_training.json`). This is
an implemented experiment option, not yet a measured improvement.

Code inspection found a separate selection restriction: the first policy tried
trained/POD leaves only when a polynomial leaf at the same level failed. It
therefore never collected the smaller coordinate count of a trained leaf when
both representations passed. Added an explicit `economical` policy that tests
both and chooses the reduced leaf when it passes and has fewer coordinates;
the original `enrich` policy remains reproducible. The coverage/mean fixture
checks that selecting it never duplicates a leaf. Also prepared coefficient
truncation during training: a smaller output polynomial order permits honest
overintegration on finer leaves at a smaller FFT grid, without changing the
quadrature sufficiency rule.

The compact model `k8q8` is retained under `out/ns2trainq8`. Its short local
initial-state diagnostic uses active trained leaves on the thin development
case, unlike the earlier diagnostic that selected none. Mass conditioning,
finite evolution and enstrophy change are recorded in
`out/diag_econ_initial.json`; this is a debugging check, not a timing result or
full-trajectory accuracy claim. The rate-data job repeats the same independently
seeded flows and spectral grid already resolution-qualified in `ns2data1`; the
expensive doubled-grid comparison is not duplicated in that job.

### Qualification prepared while sweeps run

`verify.py` independently checks retained output hashes, source file hashes
against their actual git history, GPU preflight, full precision, and each warm
invocation's GPU contention samples. Its current result is retained in
`out/verification.json`. The completed pilot rows pass. Auxiliary source
qualification now includes a direct-grid control and the complete polynomial
leaf-space limit (`job_gridcheck.py`), with time-step halving. This diagnostic
will distinguish Fourier-grid error from leaf reduction and scoring error; the
direct grid is explicitly excluded from reduced-method unknown-count claims.

Rate-aware training now retains independent validation error distributions
after the same latent fitting used online, and the equal-size POD projection
errors on those samples. These are coefficient-space tangent diagnostics, not
claims about the numerical interface rates of the evolving tree.

The independently regenerated rate dataset `rates1` is now checksummed and its
job output retained; the large arrays remain in the shared ns2 training-data
directory. A sequential single-GPU training suite compares state-only and
rate-weighted losses, smaller and larger latent dimensions, and decoder width.
All variants use these same float64 samples and keep their own unique shared
model names. Selection will use the recorded validation diagnostics and actual
development evolution, with every attempted variant retained.

Prepared a low-polynomial-moment complement as another solver-side option.
With `base_p=1`, the decoder supplies only coefficients outside the tensor
bilinear subspace, whose four coefficients advance independently. The original
trained map and full-profile encoder are reused; fitting minimizes the remaining
high-mode error. A decoder with eight latents then has thirteen coordinates
(eight latents, four polynomial coefficients and amplitude); its POD control
has thirteen coordinates too. The motivation is to preserve smooth low-moment
rates even when the learned shape tangent is imperfect. This is not yet a
measured improvement. The mixed-tree conservation, tangent, coverage and
enstrophy fixtures pass for this option; the original constant-only option
remains the default.

The trained low-moment complement does **not** pass its first real-field
stability probe at the default step. The first probe overflowed and exposed a
diagnostic serialization bug (nonfinite metrics were rejected rather than
saved); the diagnostic now records those failures explicitly. After enforcing
the low moments in the actual quadrature, the repeated probe is retained in
`out/diag_econ_base1.json` and still becomes nonfinite within four steps. Its
parameter rates are much larger than the constant-only decoder's. The synthetic
algebra fixtures therefore establish only implementation identities, not this
variant's stability. It remains experimental and is not a selected method.

The broad economical tangent-sensor sweep also encounters nonfinite thin-case
trajectories at coarse thresholds. Those failures remain in the run JSON. The
next choices are informed by the tighter thresholds and rate-trained decoders;
possible safeguards, if still needed, are a nonlinear predictor sensor or a
polynomial fallback based on excessive latent motion. Neither safeguard has
yet been claimed as a measured fix.

The rate-training suite is complete and retained under `out/ns2rtrain`.
The wider eight-latent, rate-weighted decoder improves both state fitting and
rate-tangent validation errors over the corresponding state-only compact map;
the generated tables include every variant and the POD controls. It is the next
evolution candidate. The sixteen-latent model is also retained for an additional
capacity check. The larger-output-order tangent-sensor sweep `ns2tan8` is
retained too: most thin-case leaves still fall back to polynomials, so its good
tight-threshold accuracy is not evidence of a substantial learned contribution.

The first `ns2rate8` submission failed during archive extraction with an
unexpected EOF (exit 143), before a batch script or job was created. Queue and
ledger checks confirmed this, and the cluster share had ample free space. The
exact owned partial staging directory was removed before retrying through the
lane tool. The incident is recorded in `out/submission_failure_ns2rate8.json`;
it consumed no allocated GPU time. Its cause is not established.

The low-moment complement's smaller-step probe is now retained over the same
physical interval as the failed default-step probe
(`out/diag_econ_base1_smallstep40.json`). It remains finite there, but this is
only a short debugging result, not a complete stability or accuracy finding.

The complete economical compact-decoder sweep is retained as `ns2econ8`, with
all failed and successful thresholds. It has active trained leaves and points
that beat the released tree on both development cases, but only one warm timing
per point so far. Against the incompressible polynomial and POD controls, the
learned contribution is still weaker, especially on the thin case. This is why
the rate-trained sweep and final repeated comparison remain necessary.

`ns2grid1` verifies that the full polynomial leaf-space limit agrees with the
direct Fourier action to roundoff and resolves both development cases well
below the target errors. The much larger reduced-tree errors therefore cannot
be attributed to a hard Fourier-grid accuracy floor. All diagnostic rows and
step-halving results are generated in SUMMARY.md.

### Amplitude coordinates as a stability hypothesis

The standard decoder's parameter ODE divides latent rates by its evolving
amplitude. Near small amplitudes, or where amplitude and shape directions are
nearly redundant, this can produce large coordinate motion despite a moderate
physical field rate. Added a separately trained homogeneous decoder option:
the latent vector's radius carries amplitude, and a trained angular network
plus a learned linear skip gives the field. Nine latent coordinates plus mean
have the same ten independent coordinates as the standard eight-shape-latent,
amplitude, and mean leaf. There is no separate amplitude division in this ODE.
This changes the parameterization, not the PDE or a hand-designed flow shape.
Its homogeneity, weak action, conservation, fitting coverage and rate projection
identities pass the local fixture. Stability and benchmark gains are still
unmeasured; the rate-trained standard decoder remains an independent candidate.

Homogeneous training is retained under `out/ns2htrain`. The wide rate-weighted
model passes the real thin-case initial-state probe at the original step, with
an entirely trained initial tree at the selected diagnostic threshold; all
conditioning and rate values are saved in `out/diag_homogeneous_initial.json`.
This motivates a full rollout sweep, not a stability claim from a short test.

GPU accounting now includes the exact elapsed durations of this folder's local
`jaxrun` systemd scopes, including failed probes, as well as Slurm allocation
hours. These local durations are accounting only; benchmark timing tables still
use A100 jobs exclusively. All retained neural and POD weights are checked for
float64 storage in `verify.py`.

### Adaptive step qualification and storage scope

Added `job_accuracy.py` to compare full output velocity fields across step
sizes with adaptation active, alongside reference errors and tree signatures.
This avoids treating a small change in one scalar error as evidence of field
convergence. The new homogeneous evolution sweep is running as `ns2h9`.

The initial `v1` state-only training samples were stored in float32, although
training and evolution were double precision. Those pilot results are retained
as exploratory history, not eligible final full-precision evidence. The
regenerated `rates1` coefficients and rates, and the rate/homogeneous training
suites, are float64 throughout. The data generator now defaults to float64.
`METHOD.md` records the Fourier coupling, independent coordinate counts,
training construction, and the distinction between leaf evolution and FFT
scratch storage.

The comparison generator now uses each released row's exact observed error as
its cap, rather than a nearby round percentage. It reports the fewest-unknown
eligible measured setting and requires every warm repetition to meet that cap.
The closing-report generator additionally requires a completed, uncontended
five-warm-repeat sweep, full-precision training-data provenance, active learned
leaves in both selected trajectories, all owned jobs accounted and terminal,
and a field-level step-halving check at each selected trained setting.

Source verification now connects every solve's model hash to its retained
training run and every training-file hash to the generated dataset. The
regenerated state's seeds, times, cases and coefficient-floor diagnostics match
the originally resolution-qualified generator exactly. Warm repetitions in
all retained pilots reused the cold pass's full set of compiled tree shapes.

### Capacity check before choosing the final model

The homogeneous map avoids the standard map's observed late thin-case
nonfinite failure at a medium threshold, but its thin-case field changes under
step refinement there. The independent POD control remains competitive or
better at that error range. The exact results will be retained from `ns2hstep`,
`ns2h9`, and `ns2rate8`; no coarse thin-case point is being treated as qualified
final evidence.

Before selecting the final model, test homogeneous maps with a larger latent
space: a compact-output variant that still uses fewer coordinates per leaf
than the polynomial, and a higher-output-order variant that may retain coarse
thin layers. Both use the same float64 state/rate data and training loss. This
is a measured capacity check; the polynomial formulation's gain alone is not
being attributed to nonlinear learning.

The standard rate-trained sweep `ns2rate8`, complete adaptive field checks
`ns2hstep`, and larger homogeneous training suite `ns2captrain` are retained
with checksums and their staging directories removed. The thin-case coarse
homogeneous check has substantial step sensitivity; the tighter check has a
field gap within the predeclared fraction of the released error cap. SUMMARY.md
contains every field gap, reference error and tree-change comparison.

The next capacity pilots focus on the difficult thin case. The compact-output
thirteen-latent model tests a higher-capacity leaf that remains smaller than
its polynomial alternative. The sixteen-order, seventeen-latent model tests
whether a richer output space retains larger patches; it will be checked at
two FFT resolutions with the same-grid polynomial and POD controls. The other
higher-order trained model remains a validation-only variant unless further
evidence justifies evolving it. Final performance claims will still require
both cases and the repeated same-job comparison.

### Train the polynomial complement, rather than mask it afterward

The larger compact map improves independent fitting diagnostics but does not
improve the medium-threshold thin-case evolution. This reinforces that more
latent coordinates alone do not fix the solver mismatch. Added a targeted
alternative: independent tensor-bilinear or tensor-biquadratic coefficients,
with the homogeneous decoder trained only on the remaining coefficient shape
and its normalized rate. This differs from the earlier failed post-hoc
low-moment probe, whose latent coordinates had already been trained to encode
those removed moments. The matching POD control receives the same independent
polynomial block and the same total coordinate count.

Local wrapped checks pass for training gradients, mixed-tree weak action,
conservation, homogeneity, warm projection, and exact low-polynomial
reconstruction for both decoder and POD. The original homogeneous fixture
reproduces its earlier results unchanged. The three next training variants
compare a smaller bilinear complement, a richer bilinear complement, and a
biquadratic complement; all use the existing independent float64 state/rate
samples. No new data or benchmark references enter training.

The complete `ns2h9` sweep is now retained with its staging directory removed.
It supplies a viable development benchmark candidate against the released
method, while the same-formulation thin-case controls remain stronger in
unknown count. The complement experiment targets that distinction explicitly.

### Retained capacity results and final complement pilots

The complete `ns2cap8`, `ns2cap16`, and `ns2btrain` outputs are checksum-retained
and their owned staging directories removed. The compact larger decoder does
not improve the thin-case medium thresholds; the higher-order accurate rows
largely revert to polynomial leaves. All rows, including nonmonotone errors,
remain in the generated summary. Capacity alone is not the solution.

All three properly trained low-polynomial complements pass wrapped local
initial-condition conditioning and short evolution probes; raw diagnostics are
in `out/diag_trainedbase*_initial.json`. Their validation errors normalize the
remaining high-order shape, so they are not directly comparable with earlier
full-shape normalized diagnostics. Full thin-case evolution will decide.

The next sweep driver evaluates the analytic initial field inside its solve
timer. Earlier pilot timings already included initial tree fitting but built
that field just before the timer; they are explicitly labelled in SUMMARY.md.
The final repeated comparison will include both costs. Effective maximum tree
levels are now reported separately from requested levels at each FFT grid.

## 2026-12-06 — selecting and qualifying the repeated comparison

Submitted `ns2base9`, `ns2base2`, and `ns2base5` as separate A100 jobs through
the lane tool, with each script and ledger update immediately committed. These
complete the targeted trained-complement comparison before model selection.
The final field-check driver can now restrict each threshold to one method,
allowing checks at the exact selected nonlinear, polynomial, and POD rows.
The closing generator requires all three to pass the same predeclared
step-halving field-gap gate, checks their full solver configuration against
the timing job, and refuses contended or incomplete evidence.

The final selected row must also meet the same reference-error ceiling after
step halving. A small field gap alone is not enough for a point lying right on
the ceiling; the stricter requirement guards against temporal cancellation.
This numerical qualification is set before the repeated final sweep.

If a cheaper measured row fails those checks, it remains in the full sweep
and is explicitly excluded from the final selection, with the reason and
field gap printed in the summary. The selector examines candidates in
increasing unknown count and refuses to skip an unchecked cheaper candidate.
This rule applies identically to nonlinear, polynomial and POD trajectories.

`ns2base2` has been retained with checksums and its staging directory removed.
Its independent biquadratic block does not improve the thin-case unknown count
over the original homogeneous candidate. `ns2hqual` checks that original
candidate at the relevant fine-cap thresholds while the other pilots finish.
Large result JSONs may be whitespace-compacted for versioning; the retained
source hash and parsed-value equality preserve every repetition and history.

`ns2base5` is also checksum-retained and its staging directory removed. The
smaller bilinear complement slightly reduces thin-case unknowns relative to
the original homogeneous pilot but does not beat the same-formulation
polynomial there. The richer complement in `ns2base9` has a promising medium
threshold below that polynomial count, followed by a worse error at the next
tighter threshold. This nonmonotonicity is retained, not interpolated away.
`ns2bqual` therefore starts with the exact promising thin-case setting and
compares full, half and quarter steps before final model/step selection.

The apparent same-formulation thin-case count advantage at the richer
complement's `0.003` threshold is **not accepted**: its half-step trajectory
misses the released fine error cap. The original-step measurement remains
valid as a recorded pilot, but the inference of a robust same-formulation win
from that point is withdrawn. The original homogeneous decoder remains the
leading final candidate while its fine-threshold checks finish. No new
architecture variants are planned; the goal is the qualified repeated
comparison against the released method, with both controls reported honestly.

### Final model and sweep decision

Selected `h9q8r25w128`: the homogeneous scalar decoder with nine latent
coordinates and an explicit mean, using the float64 rate-training dataset.
Keep `base_p=0`, the Euler predictor, economical leaf policy, FFT width 256,
and the original step factor. Its thin-case `0.002` setting remains inside
the released fine cap after halving the step and passes the predeclared field
gap gate. Adaptive trees can change under step refinement; this is a bounded
field-sensitivity check, not a claim of clean fourth-order convergence.

The final job will measure both development cases, all three incompressible
leaf types and the released solver, with one cold and five warm repetitions.
Use the complete threshold list `0.02,0.01,0.007,0.005,0.003,0.002,0.001,0.0003`
and released thresholds `0.01,0.007,0.005,0.003` at the released degree and
maximum level. Every selected final row must still pass the numerical gates;
the controls' checks and the rejected complement study will finish and be
retained alongside it. No claim will mix timings between jobs.

### One remaining threshold bracket, without a new architecture

The original homogeneous thin-case count gap to the incompressible polynomial
control is smaller than the spacing between the nearest pilot thresholds.
Before concluding that learning adds no thin-case count benefit, `job_edge.py`
will check `0.00275,0.0025,0.00225`, with complete trajectories and step-halving
field checks. This is a finite bracket check of the chosen model, not another
architecture search. The current repeated sweep continues. If the bracket
finds a qualified improvement, it must be remeasured with both cases and all
controls in a single repeated job; no cross-job time comparison will be used.

All three original-step bracket trajectories miss the released fine cap.
The bracket therefore does not supply a better qualifying row, and no
additional repeated timing job is needed on that basis. Its already running
field checks will finish and be retained. `ns2final` remains the selected
repeated comparison. The report generator can combine verified field-check
sources while keeping every reported performance row in that one timing job;
it records the check source per selected or excluded candidate.

`ns2bqual` and `ns2edge` have finished, been checksum-retained, and had their
owned staging directories removed. The intermediate thresholds remain above
the fine error cap after step halving too. The richer complement's apparent
medium-threshold gain also fails the field-gap gate and stays above the cap
at the quarter step; its finer stable row uses more unknowns than the chosen
homogeneous model. All values are now in generated SUMMARY.md.

## 2026-12-06 — final repeated result and closeout

Final job `ns2final` (7919940) completed at source `214dcc90e199966204d0993b2181e4581480c21a`. All 27 owned jobs are terminal and checksum-retained; their staging directories have been removed. No owned jobs remain queued. Shared training data and models stay in the owned paralab namespace. The verifier passed 365 finite, uncontended timing rows across all retained jobs.

`nsA_thick`: at the released 0.405722% error ceiling, the trained row has 0.331717% error, 1755.38 mean unknowns, and 3.73471 median warm seconds. That is 89.3437% fewer unknowns and 4.08865 times faster than the released row, within the same final A100 job.
`nsB_thin`: at the released 2.47492% error ceiling, the trained row has 2.18622% error, 10178.6 mean unknowns, and 3.97618 median warm seconds. That is 71.0404% fewer unknowns and 10.8753 times faster than the released row, within the same final A100 job.

The primary released-baseline target is met on both development cases. The same-formulation controls are faster; on the thin case they also use fewer unknowns. The final report separates those facts from the benefit of removing acoustics and states the active trained-coordinate share. All selected nonlinear, polynomial and POD rows pass the declared half-step error and field-gap gates. The richer complement’s apparent medium-threshold gain remains withdrawn; the bounded threshold bracket did not improve the selected row.

Total charged GPU use is 10.6104361 hours of 40, comprising 10.5197222 A100 allocation hours and 0.0907138408 local smoke-test scope hours. Training source `8d81748d25a15fa6af46a5021d5f8ad90d56f76c`. REPORT.md has 465 whitespace-delimited words and is generated from the retained final selection; SUMMARY.md includes every retained sweep and explicit retractions. The final full-sweep figure was visually inspected with its legend outside the data panels.

No numerical solver changes followed the final source commit. Closing edits clarify the unregularized energy identity, the distinction between raw and qualified sweep selections, and the control comparison. No sealed data were opened. General tree Poisson solves and sealed-case generalization remain untested; split-acoustic and acoustic-trajectory variants were not pursued after the incompressible target was achieved. No other session’s jobs were changed or cancelled.

## 2026-12-06 — Round 2: matched learned-leaf and local-tree target

Owner correction accepted: the earlier result establishes a formulation win over
the released acoustic tree. It does not establish trained-leaf superiority over
the matched incompressible polynomial and POD controls. That target is open.
R1-REPORT.md and R1-SUMMARY.md preserve the first-round closeout. Continue in
this folder and branch, without delegation or changes to sealed-data rules.
Round 2 permits 30 additional GPU-hours; the submission guard charges all old
allocations and enforces the smaller of that incremental allowance and the
new total ceiling of 70 hours.

First measured candidates: compact scalar coefficient decoders at output order
four, allowing trained leaves on finer levels at the required quadrature ratio;
a distilled order-eight decoder; batched analytic tangents; less frequent
adaptation; step-size sweeps shared with both controls. Existing independent
training flows already span layer thickness and viscosity around the thin
case; development snapshots remain forbidden as training targets.

Tree-native route: balanced DG leaves, a periodic symmetric elliptic operator
solved on the tree with GPU preconditioned CG and warm starts, local face
advection/diffusion, and local coefficient transfers on regridding. No uniform
grid/FFT may enter its online action or adaptation. Full uniform spectral
resolution/step sweeps will be timed beside the final matched tree methods.
Numerical checks must cover elliptic residual and gauge, face coverage,
conservation, eigenfunctions, and actual output-field step sensitivity.

### Round 2 implementation and pilot ledger

`ns2r2train` trains compact homogeneous order-four maps (five or seven latents)
and an order-eight width-32 map, using the existing independent rate dataset.
`ns2r2dist` distils the first-round order-eight teacher's values and tangents
on training leaves only. Both are retained with their training losses and
source hashes. `ns2r2tree0` is the initial short-trajectory tree pilot; it used
quadrature resampling at regrids and is not eligible for final comparisons.

Subsequent tree sources use exact dyadic moment restriction/prolongation.
Mixed-level face coverage, SIP symmetry, gauge/residual, constant/circulation
preservation, manufactured Poisson refinement, integral transfer, and active
nonlinear/POD evolution fixtures are retained under out/r2_*.json.
The fused homogeneous tangent matches automatic differentiation to roundoff.
The FFT implementation now batches all nonlinear leaves across levels in each
stage. Constant POD mass inverses are precomputed; Gauss-DG POD uses its
orthonormal projection, so the linear control is optimized too.

`ns2r2fft7` measures compact seven-latent FFT leaves, both controls, larger
steps and less frequent adaptation, with a half-step field comparison per
setting. `ns2r2tree1` is the full-trajectory tree-native pilot with exact
transfers, optimized POD, three thresholds, both cases and matched step checks.
The next compact/distilled comparison will share one allocated GPU, followed
by a repeated final job after the measured settings are chosen. Pilot timings
are not final performance claims. The stricter primary verdict remains open.

### Interpretation and the remaining solver-training arm

Retracted progress inference: early commentary compared a compact pilot's wall
time with Round 1. Those allocations differ, so that is not accepted speedup
evidence. All final speed claims must use rows in the same repeated A100 job.
The native pilot's stored component breakdown identifies Poisson iteration
work as its principal cost; fitting is a smaller component there.

The updated native implementation measures a symmetric geometric DG coarse
cycle, richer streamfunctions and a looser explicit elliptic tolerance, with
actual residuals and field qualification retained. The higher-order learned
patch must be able to replace several cubic leaves; equal-order compression
alone is not assumed to make native evolution faster. All matched polynomial
and POD controls receive the same local action and Poisson space.

A final serious training arm is prepared: regenerate independent thin-family
members on the cluster through the actual polynomial FFT tree, and train on
its tested weak rates and resulting fields. This addresses the remaining
difference between spectral-flow training and online solver trajectories.
It will use fresh generated training/validation ids, never development frames.
The existing compact/distilled and native pilots will finish; their complete
arrays and failures remain part of the generated summary.

The first solver-trajectory training allocation failed before data generation:
importing the wrapper resolved the legacy trainer after common.py prepended
read-only helper paths. Its log and source are retained; no training result is
accepted. Own-module precedence is now explicit and the wrapper's import
resolution was checked in a short wrapped local process. The next unique
allocation reuses the still-absent immutable data tag. Failed allocation and
local import-check time are included in accounting.

The strongest classical row will use a compact Fourier Galerkin state with
strict alias-free product padding and timed oversampled initial projection.
Active real Fourier modes and FFT scratch size are both reported. An operator
fixture agrees with the released full-grid integrating-factor implementation
when both have identical mode support. This avoids weakening the classical
comparison through aliased coarse initial sampling or counting zero padding
as independently evolved state.

Two remaining inexpensive cost measurements are prepared: fused small SPD
solves inside latent fitting, and a trained encoder correction supervised by
optimized training-leaf latents, with the decoder/POD unchanged. The latter
will test zero-iteration fitting. No development states enter those labels.

### Native resolution and bounded remaining search

The native thin case has not converged with its earlier maximum level. The
initial analytic-velocity diagnostic in out/r2_native_initial.json shows a
large improvement when another level is permitted; it is an initial-state
accuracy check, not an evolved benchmark or a timing result. Future native
sweeps therefore allow the additional level before interpreting a thin-case
error floor. Fine training leaves are prepared by exact restrictions of the
existing qualified physical training polynomials, with parent hashes kept.
Continued shared-decoder training preserves the stronger existing models.

The classical native comparison is strengthened as well: a natural cubic
vorticity DG action can use the richer streamfunction space directly; a full
order-seven polynomial control is also available. This avoids crediting any
extra work or diffusion from embedding a cubic state in an order-seven lifting
operator to nonlinear training. Each control gets measured stable step sizes.
The POD control still shares the nonlinear arm's entire output/Poisson space.

The remaining architectural search is bounded to the prepared solver-state
training and amortized FFT fits, the stronger physical decoders continued
through the new fine level, and native step/Poisson calibration with natural
and higher-order classical controls. After these measured arms, freeze the
architecture and run the full repeated comparison; report a negative verdict
if neither trained variant beats both matched controls. Do not add an open-ended
series of unmeasured variants.

The fine-level continuation is complete and retained as ns2r2fine6. The next
bounded pilot recipe measures both continued capacities and their equal-size
POD controls, the original strong physical decoder, natural cubic and full
seventh-degree native polynomial actions, and the uniform spectral resolution
sweep. Native maximum level is raised before judging the thin-case floor.
The amortized-fitting allocation is ns2r2amort (7939132); its encoder training
uses independent training-leaf optimized latents, with all development solves
reserved for measured comparisons. Neither allocation establishes a win yet.

The final comparison harness now includes the unchanged released acoustic
method in the same allocation, rather than carrying its wall time across
hardware. The compact Fourier control receives static padding/slices instead
of generic complex scatters; this is an implementation optimization of the
same tested Galerkin action. The operator fixture still agrees with the
released action on identical mode support. A short cluster calibration will
check its cost and stable-step choices before the final recipe is frozen.
Closing scripts select only fully field-qualified rows and retain both the
fastest and the smallest qualified controls when computing shortfalls.

The compact-spectral and released-wrapper calibration ns2r2classic is complete,
checksummed and staged outputs removed. Its static-pad operator has unchanged
mode dynamics. Unstable larger steps (including finite but enormous errors)
are preserved; none qualify. The released thin-case half-step comparison also
changes its physical regrid cadence because its original policy adapts every
fixed number of steps. It remains the unchanged released formulation reference,
not a field-convergence-certified new-method row. Final learned/control rows
must pass the predeclared field gates at fixed physical adaptation intervals.

The aggressive native stable-step bracket ns2r2steps is retained: 32 settings, all failed before qualifying warm data. No polynomial, trained or POD arm gains a certified large-step advantage there. The final calibration narrows to smaller steps for the strongest continued decoder and its matched POD; the existing natural/full-polynomial pilot supplies their control bracket. This is step calibration of the frozen architectures, not an additional model family.

Diagnostic correction before final measurement: native pilots accumulated the
RK-stage and setup Poisson residuals/iterations, but omitted the extra solve
used to construct the adaptation predictor from those counters. Its wall time
was already charged. New sources accumulate and gate that solve as well and
explicitly tag the scope as all RK, setup and predictor solves. Final native
qualification requires that tag and the independent tighter-tolerance field
check; earlier maximum-residual and iteration statistics have narrower scope.

Added independent analytic weak-rate consistency fixtures on uniform native
meshes to separate initial spatial resolution from adaptive/full-trajectory
error. The first coarse-only range failed a monotonicity assertion; its printed
values and failure are preserved. Extending cubic refinement and checking the
seventh-degree action shows decreasing weak-rate errors on the finer ranges,
with substantial derivative error still present on coarse thin-layer cells.
This motivates adequate native resolution; it does not certify evolved error.
All fixture numbers are generated into SUMMARY.md from saved JSON, and their
local wrapped process time is included in accounting.

Final field-sensitivity checks will compare against the actual median-time
representative invocation's saved velocity fields, rather than assuming that
the last warm invocation is identical. All repetitions' errors and paired costs
remain saved. The extra field arrays are scoring-only host storage, outside
the timer; no online state or method changes.

Validation cost improvement only: independent half-step trajectories may reuse
the main solver's compiled kernels. Every run still rebuilds its initial field
and tree, with a zero initial Poisson guess; no final state is reused. The
fresh-instance comparison is retained in out/r2_half_cache_check.json. This
changes validation compilation overhead, not any reported main warm time.

The local-degree audit exposed a concrete remaining native cost penalty:
embedded cubic fallback cells retained degree-seven auxiliary-gradient lifting
modes and used the global high-order finest-cell time-step bound. Added periodic
hp-LDG with each cell's true gradient space and the released degree/width
eigenvalue estimate. Both POD and polynomial controls receive the same rule;
the pure cubic baseline keeps its natural low-cost action. Polynomial-limit,
mixed-degree circulation, viscous dissipation and active trained/POD evolution
fixtures pass. The first active-count fixture used exact equality on a floating
physical-time average; changing that assertion to a numerical tolerance passed.

Only the owned allocation ns2r2small (7939385) was cancelled, after checking its
numeric id/account/name, to replace the superseded embedded-cubic calibration
with this degree-aware measurement. All saved completed rows and logs were
checksummed, retained, and staging removed; the incomplete sweep and every
missing completed measurement are explicit in the generated tables. It is not
a completed sweep or a numerical failure. Its full allocated time is charged.
The remaining search is one degree-aware pilot with the existing two continued
capacities and controls, then the frozen final repeated comparison. No further
network family or operator variant is planned.

An extra fixture initially assumed the cubic G8 and G16 actions would match
for arbitrary random streamfunctions. That assertion failed because LF uses a
pointwise maximum/absolute velocity, which is not a polynomial. The retained
fixture now distinguishes this quadrature difference from the polynomial-space
identity: matched quadrature agrees to roundoff; constant velocity also agrees
across G8/G16. The natural cubic baseline retains its lower-cost quadrature,
and the POD and trained arms share the higher-order quadrature. No equality
claim across arbitrary LF quadratures is made.

The superseded multi-stage ns2r2tune allocation (7939190) was also stopped by
its verified owned numeric id. Its completed spectral/natural-cubic/full-P7
control stages and partial original-decoder rows are retained. The committed
original recipe is preserved in out/superseded_ns2r2tune.json; uncompleted and
unstarted stages are explicitly listed in SUMMARY.md, including the unmeasured
FFT pilot settings. Final FFT comparisons will include the already qualified
original trained model and the measured amortized solver-trained candidate.
The degree-aware calibration replaces the expensive obsolete native branch;
this is resource allocation, not a completed-sweep or numerical-failure claim.

One policy ablation remains inside the degree-aware calibration: enrichment
tries trained/POD leaves only where cubic would refine, and skips fitting on
passing cubic cells. The existing economical policy compresses even passing
cells, but its higher output degree may constrain the global explicit step.
Both reduced types receive the same policy. This is the previously successful
Burgers policy option applied to the corrected native cost model, not another
network family or operator. Its pilot includes the original coarse released
tier as well as fine thresholds; final reporting will keep the frozen fine
ceilings primary and separately analyze both original released tiers.

Poisson tolerance is the remaining cost parameter to qualify, using the
predeclared velocity-field gate rather than a truth-manufacturing residual.
The prepared tolerance pilot applies the same residual range to natural cubic,
matched higher-quadrature cubic, full degree-seven, both trained capacities and
their POD controls. Each point includes a full half-step trajectory and a
separate tenfold tighter elliptic trajectory. This tests whether the present
residual target oversolves the benchmark; it introduces no operator or model
variant. Final settings must still pass these field checks independently.

The final cost calibration also brackets larger FFT steps for the actual
solver-trained compact decoder, including the aggressive thick-case range
and the thinner-case intermediate range, with both controls. Zero-fit sweeps
and one-fit anchor checks use the same fixed trained decoder. This is the last
step-size/elliptic-tolerance calibration before selecting and freezing the full
repeated comparison; no additional network or operator is introduced.

For the remaining loose-tolerance calibration and final qualification, the
independent Poisson reference target is the smaller of one tenth the candidate
residual and 1e-7. Thus a loose candidate is checked against a tight trajectory,
not just a nearby potentially unconverged residual plateau. Its entire field
trajectory and actual achieved residual are retained. This validation work is
outside the reported main warm time and inside total GPU-hour accounting.

The remaining economical-policy allocation ns2r2hp (7939786) was pruned after
its recorded thick-case point missed the count/time target against its own
polynomial control. Its completed control stages and partial reduced rows are
retained; its committed full plan and missing stages are preserved under
out/superseded_ns2r2hp.json. This is not a completed-sweep claim. Only this owned
numeric id was stopped after checking the queued account/name. Enrichment and
cost calibration continue, with the final repeated allocation taking priority
over further slow exploratory runs.

CG implementation cost correction: skip applying the preconditioner when the
initial or newly updated residual already satisfies the stopping criterion.
The linear operator, target, state update and accepted CG iterations are
unchanged. The old/new solution and zero-iteration checks are retained in
out/r2_cg_lazy_check.json. All final controls receive this same implementation.
No standalone speedup is claimed from this local numerical fixture.

The last cost bracket includes aggressive native step multipliers after the
enrichment correction, for all polynomial alternatives, both reduced sizes and
POD. Those runs retain tight Poisson work so an inexact velocity cannot hide a
stability failure. Separately, zero-iteration CG returns the already computed
actual initial residual instead of applying the operator again; nonzero solves
still recompute the actual residual. The old/new numerical check passes again.

The closing summary now also generates a compact per-allocation attempt overview from the retained rows, with both original error tiers, qualified counts, and count/time ratios to controls within the same allocation. Exploratory qualification is explicitly weaker than final five-repeat plus elliptic certification. Reporting labels now call the fit counter leaf targets, rather than batch calls; the numerical counter itself is unchanged.

One resolution closure is added before freezing: the existing cubic-output decoder has only been tested with a level-five native cap, where the thin-case polynomial control was also underresolved. The degree-seven native measurement now exposes a costly finest-leaf explicit bound. The unchanged cubic-output TreeSolver, existing amortized solver-trained model and matched POD will therefore be measured at level six, with both controls, the same Poisson implementation and independent tight-field checks. This is a resolution/cost closure using existing code and weights, not another network or operator. The small committed pilot uses two thresholds around each fine target; final selected methods still receive a full repeated threshold sweep. No learned-leaf conclusion is inferred before measuring it.

The cubic level-six closure includes zero/one online fitting-iteration anchors at the finer of its two thresholds. These reuse the already trained amortized encoder, not a new decoder. Polynomial and POD controls from its five-iteration stages share the identical operator, model dimension, allocation and numerical tolerances; their fitting iteration argument is unused. This records the native refitting cost lever before selecting the final method.

The amortized-encoder allocation completed and its full outputs were checksummed, verified and retained; staging was removed. The trained decoder and POD were fixed while only the inverse encoder was trained. It retained 96 setting rows. Generated fine-ceiling half-step-qualified trained counts:
r2a7physical, nsA_thick: 2 / 8.
r2a7physical, nsB_thin: 0 / 8.
r2a7solver64, nsA_thick: 8 / 8.
r2a7solver64, nsB_thin: 0 / 8.
These remain two-repetition exploratory measurements; the larger-step follow-up and final repeated comparison determine the performance verdict.

The already trained higher-capacity continued model must also receive an FFT cost probe before closing. The earlier multi-stage tune plan was pruned before its FFT stages, so there is no measurement of that combination. This uses the existing model, existing fused FFT solver and matched controls, at the original useful thick/thin threshold anchors and larger steps. It addresses the remaining capacity-plus-step option without introducing a new network or operator. The strongest original qualified FFT decoder remains a required final anchor regardless of this probe outcome.

The owned enrichment allocation ns2r2hpe was stopped by its verified numeric id after its completed fine thick-case and coarse thin-case points missed the polynomial count/time target. The full committed plan is preserved in out/superseded_ns2r2hpe.json; all completed rows and all missing or unstarted stages remain explicit. This is resource pruning, not numerical failure or a completed-sweep claim. Its remaining allocation was redirected to the existing higher-capacity FFT probe and final repeated comparison. Raw outputs were checksummed before staging removal.

The strongest decoder also needs the already implemented inverse-fit cost lever, rather than applying it only to the smaller decoder. Prior encoder-training durations are retained separately from their much longer solve pilots. A targeted driver now trains only the inverse correction of an existing fixed higher-capacity decoder, on its own independent training leaves, and measures zero/one fit iteration plus matched polynomial/POD controls in the same allocation. It introduces no new decoder or PDE operator. Its targeted step anchors precede the final full threshold sweep.

The final policy closure combines existing pieces rather than changing a decoder: FFT enrichment skips trained/POD fits on already passing cubic cells, and the same previously implemented inverse correction avoids repeated nonlinear fitting. The generic targeted driver now accepts enrichment and reuse of an immutable already-trained encoder, alongside inverse training of the original qualified decoder. This closes the unmeasured interaction of the successful original model, larger trained capacity, policy and fitting cost. Numerical field gates remain unchanged, and the final selected method still gets full threshold sweeps on one allocation.

The higher-capacity FFT step probe completed; all rows were retained and verified. Its generated trained-point diagnostics are:
nsA_thick fft:0.003:4:0.05: ok; worst error 0.0026570542, unknowns 2143.8333, warm seconds 1.4796698, half-step field gap 2.2027346e-06.
nsA_thick fft:0.003:8:0.05: failed.
nsB_thin fft:0.002:2:0.05: ok; worst error 0.062764177, unknowns 10825.5, warm seconds 2.265407, half-step field gap 0.019608456.
nsB_thin fft:0.002:4:0.05: failed.
The larger decoder alone does not establish the goal; stronger inverse fitting and the already implemented enrichment policy are the last cost/policy combinations before the final full repeated sweep.

Final validation overhead correction: cache only untimed field rendering for complete byte-identical output states within a fixed configuration. Every solve and every saved state is recomputed and timed, and every relative error is recalculated; no main trajectory or approximate comparison is reused. Full serialized-byte equality is required in addition to a digest. Independent half-step/tight-Poisson fields remain freshly rendered. Identity/mutation/unsupported-object fixtures pass on CPU without JAX. Per-output hashes and reuse flags are retained and checked. This saves allocation time for repeated deterministic scoring and changes no reported main-solve cost or accuracy.

Closing-report precision: the displayed error/count/time triple uses the median-time invocation. Conservative qualification still requires the largest error over every warm invocation to pass. All retained Round 2 pilots so far have one warm invocation, so their displayed values are unchanged; the distinction is enforced before the five-warm final run. Training revision reporting now follows both inverse-teacher and continuation ancestry. Full per-setting wall elapsed and untimed scoring diagnostics are added outside the main solver timer for allocation accounting; section timers remain host timers, not GPU-kernel attribution.

The existing properly trained low-polynomial complement is already measured in Round 1 (ns2base2/base5/base9), including the withdrawn thin-case apparent gain that failed half/quarter steps. The final fused-cost comparison will retain the strongest proper bilinear complement as an additional existing trained family, not repeat the failed post-hoc masking experiment. It uses its matched trained POD and keeps mandatory half plus quarter-step field gates. The new fused Jacobian/Gram path passes the wrapped local algebra check in out/r2_trained_base_fused_check.json. No new decoder architecture or training data is introduced.

POD control identity now uses the actual trained basis, polynomial block and coordinate count rather than a checkpoint label. Encoder-only aliases have identical POD and therefore share their qualifying control frontier. This prevents excluding an equivalent faster or smaller linear control merely because its unused encoder differs.

The cost calibration was stopped by its verified owned numeric id after larger-step and loose-Poisson evidence was retained, reserving the final repeated comparison budget. Its complete source plan is in out/superseded_ns2r2cost.json. Unfinished medium/tight tolerance stages are explicitly unmeasured, not failed. The level-six cubic closure and the last inverse/enrichment calibration both completed. No further exploratory models or operators will be introduced; the remaining GPU work is the complete same-allocation repeated comparison.

Online reconstruction now uses fixed-size decoder-value batches, combining FFT leaf levels before rendering and using the same fixed signature in native coefficient recovery. The trained function and per-leaf values are preserved; this avoids recompiling value-only rendering for every slightly changed active-leaf count. A cost-pilot repeat grew its step-kernel cache. That raw time remains included, with kernel growth reported; the old internal no-growth assertion is replaced by a diagnostic rather than dropping an invocation. Warm means a fresh rerun with the persistent cache after the first cold solve; all online work, including any new-shape compilation, is counted. No timing is selected or removed based on that event.

The final recipe is frozen in r2_final_recipe.json; out/r2_final_plan.json generates its counts. Full threshold sweeps use the selected stable step multipliers, while previously unstable aggressive multipliers receive matched anchor checks. This finite final comparison replaces the unsubmitted expanded draft so that all committed settings can finish inside the remaining allocation budget. No exploratory allocation remains running.

Compiled operators are now retained across thresholds and step multipliers within each case/leaf-family child process. Every run reconstructs its initial field, tree and coordinates, and resets the streamfunction guess to zero; no solution or geometric setup is inherited. A wrapped local reset fixture compares cached versus fresh FFT and native runs after changing the threshold (out/r2_cache_reset_check.json). The first preparatory invocation at a setting can inherit compiled operators from earlier settings or validation; all five following warm invocations still include every online operation and any new-shape compilation. This code reuse changes neither trajectories nor the timer boundary. Independent validation reuses code only, never an initial state or iterative guess.

The legacy quarter_check key now records the actual resolved reference multiplier: at most 0.25 of the nominal FFT step for every trained polynomial complement and every aggressive FFT candidate. This prevents accepting a large-step point merely because another still-large relative quarter step shares its error cancellation. The half-step trajectory remains independently required. Native candidates also receive a tight independent Poisson trajectory.

The closing summary now makes the leaf-policy limits explicit from each retained model's actual basis-level dictionary and the FFT sampling guard. The original FFT decoder's finest polynomial cells are structurally excluded from reduced fitting; fine training cannot by itself change that guard. Native quadrature removes that restriction, but the compact cubic model still has only its recorded training levels, and its mesh indicator is cubic. Fine-trained higher-output-order native enrichment pilots are the measured route that can both select deeper reduced cells and avoid cubic refinement. Their full failures and costs remain visible. This distinguishes a policy/mesh restriction from an assertion that every thin-layer patch is intrinsically unlearnable. The final comparison code is unchanged.

Reporting metadata correction: the generic driver has a grid argument even on native rows, where it is unused. Summary headers now label that argument by backend and name the actual native Poisson residual target; selected native records report no FFT grid. This corrects a generic header, not an operator or timing. Ratio definitions also explicitly distinguish the smallest qualifying control state from the fastest qualifying control invocation.

## Thin-case linear-control qualification closure

The full native threshold sweep has exposed a missing qualified thin-case POD control: the promising POD threshold reaches the error ceiling but fails both independent field gaps; the next intermediate threshold also misses the error ceiling. The main sweep remains unchanged. A narrow additional allocation now tests tighter main Poisson targets at that same promising threshold. Its half-step and tight-Poisson checks previously agreed closely with one another, motivating this precision check rather than treating the raw error alone as a qualified control.

The predeclared closure recipe is r2_pod_closure_recipe.json. It also reruns the fixed trained point, a previously qualified degree-seven polynomial point, the equal-error compact spectral point, and the released fine point in that allocation. It introduces no model, data, operator or relaxed gate. If used in the closing table, this is a separate nsB native comparison panel: all its times are compared only with that allocation's controls, while the original complete threshold sweeps remain reported in full. The additional reservation is bounded so that even the main allocation's entire reserved duration plus this closure remains below the incremental GPU budget.

The short-report generator now supports a separately identified control-qualification panel. It asserts that every displayed cell and every count/time control denominator belongs to that panel's allocation. The main full sweeps remain a separate result. CPU source comparison confirms identical syntax trees for every executed numerical module between the full-sweep and closure revisions (out/r2_panel_source_check.json); only comments/reporting and the predeclared control parameters differ. This is a control-accuracy closure, not a new learned candidate or a cross-job timing correction.

Source-audit correction: expanding the cross-revision audit from owned modules to imported project dependencies found a package-import change that adds an x64 guard. The earlier broad statement that every executed module had an identical syntax tree was too broad. All numerical operator modules do match; the exact additional import guard is checked explicitly and is idempotent because both batch scripts already enable x64 before Python starts and both result metadata assert float64/highest precision. The source-check JSON records this exception. No operator, reference or decoder weights changed, and no outside file was edited by this session.


Final verification (generated from retained JSON): {"owned_jobs_verified": 51, "eligible_timing_rows": 1062, "main_settings": 284, "control_settings": 6, "report_words": 497, "round2_gpu_hours": 28.886925171944444, "total_gpu_hours": 39.497361235}. Both completed staging directories were independently checksummed and removed; shared training data/models remain. The complete-sweep scientific figure was visually inspected after fixing the legend/caption overlap. The strict fine and original coarse learned-leaf verdicts remain negative.

<!-- generated-final-round2 -->

## Final repeated comparison

# Trained vorticity leaves: final Round 2 verdict

The strict learned-leaf goal is not met.

Periodic double-shear Navier–Stokes results. Every row shares one uncontended A100 allocation; each setting has one preparatory and five warm solves. Each error/count/time triple belongs to the median-time invocation.

FFT and native versions evolve vorticity. Native uses local DG fluxes and warm-started, two-level-preconditioned tree Poisson solves. Released polynomial retains weak compressibility. Decoders and equal-size POD bases use independent training flows.

| Case/coupling/job | Trained | Polynomial | POD | Uniform spectral | Released |
|---|---:|---:|---:|---:|---:|
| nsA_thick fft (7942828) | 0.25013/1751.75/1.1991 | P3: 0.36988/2784/0.45706 | 0.29953/2268.5/0.56212 | 0.33411/2304/0.033565 | 0.40572/16472.63/15.15 |
| nsA_thick tree (7942828) | 0.33144/2596.667/11.806 | P3: 0.3851/2696/2.2674 | 0.33036/4176/24.059 | 0.33411/2304/0.033565 | 0.40572/16472.63/15.15 |
| nsB_thin fft (7942828) | 0.16834/19466.5/1.964 | P3: 2.4161/9744/0.84158 | 2.2616/10880/0.98002 | 2.3482/5041/0.10152 | 2.4749/35147.7/42.644 |
| nsB_thin tree (7942828) | 1.6175/11420.67/53.84 | P7: 2.066/11520/17.145 | unqualified | 2.3482/5041/0.10152 | 2.4749/35147.7/42.644 |
| nsB_thin tree check (7946088) | 1.6175/11420.67/54.607 | P7: 2.1003/11520/32.649 | 2.2082/12843.33/83.722 | 2.3482/5041/0.11229 | 2.4749/35147.7/44.223 |

Cells contain error (%), unknowns, seconds. Frozen ceilings: 0.405722%, 2.47492% (A/B). New-method rows pass half-step field checks; native rows pass tight Poisson checks; polynomial corrections pass resolved small-step references. Full sweeps, failures, repeats, auxiliary storage and models appear in SUMMARY.md.

Fastest qualified sweep points are shown; smallest spectral states are 1089, 5041 (A/B).
The separate thin native check repeats preselected comparators and tightens POD Poisson precision; no wall-time comparisons cross allocations.
Ratios below use smallest qualified control states and fastest qualified control times within each panel:
nsA_thick fft: 0.629× unknowns / 2.62× time versus polynomial; 0.79× unknowns / 2.13× time versus POD.
nsA_thick tree: 0.963× unknowns / 5.21× time versus polynomial; 0.622× unknowns / 0.491× time versus POD.
nsB_thin fft: 2.06× unknowns / 2.33× time versus polynomial; 2.34× unknowns / 2× time versus POD.
nsB_thin tree: 0.991× unknowns / 3.14× time versus polynomial; no qualified POD.
nsB_thin tree check: 0.991× unknowns / 1.67× time versus polynomial; 0.889× unknowns / 0.652× time versus POD.
Original coarse-ceiling sweeps: no shared-decoder win.

Tree versus spectral, within native panels:
nsA_thick: fastest native costs 67.6× spectral time; smallest native uses 2.38× smallest spectral state.
nsB_thin: fastest native costs 169× spectral time; smallest native uses 2.27× smallest spectral state.
nsB_thin check: fastest native costs 291× spectral time; smallest native uses 2.27× smallest spectral state.

GPU use: 28.8869 additional / 39.4974 total hours, including training/failures/local checks. Sources `faf2fd899` / `d0c16ee8d`; training `8d81748d2`, `ae5607e89`, `b8695588a`, `d9584953e`. Sealed cases and nonperiodic generalization remain untested.

Glossary: a leaf is an active square cell; vorticity measures rotation; streamfunction derivatives give velocity. Decoder is a trained nonlinear map; POD is a linear fitted basis. DG joins cells through face fluxes; Poisson recovers streamfunction; preconditioning accelerates its iterative solve. FFT transforms Fourier modes; spectral evolves them directly. P3/P7 mean cubic/seventh-degree polynomials. Weak compressibility allows density changes. Error is maximum relative output velocity error. Unknowns are time-weighted evolving coordinates, excluding weights and auxiliary work arrays. Warm time includes all online work.
