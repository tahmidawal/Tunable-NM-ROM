# Wide tests for the rule span on the harder Navier-Stokes family — registered 2026-12-04 before any run

User request (2026-12-04): find one architecture for every problem of the JCP paper. The span with the
test rule covers all of them except the harder NS family (item 4 of CONFIRM-PROTOCOL.md: rule span
2.00x / 2.81x the frozen head in median at ranks 96 / 128, development only). Lane
`exp/2026-12-04-unified-hard-wide-tests`, branched from `exp/2026-12-03-unified-confirm` @ 9f00b1485
(the lane that holds the item-4 code). Cluster namespace `unified-hard-wide-20261204`.

## Hypothesis

The benchmark's test enumeration stops at $|k_i|\le\lceil n/3\rceil-1$ (21 at $64^3$); the per-mesh POD
bank is stored with content up to $|k_i|<n/2$ (31). The 30-35% of the least-seen bank function that the
"complete" test space misses lies at wavenumbers 22-31, and the rule span's remaining gap to the head
comes from that unseen part.

## Step 1 — diagnosis (no solve)

For ranks 96 and 128 at $64^3$: the seen fraction of every bank column in the benchmark test cube
(control: must reproduce 0.69976 / 0.64983 of item 4) and in the cube extended to $|k_i|\le31$, with
the same half-space, polarisations, cosine/sine rows and ordering by $|k|^2$; the energy of the
least-seen column per shell of $\max_i|k_i|$. If the extended cube does not see at least 98% of every
column, the hypothesis is wrong as stated and step 2 uses the registered fallback (98% of what the
extended cube sees) and says so.

## Step 2 — the rule span on the wide tests (development only)

Same cohort (`genB_dev`, seed 2026111112, 64 cases; sealed test cohort 2026111113 asserted unused), same
frozen bank, heads and frozen arms as item 4. Only the test space changes: unchanged 98% rule on the
extended cube, unweighted residual, importance-weighted truncation at 1e-6, the benchmark's fixed damped
Gauss-Newton sweeps at steps {10, 20, 40} x sweeps {3, 6}. The quadratic tensor is built alias-free on a
zero-padded mesh as before. Because the test count is larger, the compression is computed in chunks
(Gram + eigendecomposition, re-orthonormalisation, exact SVD of the small projected matrix) instead of
one SVD of the full block matrix.

Controls that must hold before any wide-test number is read:
- the item-4 rule span (old tests) rebuilt through the new operator builder and the chunked compression
  reproduces item 4: compressed rows 437 (rank 96) / 553 (rank 128) and the errors of `rule_s20_i3` and
  `rule_s40_i3` of runs `c4-hard-dev-r96` / `c4b-hard-dev-r128` to 1e-6 relative;
- `head_frozen` and `span_frozen` reproduce those runs;
- operator validation (dense tests on the padded mesh) below 1e-9, including the highest test.

## Bar (as item 4)

Per rank, on development, against the frozen head: paired median error ratio <= 1.10, ratio of the
largest errors <= 1.10, warm full-call time ratio <= 1.5, for one (steps, sweeps) setting whose error
changes by less than 1% of itself when the sweeps are doubled. A held-out run on a new seed follows only
if both ranks pass, with the setting frozen first. If the bar is missed the result is reported as the
control experiment for the paper's stated limit, with the head kept for this family.

## Not in this protocol

A band-limited or retrained bank (fixes b and c of the plan). They are considered only after step 2.

## Amendment 1 (2026-12-04, after step 2, before run w3)

Step 2 result: every control reproduces item 4 (rows 437 / 553; errors to 1e-8 relative), the wide rule
is met outright (M = 455944 / 469036, no fallback), and the wide-test span is NOT better than the
old-test span (paired median ratio to the head 2.15 against 2.00 at rank 96; 2.97 against 2.81 at
rank 128). The hypothesis as registered is not supported.

One confound remains before that conclusion is final: the importance-weighted truncation at 1e-6 keeps
443 / 560 rows, almost the same as with the old tests, so it may be discarding what the new tests add.
Run w3 (development, same cohort, no bar attached, diagnostic):
- wide-test span at truncation tolerances 1e-6, 1e-8 and 1e-10, steps {20, 40} x sweeps {3, 6};
- the projection floor of the span (best fit of each reference frame in the centred bank), to see how
  much of the span's error is drift;
- the ratio of the smallest to the largest singular value of the tested coefficient Jacobian at the
  initial state (8 cases), for the old-test and each wide-test compression.

## Amendment 2 (2026-12-04, after w3, before run w4)

w3 result: the truncation is not a confound (tolerances 1e-8 and 1e-10 keep the same rows and give the
same errors as 1e-6 to within 3% of the error); the span's best fit is 3 to 5.5 times below its error
(paired medians), so the bank is not the limit; the smallest-to-largest singular value ratio at the
initial state is 0.46 / 0.38 with the old tests and 0.79 / 0.77 with the wide tests, so visibility by
this measure is not the limit either. The span's error appears by the first output frame (t = 0.04) and
is then flat.

Run w4 (development, diagnostic, no bar): for the frozen head, the item-4 rule span at 20, 40 and 80
steps, and the best fit, at each output frame: error, centroid displacement from the reference,
error after centroid alignment, in-bank drift and out-of-bank part. Question: is the early error a
position (frame) offset or a change of shape inside the bank?

## Amendment 3 (2026-12-04, after w4, before run w5)

w4 result: the span's early error is a change of shape inside the bank (in-bank drift 0.35% / 0.32% of
||u0|| at t = 0.04 for ranks 96 / 128, against 0.01% / 0.004% for the best fit), not a position offset
(centroid displacement about 1e-4 of the domain; aligned error equals the error), and it is not reduced
by 40 or 80 steps.

Context found in the benchmark lane (`worktrees/2026-11-11-ns3d-hard/experiments/ns3d-hard/results/
fomdevB2/fom.json`, same cohort, reference 192^3): the pseudo-spectral solver on the 64^3 mesh has a
median error of 1.10% (largest 3.3%) and on 96^3 0.10% (0.59%). The reduced equations of the span are
the Navier-Stokes equations restricted to the 64^3 Fourier content, so the span may be limited by what
that mesh resolves, a limit no test space removes.

Run w5 (development, diagnostic, no bar): the rule span of rank 96 on the 96^3 mesh (per-mesh bank
G_96, tests up to wavenumber 31, the benchmark cap at this mesh; registered fallback if 98% is
unreachable), against the frozen 96^3 head and span, with the projection floor and visibility. If the
span's error falls towards its floor at 96^3, the mesh explanation is supported.
