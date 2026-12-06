# Dense-time test of the rule span on the harder Navier-Stokes family — registered 2026-12-05 before any run

User request (2026-12-05): "start on the harder Navier-Stokes", continuing autonomously. Lane
`exp/2026-12-05-hard-dense-bank`, branched from `exp/2026-12-05-unified-consolidated` @ 6bf8753ad, checked out in
the existing worktree `worktrees/2026-12-04-unified-hard-wide-tests` (sparse: this experiment folder only) because the
disk could not hold a new checkout. Cluster namespace `hard-dense-20261205`. Development cases only.

## Background

`reports/2026-12-04-harder-ns-wide-tests.md`: the rule span stays at 2.0-3.0x the frozen head (paired median) on the
harder family; at the six output times the bank holds approximations 2.9-5.5x better than the span solution; the
excess error is present at the first output time (t = 0.04). The POD bank `bank128_s0b` is built from the 128
training trajectories at the six output times only, while the frozen heads were trained on bank coefficients at 21
times (every 0.01).

## Hypothesis

States between the output times, in particular in the first interval, are poorly represented by the 6-frame bank;
the span is driven through them and leaves its best fit, and the head is protected because it was trained on them.

## Job A (diagnosis) — mode `diag`

Regenerate the 64 development cases (seed 2026111112) with output every 0.01 (21 frames) at 192^3 and dt 2.5e-4
(the reference settings), truncated to 64^3. At all 21 frames, for ranks 96 and 128 of the existing bank: the best
fit (centred projection), the frozen head (frozen settings) and the item-4 rule span (old tests, registered fallback,
compression 1e-6) at 20 and 40 steps x 3 sweeps.

Controls: the regenerated frames at the six output times reproduce the stored references (relative gap < 1e-8);
head and span errors at the six output times reproduce the 2026-12-04 runs (`w2-hard-wide-r*`, `w3-*`) to 1e-6.

Reading: the hypothesis is **supported** if the median best-fit error at some intermediate time (t = 0.01, 0.02,
0.03) exceeds that at t = 0.04 by more than a factor 2 for either rank; **not supported** otherwise.

## Job B (the fix) — mode `bank`

Regenerate the 128 training trajectories (seed 2026111111) with 21 frames; POD of rank 128 from all 21 centred
frames at 64^3 (Gram blocks of 96, as the original). Control: a 6-frame POD of the same regenerated trajectories
reproduces the stored bank (smallest cosine of principal angles >= 0.999 for both prefixes; eigenvalues to 1e-6).
Then, for ranks 96 and 128 of the dense bank: best fit at 21 frames, the rule span (old tests, fallback, compression
1e-6) at 20 and 40 steps x 3 sweeps, errors at all 21 frames, and warm-call timing against the frozen head (8 timing
cases, interleaved).

Job B runs regardless of job A's reading: it tests the fix directly.

## Bar (as item 4 and HARD-WIDE-PROTOCOL.md)

Per rank, development, dense-bank rule span against the frozen head, errors as the benchmark (largest over the five
evolved output times): paired median ratio <= 1.10, largest-error ratio <= 1.10, warm-call time ratio <= 1.5. A
held-out run on a new seed follows only if both ranks pass, with the setting frozen first. Errors at intermediate
times are reported but not part of the bar.

## Smoke

One job in mode `bank` with 2 development and 4 training cases, rank 96, one setting: code path only, no reading.

## Amendment 1 (2026-12-05, after the first smoke, before any real run)

The first smoke (job 7911187) failed when the dense POD of only 4 training cases had fewer modes than rank 96. The
driver now uses the available width in the smoke and asserts the full width otherwise. No numbers are read from the
smoke. Job A is submitted now (its code path ran completely in the smoke); job B after a second smoke (`d0b`).

## Amendment 2 (2026-12-05, after jobs A and B, before any held-out run)

Results so far (development, `reports/2026-12-05-harder-ns-dense-bank.md`): job A supports the hypothesis (best fit
between output times 10.7x / 19.2x worse than at t = 0.04). Job B misses the registered bar at the output times
(dense span at 40 steps: median 1.16 / 1.14, largest 1.37 / 1.32, time 1.74 / 1.25 against the frozen head), so by
the original rule no held-out run follows for that bar.

A measure introduced after job A (therefore not part of the original registration): the error over all 21 times at
every 0.01. On development, the dense-bank span at 40 steps has paired median ratio 0.25 / 0.18 to the frozen head on
that measure, and lower largest errors. Because this measure was chosen after seeing data, it is confirmed here on a
held-out cohort before any claim is made.

**Job C (held-out), mode `fresh`.** New seed 2026120501, 64 cases, checked against every known cohort of the family
(seeds 2026111101, 2026111102, 2026111111, 2026111112, 2026111113 [parameters only], 2026111131, 2026111141,
2026111151; 512 cases each). The dense bank is rebuilt from the training cohort exactly as in job B and must match
job B's eigenvalues to 1e-8; it is saved for later use (tracked by SHA256, not committed). Frozen setting:
dense-bank span at 40 steps x 3 sweeps, ranks 96 and 128; the frozen head; the old-bank rule span at 20 steps as a
reference; best fits of both banks.

Criteria, fixed now, per rank:
- **primary (all times):** paired median ratio of span to head error, each the largest over the 20 times after t = 0,
  <= 1.0; and largest-error ratio over the cohort <= 1.0;
- **secondary (output times, the benchmark measure):** the same two ratios over the five evolved output times,
  reported with the time ratio; no threshold.
The claim "the 21-frame span is more accurate than the paper's head over the whole trajectory on this family" is made
only if the primary criteria hold for both ranks. The comparator remains the paper's frozen head, trained on the
6-frame bank; a head retrained on the 21-frame bank is not tested.

Smoke `d0c` (2 cases, 4 training cases) checks the new code path; no reading.
