# B13: equal-accuracy comparison with reduced-model solvers

Registered 2026-12-01 before any B13 job. User request: push the reduced-model baselines to the same accuracy as ours and compare solve times there.

## Design

1. **Ours across the whole accuracy range.** The adaptive solver is run at loose tolerances as well as tight ones, so its error-against-time curve spans roughly 30% down to 0.1%. This allows a comparison at each baseline's own accuracy level.
2. **Baselines pushed toward 1%.** A second appended training-only cohort (384 cases, 11 times each) raises the training set to about 5,400 snapshots. POD is run with up to 4,096 modes; the autoencoder and the coordinate network get larger latents and longer training.
3. **Grid-solver check.** The finite-difference grid solve that POD and the autoencoder project onto is run on its own, to record the error floor it imposes.
4. Everything is a real solve from the initial field, warm-timed, scored against the frozen benchmark v1 references on the development cases. The sealed test cohort is not read.

## Reading rule (fixed before running)

Methods are compared at equal error by reading solve time off each method's error-against-time envelope. A method that never reaches a given error has no time at that error; that is reported as "not reached", not extrapolated.

## Compute

Inside the B12 ceiling of 153468 allocated GPU-seconds (cumulative use at registration 102736).
