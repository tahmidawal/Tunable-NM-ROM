## How to read this, and what it does not show

**Attempt 1 (no network derivatives; `nsolve.py`) failed.** The decoder's nodal values were treated as a polynomial interpolant on
the leaf's Gauss grid and differentiated with the existing sum-factorised DG operators. It is the cheapest right-hand side of all
and it is correct on the smooth control case, but on any case with a front almost all of the nodal right-hand side lies outside
the tangent space (table), the error grows, and more nodes make it unstable at the same step instead of more accurate. A front a
few percent of the leaf wide is not a polynomial at any affordable degree, so its interpolant's derivative and its face jumps are
noise, and the high-degree operator's stiffness does come through the projection. The claim "stability is governed by the
projected latent dynamics, not by the interpolant's degree" did not hold here. Exact (autodiff) derivatives at 16 x 16 nodes do
work; that is why the stage 1 scheme was kept.

**Attempt 2 (cheaper J, single precision).** The tangent was already assembled from one reverse pass per node contracted with the
per-leaf hypernetwork Jacobian; the gradient in xi comes out of the same pass. Single-precision network evaluation with
double-precision state and solves leaves the errors unchanged. No further saving was found without touching the Laplacian.

**Attempt 3 (mixed leaves; `msolve.py`) is what changed the cost.** A leaf is a degree-3 polynomial leaf until the patch tree's own
sensor (size of its highest-degree shell) exceeds a tolerance, then its field is fitted by the decoder; it goes back when a
degree-3 polynomial can hold its nodal field again. Both kinds of leaf feed the same strong-form face/volume formula, so
polynomial leaves cost no network evaluation. Only a handful of leaves are decoder leaves at any time (table 3). This also removes
the stage 1 failure "front enters a flat decoder leaf": a leaf is never a decoder leaf while it is flat.

**Fairness notes.**
- The polynomial tree was run in double (its own script) and in single precision (`poly_single.py`, same classes, JAX x64 off,
  `release/` not edited). Decoder "single" rows are single only inside the network; a fully single decoder solve was not run.
- Two polynomial references are given: adaptive (its normal mode) and fixed uniform. The mixed decoder tree is fixed and uniform.
- Warm seconds for the mixed tree include the initial fit and every switch (render, encoder, short fit). Cold (compile) times are
  much larger for the decoder solver and are in the JSON, not in the tables.
- Switching uses two tolerances, a dwell of four checks and a check every five steps; one alternative tolerance was run, nothing
  was tuned beyond that. Failures of the mixed runs are in table 3 as they came out.
- Still a fixed uniform tree at levels 3 and 4 only, same viscosity, same three families as training.

**Case C at level 3 (table 4).** The decoder manifold contains a point within the stage 0 floor of the reference at every output,
and the solver's field is far from that point by about its whole error: the loss is in the time evolution (discretisation by
tangent-space projection), not in what the decoder can represent. Restarting on the best fit shows where: most of it is made in
one output interval; the right-hand side is mostly inside the tangent space, so it is not a gross lack of directions either.

**Reproduce.** `run_stage1b.py CASE LEVEL NQ DT solver=nodal|strong mixed=0|1 ...`; batches `sweep6.sh` (attempt 1), `sweep7.sh`
(mixed), `sweep8.sh` (polynomial tree in single precision); `case_c.py CASE`; polynomial fixed uniform tree by
`scripts/run_burgers.py --adapt 0 --plan "3:1e-2:4;3:1e-2:5;3:1e-2:6;3:1e-2:7;2:1e-2:6;5:1e-2:5"`; then `report1b.py`.
