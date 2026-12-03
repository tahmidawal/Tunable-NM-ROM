## How to read this, and what it does not show

**Method (trained, not hand-designed).** One decoder `g(z, xi; c)` is shared by every leaf at every level: a hypernetwork maps the
latent `z` and the leaf-size feature `c = log2(nu/h)` (scaled) to the first-layer weights of a coordinate network in the leaf
position `xi` and to scale/shift factors of its two hidden layers (`model.py`). The leaf field is `a + s * g(z, xi; c)`; a leaf
costs `k + 2` numbers. It is nonlinear in space: no linear basis plus correction. Encoders (one small convolutional network per
level) only supply the starting latent; the numbers reported as "fitted" come from a per-leaf Levenberg-Marquardt fit.

**Training.** Autoencoder on leaves of training cases only (b10 + b11 + b13 folders: 504 cases, all saved times; 5% of the cases
held aside for monitoring), all four levels in every step, x<->y and point-reflection symmetry of the equation as augmentation
(`build_data.py`, `train.py`). Training ran in single precision because double is about ten times slower on this GPU; every
reported error is computed in double precision. The sealed test cohort and the development cases were not read during training.

**Caveats, stated plainly.**
- This is representation only. Nothing here says a solver built on these leaves is stable, accurate in time, or fast.
- The tiling search cannot go coarser than level 3, so 64 leaves is the smallest count any row can show. Several decoder rows
  sit exactly at that minimum: the true requirement may be lower still (level 2 was not trained or tested).
- Unknown counts are not cost. A decoder leaf needs many more evaluation points than a polynomial leaf to see a front that is a
  few percent of its width, and each point is a network evaluation. Whether larger leaves buy wall time is a stage 1 question.
- The decoder converges under refinement more slowly than polynomials (see the floor table and the gap table): at very tight
  targets on the finest levels the polynomial is the cheaper leaf, which is what the per-leaf mix is for.
- Held-out here means unseen cases from the same three families and the same viscosity. Other viscosities and other families
  are untested.
- k = 8 was trained for twice as many steps as k = 4 and k = 16 (see the training table), so the comparison across k is not at
  equal training effort; k = 4 and k = 16 were evaluated on the held-out cases only.
- The hand-made front patch is a labelled control, not the method, and was fitted at levels 3-5 for cases B, C, D only.
- Rows marked (i*) and (iii*) let the polynomial degree vary per leaf; the present solver uses one degree, so (i) is the fair
  reference for it.

**Reproduce.** `build_data.py` (CPU, 3 min) -> `train.py K STEPS` -> `evaluate.py K` -> `baselines.py` (CPU) ->
`control_front.py` (CPU or GPU) -> `verify.py K` -> `report.py`. `data/` and `out/leaf_base.npz` are not committed (regenerable).
