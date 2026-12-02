# Code of the earlier methods (record only)

These files are copied unchanged from the study that preceded this repository. They produced the numbers in
`results/study/earlier_methods_2d.json`. They are kept so co-authors can read exactly what was run; they import
helper modules of the study repository and are **not runnable from here**.

- `adaptive_tree.py`, `adaptive_tree_solve.py`, `patch_tree.py`: the earlier adaptive tree with *overlapping,
  stacked* patches (smooth windows, parents kept, implicit time stepping with a dense factorization). Its mass
  matrix is badly conditioned (about 29% of its eigenvalues were below 1e-6 of the largest on a typical tree),
  so it needs a direct solve whose cost grows with the cube of the unknowns. That is why this repository uses
  non-overlapping patches instead.
- `rom_baselines.py`, `rom_solve.py`: POD + LSPG, a shallow autoencoder NM-ROM + LSPG, and a CROM-style
  coordinate-network solver, each run as a real time-stepping solver from the initial field. Own
  implementations, no hyper-reduction, trained on up to 5,424 snapshots from 504 solved cases.
