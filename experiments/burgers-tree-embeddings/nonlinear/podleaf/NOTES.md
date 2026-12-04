# POD leaves in the adaptive tree: working notes

Question (a referee's): does the nonlinearity of the trained decoder matter, or would a linear local basis (POD) fitted on the same
leaf patches do as well?

## Design decisions

- **Leaf form** `u = a + s * Phi(xi; c) z`, as in the brief: the decoder's `g(z, xi; c)` replaced by a linear map. Stored numbers per
  leaf: k + 2, as for the decoder. One of them is redundant for a linear basis (s and the length of z describe the same thing), so a
  POD leaf with k modes has k + 1 degrees of freedom; the unknown counts in the tables charge k + 2 (what the solver stores). A run
  with k = 9 gives the "equal degrees of freedom" comparison with the k = 8 decoder (10 each).
- **Same data**: `nonlinear/data/train_L{3..6}.npy` without the 25 validation cases, normalised per leaf as `model.normalize`, weighted
  with the decoder's loss weight, closed under the two symmetries `train.py` used as augmentation. (`build_pod.py`)
- **Conditioning**: `per-level` = one basis per bin of the decoder's size input c (bin = level - 3 at viscosity 0.001); `pooled` = one
  basis for all levels, each level with the same total weight (as in the decoder's loss).
- **Continuous modes**: the solver needs the modes at its Gauss nodes, on faces and half faces, and their first and second derivatives.
  Modes are therefore tensor Legendre polynomials of degree 15 (the 16 Gauss nodes per axis integrate products of two modes exactly).
  POD is done on the Legendre coefficients of the leaves. Cost of that representation, measured in stage 0: none visible (per-level
  pixel POD and the polynomial modes give the same errors to the digits shown; share of training-leaf variance outside degree 15 at
  level 3 is 2.9e-4, far below the POD truncation error).
- **Drop-in**: `podmodel.py` supplies `hyper`, `point`, `decode` (what `atsolve.py` calls on `smodel`) and `encode` (least-squares
  coefficients instead of the trained CNN encoder). `install()` loads `nonlinear/adaptive/atsolve.py` as a private module and swaps
  those names; `run_pod.py` then calls `run_adaptive.main()`. No file outside this folder is edited. Sensors, switching, transfers,
  fits (the same Levenberg-Marquardt code, which for a linear model converges at once), time step rule and scoring are the decoder's.
- **Precision**: POD leaves are evaluated in double precision (`f32=False`). Reason: the tangent matrix of a + s Phi z is singular by
  construction (the redundancy above); the solver's own relative damping (1e-10) handles that only if the right-hand side is consistent
  to round-off, which single-precision basis values would break. `check_pod.py` measures it: changing the damping by 1000x either way
  changes the field's rate by 3e-10 / 3e-7 (relative), and the rates along the redundant direction stay of order one.

## Log

- Stage 0 done on CPU (plus one 6-minute local GPU run for the decoder's reconstruction of training-distribution leaves).
- Local smoke solve, base setting, viscosity 0.001 (local GPU, not for tables): POD k = 8 gives 9.5% / 10.6% / 10.3% on pulse / ridge /
  two pulses where the decoder gave 0.77% / 0.95% / 0.77%; k = 24 gives 3.3% / 3.9% / 3.2%. Stable, no change to the time step rule needed.
  With the base setting POD leaves may not be split below 1/16 (`dsplit_max=4`), which suits the decoder; the sweep therefore also
  contains settings that let linear leaves refine to 1/64 or exist only at finer levels (`EXTRA` in `job.py`).
- Cluster jobs (A100 80 GB, one GPU each, through `cluster/run.py`): `pla8`, `pla16`, `pla24` (per-level POD, 21 settings x 4 cases each;
  50, 52 and 58 minutes), `plc` (viscosity 0.00025, k = 8 and 24, 4 settings x 3 front cases; 41 minutes), `plb` (pooled basis k = 8, 16, 24 and
  per-level k = 9 on 11 settings; 106 minutes). Total 347 GPU-minutes = 5.8 GPU-hours of the 6 allowed. Every job first reruns the decoder tree at two retained settings and the polynomial ladder as a timing
  check: errors identical to the retained runs, seconds within a few percent (table in SUMMARY.md). The decoder was not rerun for any other
  purpose; its rows in the tables are the retained `nonlinear/adaptive/out/cluster/adf1a` and `adf2a`.
- No instability: no POD run blew up at any k with the decoder's time-step rule; no fix was needed. The singular tangent matrix (redundant
  scale) is handled by the solver's existing damping in double precision (see above); nothing was changed for it.
- With the decoder's base setting POD leaves are stuck at width 1/16 with 5-10% error (they are not allowed to split further). Letting them
  split to 1/32 and 1/64 brings the error down to the polynomial tree's level at the polynomial tree's unknown counts: the tree ends up
  resolving the front with small leaves, as it does without any learned leaf.
- A local preview sweep (local GPU) was started while the cluster queue was long and stopped when the cluster jobs started; none of its
  numbers are used (they sit in the untracked `scratch/`).
- Module name: the report's solver part is `report_solve.py` (a `report1.py` exists one folder up and shadows that name on the path).
