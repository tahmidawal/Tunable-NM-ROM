# Trained nonlinear patches: the tree as a nonlinear reduced-order model

**Start with [SUMMARY.md](SUMMARY.md)** (generated; every table, every failure, the limits).

A leaf of the tree can carry, instead of a polynomial, the output of **one trained decoder network shared by every leaf at
every level**: leaf field = offset + scale x g(z, position in the leaf), with 8 latent numbers z per leaf. Nothing about the
shape of a front is built in; the decoder was trained on leaf-sized patches cut from solved training cases. The solver moves
each leaf's numbers by projecting the equation onto the directions the decoder can change (a 10 x 10 solve per leaf, no
global system), and a leaf stays polynomial while its field is smooth ("mixed" tree).

Status: research code for 2D Burgers. Two versions:

- **Fixed tree** (this folder; stages 0 to 1c in `SUMMARY.md`): the trained decoder represents held-out solutions with leaves 4-8 times
  larger, solves stably, and transfers to a four-times-smaller viscosity without retraining. It does not beat the polynomial tree on
  solve time (a tie at viscosity 0.001, 2-5 times slower at 0.00025).
- **Adaptive tree** (`adaptive/`, in progress; first results in [adaptive/RESULTS_B.md](adaptive/RESULTS_B.md)): decoder and polynomial
  leaves of any size on a 2:1-balanced quadtree that splits and merges during the solve. When the polynomial on a leaf struggles the
  leaf first switches to the decoder at the same size, and splits only if the decoder struggles too. Transfers conserve the integral;
  fluxes across size jumps, exact reproduction of the fixed-tree solver on a uniform tree and split-then-merge are tested
  (`adaptive/tests.py`, `adaptive/out/tests.json`). First solves: 2-4 times fewer unknowns and a smallest leaf of 1/8 to 1/32 where the
  polynomial tree needs 1/64 to 1/128, but 2-7 times slower than the adaptive polynomial tree at equal error on the same GPU. Work on
  the cost per step is ongoing; files under `adaptive/` may change.

## What is here

| File | What it is |
|---|---|
| `model.py`, `train.py`, `build_data.py` | the decoder (a hypernetwork conditioning a coordinate network), its training, and patch extraction |
| `out/model_k8.pkl` | the trained decoder used for every solver result (8 latents) |
| `evaluate.py`, `baselines.py`, `control_front.py`, `report.py` | stage 0: representation against polynomials, a linear learned basis, and a hand-made front patch (control only) |
| `msolve.py`, `nsolve.py`, `dsolve.py`, `run_stage1.py`, `run_stage1b.py` | the solvers: decoder leaves, mixed polynomial/decoder leaves, and a failed variant without network derivatives |
| `lownu0.py`, `ridge.py`, `case_c.py`, `anatomy*.py` | the low-viscosity test and the diagnosis of the ridge case |
| `summary.py`, `report1.py`, `report1b.py` | generate the Markdown reports from `out/*.json` |
| `RESULTS*.md`, `NOTES*.md`, `out/**/*.json` | stage reports, notes, and the raw results behind every number |

## Run

From this folder, with the repository root providing `atree/` and `bench/`:

    export ATREE_REFS=/path/to/refs          # made by scripts/make_all_references.py (needs refs/burgers2d and refs/burgers2d_hard)
    python run_stage1b.py devB 3 16 0.0025 solver=strong mixed=1 tag=check repeats=2      # mixed tree, pulse case, about a minute on a GPU
    python summary.py                                                                    # regenerate SUMMARY.md from out/

What cannot be reproduced from the repository alone: **training**. It used reference solutions of 504 training cases
(seeded random initial fields of the same three families) that live in the study's archive, not here; `ATREE_TRAIN` points
`build_data.py` at them. The trained weights are included so every solver and representation result on the development
cases can be re-run. The sealed test cohort was never opened.
