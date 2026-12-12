You are an independent code reviewer for a numerical-analysis experiment. DO NOT EDIT ANY FILE. Read only. Report findings as text.

Repository root: /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-11-convergence-complexity
Lane under review: experiments/conv-complexity/ (read DESIGN.md first; it is the pre-registration and governs).

Context. A reduced-order model (span of a trained "bank" of functions, R' coefficients, off-mesh quadrature for the
nonlinear term) for viscous Burgers 2D/3D. This lane measures (a) the observed time order of the reduced solutions by
self-convergence over a halving ladder of time steps, (b) solver-tolerance contamination, (c) quadrature convergence,
(d) error against second-order references (E0), and collects archived data for full-order convergence/cost fits.
The 3D driver experiments/jcp-combined/c3run.py and the 2D helpers experiments/jcp-combined/c2common.py, t2core.py,
score.py are older, already-audited code used UNCHANGED; read them only as needed to check that the new code uses
them correctly.

Files to review (new code):
  experiments/conv-complexity/c2order.py          2D cluster driver (new)
  experiments/conv-complexity/selfconv.py         offline Cauchy distances (new)
  experiments/conv-complexity/collect_sources.py  extraction of archived data (new)
  experiments/conv-complexity/cluster/stage.py    staging (adapted from experiments/jcp-combined/cluster/stage.py)
  experiments/conv-complexity/cluster/submit.sh, collect.sh (derived from jcp-combined's)
  experiments/conv-complexity/configs/*.json      job configs (compare with experiments/jcp-combined/configs/c2grid.json, c3grid.json)

Check in particular, with file:line references:
 1. c2order.py: run plan and keys (uniqueness; role/rule mapping into c2common.Setting(rules=...) and Setting.call);
    G1a gate correctness (index of the LSPG-BE dt0 prod run; vendor subsampling); the W_<setting>.npz schema must be
    readable by experiments/jcp-combined/score.py score2d unchanged (keys, run strings, result.json fields it reads:
    config.settings, setup[name].Rp, cohorts[coh].physical/physical_sha256, checkpoint_sha256, rows with setting/run/
    cohort/case/e_*_per_time/verified); anything that would make `score.py --check` fail or pass vacuously.
 2. selfconv.py: halving-pair logic; the distance metric and normaliser must match score.py's conventions (2D n0 =
    ||initial(256)||; 3D interior 63^3); 3D key parsing for 'fs|scheme|dt|K' and 'ad|form|scheme|dt|level' specs and
    the 'vendor' key; case alignment between ladder members; solver tight/tighter pairing; quadrature ordering by m.
    Any bug that would bias an observed order.
 3. Configs: do the 3D c3f*.json configs make c3run.py run exactly the intended specs (look at grid_specs, the G-FS1
    block, both timing panels — will any panel get an empty subject list or crash with dt_factors [1,0.5,0.25,0.125],
    fs_schemes ['CN'], Ks [1], gal_factors [], anchor_factors []?). Do the 2D configs reproduce c2grid's settings/rules?
 4. stage.py: provenance (git blob equals checkout), reference file checks, that the staged tree runs the driver from
    the right directory with the right config path, the sbatch GPU preflight (must exit non-zero if not GPU), and the
    staged-import check.
 5. collect_sources.py: correct parsing of every source JSON key format; silent drops; the 3D reproduction-control
    handling (keys appended as '<dt>|repro').
 6. DESIGN.md: is any fitting rule ill-posed or likely to give a misleading order (e.g. total error minus floor,
    solver-limited pairs, too few points)? Is the statement that fitting e vs h for the model gives p ~ 0 "by
    construction" correct given how the model uses the mesh (check c2common/t2core: what does the mesh L enter)?

Output format: a numbered list of findings, each with severity (blocker / important / minor), file:line, what is wrong,
a concrete failure scenario, and a suggested fix. Then a short list of things you checked and found correct. Be
concrete; do not pad. If something cannot be verified from the code, say so.
