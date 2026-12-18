# Brief: 4D Vlasov–Poisson example (2D in space, 2D in velocity), full study

- Worktree: `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-vlasov4d`
  (branch `exp/2026-12-17-vlasov4d`, forked from the Burgers convergence lane at `4dd136b97`)
- LANE = `vlasov4d` (write only in `experiments/vlasov4d/`; sync script already there)
- Cluster namespace NS = `/cluster/tufts/paralab/tawal01/vlasov4d/`; job-name prefix `v4_`

## Why

Coauthor Hari (2026-12-11 meeting) asked for a 4D example: "the empirical quadrature stuff will win out only in
terms of higher dimension ... look at the Vlasov–Poisson example ... it's not terribly complicated", a plasma
case where the extra dimensions are velocity. A toy version is acceptable to him, and he offered to check the setup.
The point to test: the full-order solver's cost grows with the 4D grid, the model's does not.

## Problem (default; justify any change in DESIGN.md)

Electrostatic Vlasov–Poisson, one species (electrons), fixed neutralising ion background, dimensionless units:
$$\partial_t f + v\cdot\nabla_x f - E\cdot\nabla_v f = 0,\qquad E=-\nabla_x\phi,\qquad -\Delta_x\phi = 1-\int f\,dv,$$
$x\in[0,L_x]\times[0,L_y]$ periodic, $v\in[-v_{\max},v_{\max}]^2$ truncated ($v_{\max}\approx 6$). Parametric
family: weak Landau damping $f_0 = (1+\alpha\cos(k_x x)+\alpha\cos(k_y y))\,e^{-|v|^2/2}/(2\pi)$ with parameters
($\alpha$, $k$, maybe thermal speed) drawn from a stated distribution; short horizon (before filamentation reaches
grid scale at the coarsest production grid; state the criterion). Optional second family: two-stream instability.

## Phases (each ends with a commit + sync)

1. **Full-order solver.** Strang-split semi-Lagrangian or Fourier pseudo-spectral (FFT shifts in x and v), JAX, GPU,
   float64. Validate: linear Landau damping rate and frequency for $k=0.5$ ($\gamma\approx-0.1533$,
   $\omega\approx1.4156$) within 1%; mass conserved to round-off; energy and $L^2$ drift reported; order in Δt
   (Strang = 2) by halving. Grids 16⁴, 32⁴, 64⁴ (64⁴ ≈ 1.7·10⁷ points; check memory), maybe 96⁴ for references.
2. **Setup note for Hari.** Write `experiments/vlasov4d/SETUP-FOR-HARI.md`: equations, domain, parameters and their
   distribution, discretisation, validation results (generated figure + numbers). Commit + sync and CONTINUE
   (do not wait for him); the coordinating session forwards it.
3. **Model.** The project's current method in 4D: ordered coordinate-network bank trained on solver snapshots,
   span solve with the test rule, off-mesh quadrature (Gauss or lattice rules in 4D). The current implementations
   are 2D/3D: Burgers `experiments/jcp-combined/` and `experiments/conv-complexity/c2order.py`, NS 3D
   `experiments/unified-head-span/`. Generalise to 4D inside your lane, with unit tests (e.g. reproduce a 3D result
   with the 4D code restricted, or an exactly representable field). Training cases and test cases disjoint, seeds
   recorded; a held-out test cohort fixed in DESIGN.md before it is first evaluated.
4. **Study Q1–Q6** as in the common rules, with emphasis on Q5 (cost vs n in 4D for solver and model) and Q6
   (quadrature points m in 4D). Comparators: same-grid solver, coarse-grid solver, second-order solver, spectral
   solver where available. Mention in the report (no runs needed) that specialised low-rank tensor Vlasov solvers
   exist as a stronger comparator.

If the model cannot reach a useful accuracy (say worse than 1% median relative error) within the budget, do not
tune indefinitely: report the negative result honestly with what was tried, and stop with QUESTION.md.

Follow the common rules below exactly.
## Rules that apply to every lane (read all of them before doing anything)

You are one of three independent agents. Each works in its own git worktree of the repository
`/home/tahmid/Dev/Tunable-NM-ROM-Claude` (a research project: tunable nonlinear-manifold reduced-order
models with an ordered "bank" of basis functions, a span/coefficient solve, and off-mesh quadrature;
a Journal of Computational Physics paper is being written from it). The other two agents run at the same time.

**Scope of writes.** Write ONLY inside `experiments/<LANE>/` of YOUR worktree (named below). Reading anything
anywhere (other worktrees under `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/`, `git show <rev>:<path>`,
git history) is fine and expected, read-only. Never modify `main`, `LAB-LOG.md`, any other worktree, or any other
branch. Never kill a process you did not start (in particular never `pkill -f codex`).

**First actions.**
1. Copy this whole brief verbatim to `experiments/<LANE>/BRIEF.md`, commit, run the sync script (below).
2. Read `CLAUDE.md` at the worktree root (the operating rules for this repository; they bind you).
3. Read the Burgers study you are replicating, in this worktree: `experiments/conv-complexity/` —
   `DESIGN.md` (pre-registration with amendments A1, A2), `README.md`, `REPORT.md`, `fits.py`, `selfconv.py`,
   `accept.py`, `process.sh`, `finalize.sh`, `make_report.py`, `cluster/submit.sh`, `cluster/collect.sh`,
   `cluster/stage.py`, and the generated report on main:
   `git show main:reports/2026-12-11-convergence-orders-and-cost-exponents.md`.
   Reuse its code by copying into your lane and adapting; do not edit `experiments/conv-complexity/`.

**The study (same questions as the Burgers study; Hari's asks of 2026-12-11).**
- Q1 Full-order solvers: empirical convergence order in space and in time (error ∝ h^p, ∝ Δt^q) against a
  reference whose own convergence is checked (Richardson or spectral-tail check). Per the JCP campaign rule,
  compare against all three of a coarse-grid solver, a second-order solver and a spectral solver where they exist
  for this PDE, in addition to the named iterative solver.
- Q2 Model error against the output mesh: fitted slope with case-bootstrap interval; is it flat?
- Q3 Model time order by self-convergence: distance between rollouts at Δt and Δt/2; a pair counts only if
  that distance is ≥ 10× the solver-tolerance contamination (re-solve at a tighter tolerance) at both ends.
- Q4 Width floor: error once Δt and solver are converged, against bank width R′; fitted rate.
- Q5 Cost: time per query against n (grid points) for the full-order solver and the model, model split into
  evolve and decode; fitted exponent α. Also cost against number of steps.
- Q6 Quadrature: model against number of off-mesh quadrature points m, distance to the finest rule; fitted slope.
Statistics as in the Burgers study: case bootstrap B = 2000, seed 20261211, requalifying the 10× rule on every
resample; registered vs post-data (sensitivity/descriptive) fits labelled.

**Protocol before production.** Write `experiments/<LANE>/DESIGN.md` (problem, family and case cohorts,
meshes, steps, widths, quadrature rules, fit rules, thresholds, negative controls, GPU budget) and commit + sync
it BEFORE any production cluster job. Changes after seeing production data go in a labelled amendment. Smoke-test
locally first. Gate every result: independent re-decode/re-score of saved coefficients must reproduce the job's own
numbers, and negative controls (swapped cases, shifted times) must be shown to FAIL on real data.

**Cluster (Tufts).** Real GPU work goes to the cluster, through `ssh tufts-login` only (never `tufts` or
`tufts-code`). `gpu` partition only, never `preempt`. Work only under your namespace
`/cluster/tufts/paralab/tawal01/<NS>/` (named below; the account is shared with the other agents). Adapt
`experiments/conv-complexity/cluster/submit.sh` + `collect.sh` into your lane with YOUR namespace, YOUR job-name
prefix (below), its own ssh ControlPath, a cap of 8 concurrent jobs of your prefix, one job directory per job,
`squeue` before and after every submit, and a refusal if the job directory already exists. Every job:
activate `/cluster/tufts/paralab/tawal01/ae-research/venv`, set `JAX_DEFAULT_MATMUL_PRECISION=highest`, run the
GPU preflight from CLAUDE.md and exit 42 unless the log prints `jax_backend=gpu`, enable x64 where the study
needs it, regenerate data from recorded seeds. Prefer A100/H100; H200 for large memory. Budget: at most
40 GPU-hours for this lane; if you need more, stop and ask (see "Stopping"). Pull results and logs, then delete
your namespace's job directories when done.

**Local GB10 box.** Only tiny smoke tests, and only as
`source /etc/profile.d/jax-mem.sh; JAX_DEFAULT_MATMUL_PRECISION=highest jaxrun /home/tahmid/Dev/.venv/bin/python ...`.
At most ONE concurrent local jaxrun process for your lane (three agents share a three-process limit). Never bare
`python`/`python3`. Never `pip install` anything; if a package is missing, stop and ask.

**Git and backup.** Commit small and often in your worktree. After EVERY commit run
`bash experiments/<LANE>/sync_github.sh` (mirrors the lane to `origin/codeonly/exp/<branch>`). NEVER run
`git push` on the `exp/` branch (it carries multi-GB blobs GitHub rejects). Never commit a file over 50 MB; track
such files by SHA256 in a committed manifest. Nothing that matters may live only in /tmp or uncommitted.

**Reporting integrity.** Never hand-type a number into a report: generate `experiments/<LANE>/REPORT.md` from
JSON with a script that has a `--check` mode (byte-identical regeneration). Mark provisional numbers inline. Record
for every result: commit, config, seeds, mesh, width, job id, GPU type, `jax_backend`, precision. Report what failed
and what you retracted as carefully as what worked. Equations in LaTeX, diagrams in mermaid, glossary at the end.
When done write `experiments/<LANE>/LAB-LOG-ENTRY.md` (what ran and where, the numbers, what was wrong/retracted,
what is open) — the coordinating session copies it into the lab log.

**Stopping.** If the brief is impossible as written, needs data/checkpoints outside what you can read, needs more
than the GPU budget, or needs a scientific choice the user should make, write `experiments/<LANE>/QUESTION.md`
(the question, the options, your recommendation and why), commit, sync, and end your session with that question as
your final message. Do not improvise around a blocker silently.

**Final message.** End with: what was run (jobs, GPU-hours), the results with numbers copied from the generated
report, what was verified and how, what is open, and the paths of DESIGN.md / REPORT.md / LAB-LOG-ENTRY.md.
