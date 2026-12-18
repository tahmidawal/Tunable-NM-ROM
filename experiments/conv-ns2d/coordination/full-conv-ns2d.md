# Brief: convergence and complexity study for 2D Navier–Stokes

- Worktree: `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-conv-ns2d`
  (branch `exp/2026-12-17-conv-ns2d`, forked from the Burgers convergence lane at `4dd136b97`)
- LANE = `conv-ns2d` (write only in `experiments/conv-ns2d/`; sync script already there)
- Cluster namespace NS = `/cluster/tufts/paralab/tawal01/conv-ns2d/`; job-name prefix `n2_`

## Goal

Run the same convergence and cost study that was done for Burgers 2D/3D (Q1–Q6 below) on
two-dimensional incompressible Navier–Stokes, using the project's CURRENT model: the ordered coordinate-network
bank with the span (coefficient) solve, the energy/test rule for the number of tests, and off-mesh quadrature, as
used for Navier–Stokes 3D in the paper. Done = registered DESIGN.md, accepted production jobs, generated REPORT.md
answering Q1–Q6 with numbers and intervals, LAB-LOG-ENTRY.md.

## What exists (start by taking inventory; record it in DESIGN.md)

- `experiments/ns2d/` in this worktree: a September 2026 2D NS lane (FOM `ns2d_fom.py`, older decoder-based ROM,
  reports, lab-log entries). It predates the current span model; reuse its solver/data generation where sound.
- The current Navier–Stokes pipeline is 3D: `experiments/unified-head-span/` (`ns/`, `hard/`, `cost/`,
  `CONSOLIDATED.md`, the protocols `*-PROTOCOL.md`) and `experiments/jcp-combined/`. The paper's NS section:
  `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/04-navier-stokes.tex`
  and `07-cost.tex` (read-only), with setup in `appendices.tex`.
- Older 3D coordinate-network bank work: worktree `worktrees/2026-10-01-ns3d-coordnet-bank`.

Decide, and justify in DESIGN.md, the 2D problem: by default a 2D periodic analogue of the paper's original 3D
family (a few vortices, a viscosity range, short horizon), with a dealiased Fourier pseudo-spectral reference with
CN/AB time stepping. If the current method needs to be ported from 3D to 2D (bank training, span solve, quadrature),
port it inside your lane with tests, and verify the port reproduces a known quantity before production. If that
port turns out to be much larger than the study itself, stop and ask (QUESTION.md) with an estimate.

## Specifics for the study questions

- Q1: pseudo-spectral reference (space convergence is spectral: show the error-vs-modes decay and state it is not
  a power law), CN/AB time order ~2; also a second-order finite-difference solver and a coarse-grid solver as
  comparators if one exists or is cheap to add.
- Q2: model decoded on output meshes spanning at least 8× in resolution per side (e.g. 64² … 1024²) against
  references at those meshes.
- Q3–Q4: at least three bank widths; LSPG and Galerkin where the 3D code supports both; tight and production
  tolerances.
- Q5: time per query vs n for reference solver and model (evolve vs decode split), same GPU type within a ladder.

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
