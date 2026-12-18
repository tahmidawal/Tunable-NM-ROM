## Rules that apply to every lane (read all of them before doing anything)

You are one of four independent agents. Each works in its own git worktree of the repository
`/home/tahmid/Dev/Tunable-NM-ROM-Claude` (a research project: tunable nonlinear-manifold reduced-order
models with an ordered "bank" of basis functions, a span/coefficient solve, and off-mesh quadrature;
a Journal of Computational Physics paper is being written from it). The other three agents run at the same time.

**Scope of writes.** Write ONLY inside `experiments/cost-split/` of YOUR worktree (named below). Reading anything
anywhere (other worktrees under `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/`, `git show <rev>:<path>`,
git history) is fine and expected, read-only. Never modify `main`, `LAB-LOG.md`, any other worktree, or any other
branch. Never kill a process you did not start (in particular never `pkill -f codex`).

**First actions.**
1. Copy this whole brief verbatim to `experiments/cost-split/BRIEF.md`, commit, run the sync script (below).
2. Read `CLAUDE.md` at the worktree root (the operating rules for this repository; they bind you).
3. Read the inputs named in YOUR lane brief below (the finished convergence lanes merged into this worktree:
   `experiments/conv-complexity/` (Burgers 2D/3D), `experiments/conv-ns2d/` (NS 2D v1–v3), `experiments/conv-ns3d/`
   (NS 3D v1–v2), `experiments/vlasov4d/` (Vlasov 4D v1–v2); see `experiments/conv-consolidated/README.md`).
   Reuse their code by copying into your lane and adapting; never edit those directories.

**The study** is defined in YOUR lane brief below. It finishes asks Hari (the PI) made on 2026-12-11 and
2026-12-18. Statistics: case bootstrap B = 2000, seed 20261211 unless your brief says otherwise; registered vs
post-data (sensitivity/descriptive) fits labelled.

**Protocol before production.** Write `experiments/cost-split/DESIGN.md` (problem, family and case cohorts,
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
At most ONE concurrent local jaxrun process for your lane, and only if `pgrep -c -f 'jaxrun'` shows fewer than 3 running (four agents share a three-process limit; otherwise wait). Never bare
`python`/`python3`. Never `pip install` anything; if a package is missing, stop and ask.

**Git and backup.** Commit small and often in your worktree. After EVERY commit run
`bash experiments/cost-split/sync_github.sh` (mirrors the lane to `origin/codeonly/exp/<branch>`). NEVER run
`git push` on the `exp/` branch (it carries multi-GB blobs GitHub rejects). Never commit a file over 50 MB; track
such files by SHA256 in a committed manifest. Nothing that matters may live only in /tmp or uncommitted.

**Reporting integrity.** Never hand-type a number into a report: generate `experiments/cost-split/REPORT.md` from
JSON with a script that has a `--check` mode (byte-identical regeneration). Mark provisional numbers inline. Record
for every result: commit, config, seeds, mesh, width, job id, GPU type, `jax_backend`, precision. Report what failed
and what you retracted as carefully as what worked. Equations in LaTeX, diagrams in mermaid, glossary at the end.
When done write `experiments/cost-split/LAB-LOG-ENTRY.md` (what ran and where, the numbers, what was wrong/retracted,
what is open) — the coordinating session copies it into the lab log.

**Stopping.** If the brief is impossible as written, needs data/checkpoints outside what you can read, needs more
than the GPU budget, or needs a scientific choice the user should make, write `experiments/cost-split/QUESTION.md`
(the question, the options, your recommendation and why), commit, sync, and end your session with that question as
your final message. Do not improvise around a blocker silently.

**Final message.** End with: what was run (jobs, GPU-hours), the results with numbers copied from the generated
report, what was verified and how, what is open, and the paths of DESIGN.md / REPORT.md / LAB-LOG-ENTRY.md.

**Speed.** The user wants this finished soon. Aim to finish within about 10 hours of wall time: smoke-test fast,
pre-register, then submit independent cells in parallel (up to 8 concurrent jobs of your prefix), and do analysis
and report code while jobs run. Prefer a smaller, complete, honest study over a larger unfinished one; record any
scope reduction in DESIGN.md before production.

## Your lane: `cost-split`
Worktree `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-cost-split`, branch `exp/2026-12-18-cost-split`,
lane directory `experiments/cost-split/` (LANE = cost-split), cluster namespace `cost-split`, job-name prefix `cs_`.
Sync script already present: `experiments/cost-split/sync_github.sh`.

**Hari's ask (2026-12-18, verbatim intent).** For each PDE, in 2D and 3D, one figure (or side-by-side panels): the
cost of a traditional solve "using good methods, not cheating in any way — well-preconditioned CG, multigrid if
applicable" against problem size n (expected about linear), and on top of it the reduced model's (a) total time,
(b) encoding + decoding cost, (c) solve cost (the latent time march / nonlinear solves). The claim to test: encoding/
decoding are asymptotically similar to the traditional solve but with lower constants, and the solve is
asymptotically better (independent of n) — i.e. the reduced solve is mesh-independent, also for hyperbolic-type
problems. Also ask 10: report the number of nonlinear (Newton / Gauss–Newton) iterations per step of the model and
the iteration counts of the iterative full-order solvers (CG / MG cycles) against n — they should be flat for the
model and are the cleanest evidence of mesh independence.

**What to do.**
1. PDEs and meshes: Burgers 2D and 3D (`conv-complexity`), Navier–Stokes 2D (the v3 double shear layer AND the v2
   easy family) and 3D (the v2 harder family, seed-0 model), Vlasov–Poisson 4D (`vlasov4d` v2). Use the existing trained
   models/banks and checkpoints as those lanes did (read-only); no retraining. Ladders up to GPU-saturated sizes
   (as large as each lane reached, larger if one H100/H200 allows).
2. Time the model's stages SEPARATELY on GPU with warm-up and block_until_ready: encode (initial condition / input
   sampling → coefficients), solve (all time steps in the latent space, including quadrature residual/Jacobian
   evaluation), decode (coefficients → full field on the output grid, for the registered output times), total. Record
   iterations per step. Check that encode+solve+decode ≈ total (state the tolerance).
3. Strong full-order comparators, timed per run to the same final time and per step, with iteration counts:
   - for implicit steps / pressure Poisson solves: a well-preconditioned CG — geometric multigrid V-cycle
     preconditioned CG (write the MG in JAX for the periodic power-of-two grids; no new packages; `pip install` is
     forbidden) — and, where the operator is constant-coefficient periodic, the FFT direct solve, which is optimal;
   - the existing comparators (CC/UB FD, CN/AB2 spectral, FD-CG) for continuity;
   - for Vlasov: the existing semi-Lagrangian / spectral solver of the `vlasov4d` lane.
   Validate every new solver (manufactured solution or agreement with the existing reference to a stated tolerance;
   MG convergence factor per cycle reported) before timing it.
4. Fit α (time ∝ n^α) for each curve with case-bootstrap intervals over GPU-saturated sizes; report constants (time at
   the largest common n) as well as exponents. State plainly where the claim holds and where it fails.
5. Produce one figure per PDE×dimension (PNG + the JSON behind it), log–log, the comparators and the model's
   encode, decode, solve and total, plus an iteration-count panel. Figures are generated from JSON by a script.
This lane is about cost versus n, not matched accuracy; do report each configuration's error so the reader knows
what accuracy each curve has, but do not run matching. Budget 40 GPU-hours.
