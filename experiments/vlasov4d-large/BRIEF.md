## Rules that apply to every lane (read all of them before doing anything)

You are one of four independent agents. Each works in its own git worktree of the repository
`/home/tahmid/Dev/Tunable-NM-ROM-Claude` (a research project: tunable nonlinear-manifold reduced-order
models with an ordered "bank" of basis functions, a span/coefficient solve, and off-mesh quadrature;
a Journal of Computational Physics paper is being written from it). The other three agents run at the same time.

**Scope of writes.** Write ONLY inside `experiments/vlasov4d-large/` of YOUR worktree (named below). Reading anything
anywhere (other worktrees under `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/`, `git show <rev>:<path>`,
git history) is fine and expected, read-only. Never modify `main`, `LAB-LOG.md`, any other worktree, or any other
branch. Never kill a process you did not start (in particular never `pkill -f codex`).

**First actions.**
1. Copy this whole brief verbatim to `experiments/vlasov4d-large/BRIEF.md`, commit, run the sync script (below).
2. Read `CLAUDE.md` at the worktree root (the operating rules for this repository; they bind you).
3. Read the inputs named in YOUR lane brief below (the finished convergence lanes merged into this worktree:
   `experiments/conv-complexity/` (Burgers 2D/3D), `experiments/conv-ns2d/` (NS 2D v1–v3), `experiments/conv-ns3d/`
   (NS 3D v1–v2), `experiments/vlasov4d/` (Vlasov 4D v1–v2); see `experiments/conv-consolidated/README.md`).
   Reuse their code by copying into your lane and adapting; never edit those directories.

**The study** is defined in YOUR lane brief below. It finishes asks Hari (the PI) made on 2026-12-11 and
2026-12-18. Statistics: case bootstrap B = 2000, seed 20261211 unless your brief says otherwise; registered vs
post-data (sensitivity/descriptive) fits labelled.

**Protocol before production.** Write `experiments/vlasov4d-large/DESIGN.md` (problem, family and case cohorts,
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
`bash experiments/vlasov4d-large/sync_github.sh` (mirrors the lane to `origin/codeonly/exp/<branch>`). NEVER run
`git push` on the `exp/` branch (it carries multi-GB blobs GitHub rejects). Never commit a file over 50 MB; track
such files by SHA256 in a committed manifest. Nothing that matters may live only in /tmp or uncommitted.

**Reporting integrity.** Never hand-type a number into a report: generate `experiments/vlasov4d-large/REPORT.md` from
JSON with a script that has a `--check` mode (byte-identical regeneration). Mark provisional numbers inline. Record
for every result: commit, config, seeds, mesh, width, job id, GPU type, `jax_backend`, precision. Report what failed
and what you retracted as carefully as what worked. Equations in LaTeX, diagrams in mermaid, glossary at the end.
When done write `experiments/vlasov4d-large/LAB-LOG-ENTRY.md` (what ran and where, the numbers, what was wrong/retracted,
what is open) — the coordinating session copies it into the lab log.

**Stopping.** If the brief is impossible as written, needs data/checkpoints outside what you can read, needs more
than the GPU budget, or needs a scientific choice the user should make, write `experiments/vlasov4d-large/QUESTION.md`
(the question, the options, your recommendation and why), commit, sync, and end your session with that question as
your final message. Do not improvise around a blocker silently.

**Final message.** End with: what was run (jobs, GPU-hours), the results with numbers copied from the generated
report, what was verified and how, what is open, and the paths of DESIGN.md / REPORT.md / LAB-LOG-ENTRY.md.

**Speed.** The user wants this finished soon. Aim to finish within about 10 hours of wall time: smoke-test fast,
pre-register, then submit independent cells in parallel (up to 8 concurrent jobs of your prefix), and do analysis
and report code while jobs run. Prefer a smaller, complete, honest study over a larger unfinished one; record any
scope reduction in DESIGN.md before production.

## Your lane: `vlasov4d-large`
Worktree `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-vlasov4d-large`, branch
`exp/2026-12-18-vlasov4d-large`, lane directory `experiments/vlasov4d-large/` (LANE = vlasov4d-large), cluster namespace
`vlasov4d-large`, prefix `vl_`. Sync script already present.

**Context.** Hari (2026-12-11): "3D is necessary to show a good advantage; all this empirical-quadrature stuff will win
out only in higher dimensions — try 4D, e.g. Vlasov–Poisson." The `experiments/vlasov4d/` lane (read SETUP-FOR-HARI.md,
DESIGN-v2.md, REPORT.md and its code) built a 2D2V Landau/two-stream study, but the accuracy-matched speedup was only
1.05× [0.99, 1.06] at the grids tried — no clear advantage. Test whether the advantage appears where the theory says it
should: larger 4D grids, where the full-order cost (n = N_x² N_v² grows fast) dominates.

**What to do.**
1. Choose, before any model timing, a harder/larger 4D regime by a registered classical-only criterion (e.g. the
   coarsest full-order grid reaching the registered accuracy must be at least 64⁴ or 96⁴, with a reference at a finer
   grid verified converged), e.g. longer horizons, lower-amplitude/filamenting two-stream or bump-on-tail. Record the
   pilot evidence in DESIGN.md before training.
2. Train/extend the bank as needed (paper fidelity, as in vlasov4d v2), with off-mesh quadrature; verify physics
   diagnostics (damping/growth rates, conservation) for both solvers.
3. Registered accuracy-matched comparison exactly in the style of the finished lanes: classical menu fixed in
   DESIGN.md (grids, steps, solver variants incl. the strongest available), matched on median and worst-case error,
   at output times and dense times, sealed held-out cohort, case-bootstrap intervals, decode/interpolation included
   for both. Also report the cost split (encode/solve/decode) and α for both sides on the large grids.
4. Fairness rules (non-negotiable): no post-data tuning of the regime, menu, matching rule or cohort; any post-data
   change is a labelled amendment and both versions are reported. If the model is still not faster, report it plainly.
Budget 40 GPU-hours (H200 for the largest grids).

## Addendum

Coordinator correction to the brief (2026-12-18), applies to the local-job rule: you are right, `pgrep -c -f 'jaxrun'` counts the agents' own prompts, so that check is withdrawn. Replace it with: launch every local GPU smoke ONLY through
`bash /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh <program> [args...]`
(after `source /etc/profile.d/jax-mem.sh` and with `JAX_DEFAULT_MATMUL_PRECISION=highest`). It wraps `jaxrun`, counts active memory-limited `run-*.scope` units machine-wide, serialises admission with flock, holds the slot for the job's lifetime, and waits when 3 are active. Keep at most one local smoke per lane. Do not call `jaxrun` directly. Record this correction in your DESIGN.md (as a coordinator correction, not a design change), copy it into your BRIEF.md as an addendum, commit, sync, and continue the study. Speed matters: aim to finish within ~10 h.
