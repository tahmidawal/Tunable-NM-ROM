## Rules that apply to every lane (read all of them before doing anything)

You are one of three independent agents. Each works in its own git worktree of the repository
`/home/tahmid/Dev/Tunable-NM-ROM-Claude` (a research project: tunable nonlinear-manifold reduced-order
models with an ordered "bank" of basis functions, a span/coefficient solve, and off-mesh quadrature;
a Journal of Computational Physics paper is being written from it). The other two agents run at the same time.

**Scope of writes.** Write ONLY inside `experiments/max-resolution/` of YOUR worktree (named below). Reading anything
anywhere (other worktrees under `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/`, `git show <rev>:<path>`,
git history) is fine and expected, read-only. Never modify `main`, `LAB-LOG.md`, any other worktree, or any other
branch. Never kill a process you did not start (in particular never `pkill -f codex`).

**First actions.**
1. Copy this whole brief verbatim to `experiments/max-resolution/BRIEF.md`, commit, run the sync script (below).
2. Read `CLAUDE.md` at the worktree root (the operating rules for this repository; they bind you).
3. Read the inputs named in YOUR lane brief below. Your worktree already contains the finished studies:
   `experiments/conv-complexity/` (Burgers 2D/3D), `experiments/conv-ns2d/` (NS 2D v1–v3), `experiments/conv-ns3d/`
   (NS 3D v1–v2), `experiments/vlasov4d/` (Vlasov 4D v1–v2), plus the 2026-12-18 lane it was forked from. The other
   2026-12-18 lanes are readable in their own worktrees:
   `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-{cost-split,joint-refinement,ns2d-width,vlasov4d-large}`.
   Each has `DESIGN.md`, `REPORT.md`, code and `coordination/` notes. Reuse code by copying into your lane and adapting;
   never edit those directories. A plain-language summary of everything found so far is
   `/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-12-19-convergence-cost-notes/main.tex` (read it first).

**Context: the meeting of 2026-12-19.** Hari (the PI) reviewed the results and asked for: (1) grid ladders chosen
by 1D size n, 2D at n^2 and 3D at n^3 (128, 256, 512, 1024 cubed if it fits on an H200; 2D to 4096^2); (2) a scaling
plot and fixed-size snapshots of all solvers; (3) our time as STACKED BARS (encode, solve, decode) so the flat solve is
visible, standard solvers as lines; (4) a correct, accurate 4D Vlasov–Poisson result and cost against dimension;
(5) uniform-grid finite differences / finite volumes as the high-dimensional comparator (no finite elements).
A known problem: the existing total-time plot compares the two sides at DIFFERENT accuracies (standard solvers more
accurate in 6 of 7 families) and on different GPU types, yet was described as "time to reach 1% error". Your work
must not repeat that: state the error of every timed configuration, and keep one GPU type within a figure.

**Protocol before production.** Write `experiments/max-resolution/DESIGN.md` (problem, family and case cohorts,
meshes, steps, widths, quadrature rules, fit rules, thresholds, negative controls, GPU budget) and commit + sync
it BEFORE any production cluster job. Changes after seeing production data go in a labelled amendment. Smoke-test
locally first. Gate every result: independent re-decode/re-score of saved outputs must reproduce the job's own
numbers, and negative controls (swapped cases, shifted times) must be shown to FAIL on real data.

**Cluster (Tufts).** Real GPU work goes to the cluster, through `ssh tufts-login` only (never `tufts` or
`tufts-code`). `gpu` partition only, never `preempt`. Work only under your namespace
`/cluster/tufts/paralab/tawal01/<NS>/` (named below; the account is shared with the other agents). Adapt the
`cluster/submit.sh` + `collect.sh` of the lane you were forked from with YOUR namespace, YOUR job-name
prefix (below), its own ssh ControlPath, a cap of 8 concurrent jobs of your prefix, one job directory per job,
`squeue` before and after every submit, and a refusal if the job directory already exists. Every job:
activate `/cluster/tufts/paralab/tawal01/ae-research/venv`, set `JAX_DEFAULT_MATMUL_PRECISION=highest`, run the
GPU preflight from CLAUDE.md and exit 42 unless the log prints `jax_backend=gpu`, enable x64 where the study
needs it, regenerate data from recorded seeds. Prefer A100/H100; H200 (about 140 GB) for large memory, with
`--mem` sized to the job. Never close a JIT function over a large array (pass it as an argument). Budget: stated
in your lane brief; if you need more, stop and ask (see "Stopping"). Pull results and logs, then delete your
namespace's job directories when done.

**Local GB10 box.** Only tiny smoke tests, never bare `python`/`python3`, and only through the machine-wide slot
script, which waits until fewer than three local GPU jobs are running:
`source /etc/profile.d/jax-mem.sh; JAX_DEFAULT_MATMUL_PRECISION=highest bash /home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-consolidated/local-slot.sh /home/tahmid/Dev/.venv/bin/python <script> ...`
At most ONE concurrent local job for your lane. Never `pip install` anything; if a package is missing, stop and ask.
CPU-only plotting/report scripts may run as `/home/tahmid/Dev/.venv/bin/python` with `JAX_PLATFORMS=cpu`.

**Git and backup.** Commit small and often in your worktree. After EVERY commit run
`bash experiments/max-resolution/sync_github.sh` (already present and configured; mirrors the lane to
`origin/codeonly/exp/<branch>`). NEVER run `git push` on the `exp/` branch (it carries multi-GB blobs GitHub
rejects). Never commit a file over 50 MB; track such files by SHA256 in a committed manifest. Nothing that matters
may live only in /tmp or uncommitted.

**Reporting integrity.** Never hand-type a number into a report: generate `experiments/max-resolution/REPORT.md` from
JSON with a script that has a `--check` mode (byte-identical regeneration). Mark provisional numbers inline. Record
for every result: commit, config, seeds, mesh, width, job id, GPU type, `jax_backend`, precision. Report what failed
and what you retracted as carefully as what worked. Equations in LaTeX, diagrams in mermaid, glossary at the end.
Figures: PNG at 200 dpi generated by a script from JSON/NPZ kept in the lane (matplotlib; white background; readable
at slide size: large fonts, one idea per figure, plain-language titles and axis labels, units stated).
Write the report for a reader who knows none of the project's vocabulary: lead with the answer, short sentences,
define each term once. When done write `experiments/max-resolution/LAB-LOG-ENTRY.md` (what ran and where, the numbers, what
was wrong/retracted, what is open) — the coordinating session copies it into the lab log.

**Stopping.** If the brief is impossible as written, needs data/checkpoints outside what you can read, needs more
than the GPU budget, or needs a scientific choice the user should make, write `experiments/max-resolution/QUESTION.md`
(the question, the options, your recommendation and why), commit, sync, and end your session with that question as
your final message. Do not improvise around a blocker silently.

**Final message.** End with: what was run (jobs, GPU-hours), the results with numbers copied from the generated
report, what was verified and how, what is open, and the paths of DESIGN.md / REPORT.md / LAB-LOG-ENTRY.md.

**Speed.** The user wants results soon. Aim to finish within about 10 hours of wall time: smoke-test fast,
pre-register, then submit independent cells in parallel (up to 8 concurrent jobs of your prefix), and do analysis
and report code while jobs run. Prefer a smaller, complete, honest study over a larger unfinished one; record any
scope reduction in DESIGN.md before production. Commit intermediate results as they arrive so partial progress is
visible.

## Your lane: `max-resolution`
Worktree `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-19-max-resolution`, branch
`exp/2026-12-19-max-resolution`, lane directory `experiments/max-resolution/` (LANE = max-resolution), cluster
namespace `max-resolution`, job-name prefix `mr_`. Forked from `exp/2026-12-18-cost-split`: start from
`experiments/cost-split/` (stage timing of encode / solve / decode and the standard solvers CC, UB, spectral CN/AB2,
FD-FFT, FD multigrid-PCG, FD CG, Strang). Budget 60 GPU-hours.

**The user's request.** "For the current problems, extend them to their maximum resolutions." This answers Hari's
asks 1–3 in the common brief.

**What to do.**
1. **Problems**: Burgers 2D and 3D, Navier–Stokes 2D (easy vortex pair; hard double shear layer as a secondary
   panel), Navier–Stokes 3D (hard family B), Vlasov–Poisson 4D (Landau and two-stream). Existing trained
   banks/checkpoints, read-only, no retraining. For Navier–Stokes 3D time the model that cost-split timed AND, if a
   bank-only ("span", no learned coefficient map) model for that family exists in the repository (see
   `experiments/unified-head-span/`, `conv-ns3d`), that one too, because the paper now uses the bank-only model.
2. **Ladders by 1D size n**, doubling: 2D n = 256, 512, 1024, 2048, 4096, then 8192 and beyond while it fits; 3D
   n = 128, 256, 512, 1024 if it fits; 4D as far as memory allows beyond the 144 per axis reached so far. Use H200
   nodes for the large sizes. The model's decode must not build a full basis table at large sizes (115 GB at 384^3
   before): decode in chunks and time that. For every size that fails, record exactly what failed (which array,
   how many GB) instead of dropping it silently. All curves in one figure come from one GPU type.
3. **A stated accuracy for every timed point.** The target is 1% error in each problem's registered error measure.
   For our model choose, on development cases, the cheapest registered configuration with median error at or below
   1% (report median and worst on held-out cases). For the standard solvers report THREE things and keep them
   apart: (a) the solver run natively on the output grid with the largest stable/accurate step that meets 1%
   (Hari's scaling curve); (b) the fair comparator: the same solver on the coarsest grid that meets 1%, plus a TIMED
   interpolation of its answer onto the output grid; (c) for continuity, the cost-split configuration. Say how the
   error is measured at each size (which reference, how sampled), and mark sizes where no finer reference exists and
   the error is carried over or self-converged. Do not present (a) as a speedup at equal accuracy if (a) is more
   accurate than the model: print both errors beside the times.
4. **Timing**: warm-up, `block_until_ready`, median of repeated queries over cases, stages timed separately and
   checked against the independently timed total; iterations per step for the model and for iterative standard
   solvers.
5. **Figures** (script-generated from JSON, one set per problem, plus one overview):
   - our model as STACKED BARS per grid size (encode, solve, decode), log y, with the standard solvers as lines on
     the same axes, x = n per axis with the total unknowns printed underneath;
   - fixed-size snapshots at two or three sizes (for example 256^3 and 512^3; 1024^2 and 4096^2): one bar per
     solver (every standard solver and ours), each bar annotated with its error;
   - a table of the numbers behind every figure.
6. Fit growth exponents (time proportional to N^alpha, N = n^d) with case-bootstrap intervals for solve, decode,
   total and each standard solver, and state the size at which decode overtakes solve.
State plainly, per problem, at which sizes the model is faster than comparator (b) at 1% and at which it is not.
