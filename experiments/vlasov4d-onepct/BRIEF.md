## Rules that apply to every lane (read all of them before doing anything)

You are one of three independent agents. Each works in its own git worktree of the repository
`/home/tahmid/Dev/Tunable-NM-ROM-Claude` (a research project: tunable nonlinear-manifold reduced-order
models with an ordered "bank" of basis functions, a span/coefficient solve, and off-mesh quadrature;
a Journal of Computational Physics paper is being written from it). The other two agents run at the same time.

**Scope of writes.** Write ONLY inside `experiments/vlasov4d-onepct/` of YOUR worktree (named below). Reading anything
anywhere (other worktrees under `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/`, `git show <rev>:<path>`,
git history) is fine and expected, read-only. Never modify `main`, `LAB-LOG.md`, any other worktree, or any other
branch. Never kill a process you did not start (in particular never `pkill -f codex`).

**First actions.**
1. Copy this whole brief verbatim to `experiments/vlasov4d-onepct/BRIEF.md`, commit, run the sync script (below).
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

**Protocol before production.** Write `experiments/vlasov4d-onepct/DESIGN.md` (problem, family and case cohorts,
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
`bash experiments/vlasov4d-onepct/sync_github.sh` (already present and configured; mirrors the lane to
`origin/codeonly/exp/<branch>`). NEVER run `git push` on the `exp/` branch (it carries multi-GB blobs GitHub
rejects). Never commit a file over 50 MB; track such files by SHA256 in a committed manifest. Nothing that matters
may live only in /tmp or uncommitted.

**Reporting integrity.** Never hand-type a number into a report: generate `experiments/vlasov4d-onepct/REPORT.md` from
JSON with a script that has a `--check` mode (byte-identical regeneration). Mark provisional numbers inline. Record
for every result: commit, config, seeds, mesh, width, job id, GPU type, `jax_backend`, precision. Report what failed
and what you retracted as carefully as what worked. Equations in LaTeX, diagrams in mermaid, glossary at the end.
Figures: PNG at 200 dpi generated by a script from JSON/NPZ kept in the lane (matplotlib; white background; readable
at slide size: large fonts, one idea per figure, plain-language titles and axis labels, units stated).
Write the report for a reader who knows none of the project's vocabulary: lead with the answer, short sentences,
define each term once. When done write `experiments/vlasov4d-onepct/LAB-LOG-ENTRY.md` (what ran and where, the numbers, what
was wrong/retracted, what is open) — the coordinating session copies it into the lab log.

**Stopping.** If the brief is impossible as written, needs data/checkpoints outside what you can read, needs more
than the GPU budget, or needs a scientific choice the user should make, write `experiments/vlasov4d-onepct/QUESTION.md`
(the question, the options, your recommendation and why), commit, sync, and end your session with that question as
your final message. Do not improvise around a blocker silently.

**Final message.** End with: what was run (jobs, GPU-hours), the results with numbers copied from the generated
report, what was verified and how, what is open, and the paths of DESIGN.md / REPORT.md / LAB-LOG-ENTRY.md.

**Speed.** The user wants results soon. Aim to finish within about 10 hours of wall time: smoke-test fast,
pre-register, then submit independent cells in parallel (up to 8 concurrent jobs of your prefix), and do analysis
and report code while jobs run. Prefer a smaller, complete, honest study over a larger unfinished one; record any
scope reduction in DESIGN.md before production. Commit intermediate results as they arrive so partial progress is
visible.

## Your lane: `vlasov4d-onepct`
Worktree `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-19-vlasov4d-onepct`, branch
`exp/2026-12-19-vlasov4d-onepct`, lane directory `experiments/vlasov4d-onepct/` (LANE = vlasov4d-onepct), cluster
namespace `vlasov4d-onepct`, job-name prefix `v1_`. Forked from `exp/2026-12-18-vlasov4d-large`: your worktree has
`experiments/vlasov4d/` (v1, v2: Landau and two-stream, T = 16, `SETUP-FOR-HARI.md`) and
`experiments/vlasov4d-large/` (large grids: near-linear v1, nonlinear v2 and amendment A3). The timing
configuration that produced the bad numbers is in
`/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-cost-split/experiments/cost-split/` (`plasma.py`,
REPORT.md). Budget 60 GPU-hours. Retraining banks IS allowed in this lane (record training seeds; keep held-out
cohorts sealed until the configuration is frozen).

**The user's request.** "Improve the 4D Vlasov–Poisson, linear and nonlinear, to an actual 1% relative error. Push
to get those results." The PI saw 4.89% (Landau) in the meeting and wants a correct, convincing 4D result, then
cost against dimension.

**Where things stand.** Error measure: peak over output times of ||f - f_ref|| / ||f_ref - F|| (relative to the
perturbation). Accuracy study (v2): about 0.15–0.44%. Timing configuration in cost-split (width 40, 64 steps,
largest grid 144 per axis): Landau 4.892%, two-stream 3.328%. Large-grid v1: direct bank evaluation at 112 per axis
gave 2.22% while an interpolation diagnostic gave 0.238% (an off-lattice decode problem). Nonlinear v2: 0.221%
(bank) at T = 0.3 with a 7.4x matched speedup, but a short transient in a narrow parameter range, and the bank
width made no difference.

**Phase A (required first): at most 1% everywhere, and know why it was not.**
1. Reproduce the 4.892% / 3.328% and find the cause by controlled runs (time step, quadrature, decode off the
   training lattice, width, bank training resolution). Write the cause down with the run that shows it.
2. Fix it properly (more steps, a decode that is accurate off-lattice, retrained bank at higher resolution,
   whatever the cause requires) so that Landau, two-stream and the nonlinear case reach median AND worst error at or
   below 1% on sealed held-out cases at EVERY grid size of the timing ladder (32 to 144 per axis, larger if memory
   allows on an H200), in the registered measure. Also report ||f - f_ref|| / ||f_ref||, the electric-field-energy
   error, and the damping/growth rate against theory, so the result is convincing to a plasma physicist.
3. Re-time encode / solve / decode / total at those accurate configurations.

**Phase B (required): comparators Hari asked for, at the same 1%.** A simple uniform-grid finite-difference (or
finite-volume) solver for the same equation: centred or upwind differences in x and v with a standard time
stepper, Poisson by the finite-difference symbol or multigrid; validate its order of accuracy. Keep the existing
FFT/Strang solvers as the strong comparator. For each: the cheapest configuration meeting 1% (native on the output
grid, and on the coarsest grid meeting 1% plus timed interpolation). Report matched time ratios with case-bootstrap
intervals (B = 2000, seed 20261211), every comparator, no cherry-picking; the linearized solver stays in the menu
for the linear families and you say plainly where it wins.

**Phase C (required if A and B succeed): cost against dimension.** The PI's hypothesis: our solve needs samples
that grow like N, a grid solver needs N^d, so the advantage should grow with dimension. Test it on the SAME
physics family at 1D1V (2 dimensions), 2D2V (4) and, if memory allows at small n, 3D3V (6): same per-axis sizes, same
1% target, model stages and comparators timed, quadrature points and bank width needed for 1% reported per
dimension. Plot time against dimension at fixed n per axis and time against n per dimension. State whether the
hypothesis holds.

**Phase D (stretch, only after A–C are committed): a harder nonlinear case.** Two-stream carried through nonlinear
saturation (perturbation of order one), or the cold-beam case to a longer time, at 1% relative to f. Report honestly
if the bank cannot reach it and what limits it.

Commit and sync after each phase with its numbers, so partial results can be used immediately.
