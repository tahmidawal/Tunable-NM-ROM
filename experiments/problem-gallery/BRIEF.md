## Rules that apply to every lane (read all of them before doing anything)

You are one of three independent agents. Each works in its own git worktree of the repository
`/home/tahmid/Dev/Tunable-NM-ROM-Claude` (a research project: tunable nonlinear-manifold reduced-order
models with an ordered "bank" of basis functions, a span/coefficient solve, and off-mesh quadrature;
a Journal of Computational Physics paper is being written from it). The other two agents run at the same time.

**Scope of writes.** Write ONLY inside `experiments/problem-gallery/` of YOUR worktree (named below). Reading anything
anywhere (other worktrees under `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/`, `git show <rev>:<path>`,
git history) is fine and expected, read-only. Never modify `main`, `LAB-LOG.md`, any other worktree, or any other
branch. Never kill a process you did not start (in particular never `pkill -f codex`).

**First actions.**
1. Copy this whole brief verbatim to `experiments/problem-gallery/BRIEF.md`, commit, run the sync script (below).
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

**Protocol before production.** Write `experiments/problem-gallery/DESIGN.md` (problem, family and case cohorts,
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
`bash experiments/problem-gallery/sync_github.sh` (already present and configured; mirrors the lane to
`origin/codeonly/exp/<branch>`). NEVER run `git push` on the `exp/` branch (it carries multi-GB blobs GitHub
rejects). Never commit a file over 50 MB; track such files by SHA256 in a committed manifest. Nothing that matters
may live only in /tmp or uncommitted.

**Reporting integrity.** Never hand-type a number into a report: generate `experiments/problem-gallery/REPORT.md` from
JSON with a script that has a `--check` mode (byte-identical regeneration). Mark provisional numbers inline. Record
for every result: commit, config, seeds, mesh, width, job id, GPU type, `jax_backend`, precision. Report what failed
and what you retracted as carefully as what worked. Equations in LaTeX, diagrams in mermaid, glossary at the end.
Figures: PNG at 200 dpi generated by a script from JSON/NPZ kept in the lane (matplotlib; white background; readable
at slide size: large fonts, one idea per figure, plain-language titles and axis labels, units stated).
Write the report for a reader who knows none of the project's vocabulary: lead with the answer, short sentences,
define each term once. When done write `experiments/problem-gallery/LAB-LOG-ENTRY.md` (what ran and where, the numbers, what
was wrong/retracted, what is open) — the coordinating session copies it into the lab log.

**Stopping.** If the brief is impossible as written, needs data/checkpoints outside what you can read, needs more
than the GPU budget, or needs a scientific choice the user should make, write `experiments/problem-gallery/QUESTION.md`
(the question, the options, your recommendation and why), commit, sync, and end your session with that question as
your final message. Do not improvise around a blocker silently.

**Final message.** End with: what was run (jobs, GPU-hours), the results with numbers copied from the generated
report, what was verified and how, what is open, and the paths of DESIGN.md / REPORT.md / LAB-LOG-ENTRY.md.

**Speed.** The user wants results soon. Aim to finish within about 10 hours of wall time: smoke-test fast,
pre-register, then submit independent cells in parallel (up to 8 concurrent jobs of your prefix), and do analysis
and report code while jobs run. Prefer a smaller, complete, honest study over a larger unfinished one; record any
scope reduction in DESIGN.md before production. Commit intermediate results as they arrive so partial progress is
visible.

## Your lane: `problem-gallery`
Worktree `/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-19-problem-gallery`, branch
`exp/2026-12-19-problem-gallery`, lane directory `experiments/problem-gallery/` (LANE = problem-gallery), cluster
namespace `problem-gallery`, job-name prefix `pg_`. Forked from `exp/2026-12-18-cost-split` (its
`experiments/cost-split/` has runnable code for all five problems: `burgers.py`, `fluids.py`, `plasma.py`,
`measure.py`). Budget 15 GPU-hours.

**The user's request (verbatim intent).** "Regenerate the data and report the differences between what we are
getting and what we are doing; show the equations, and show that with actual plots of the data." The user and the
PI want to SEE each problem and each solution, not only error numbers.

**Deliverable: one report, `REPORT.md`, with one section per problem**: Burgers 2D, Burgers 3D, Navier–Stokes 2D
(the easy vortex pair as timed in cost-split, and the hard double shear layer), Navier–Stokes 3D (the hard family
"B" as timed), Vlasov–Poisson 4D (Landau, two-stream, and the nonlinear large-grid case of `vlasov4d-large` v2).
Each section contains:
1. **The equations exactly as the code implements them** (PDE, domain, boundary conditions, parameters and their
   ranges, initial-condition family, final time, output times), derived by reading the code, in LaTeX. Compare with
   what the lane DESIGN documents and the paper (`/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-30-jcp-paper/paper_jcp/sections/`)
   say, and list every mismatch you find between code, design documents and paper.
2. **What the standard solver does and what our model does**, as two short step lists and one table: space/time
   discretisation, linear/nonlinear solver, time steps, reference solution used for errors; for the model: bank type
   and width, test functions, Galerkin/LSPG, time stepper, quadrature rule and number of points, nonlinear solver,
   what encode and decode do. Use the configurations the existing timing (cost-split) and accuracy studies used, and
   say which is which.
3. **Regenerated data.** From the recorded seeds, regenerate the reference solution for three held-out cases per
   problem (an easy, a median and the worst case by the existing error), and run our trained model on the same cases
   with existing banks/checkpoints (read-only; no retraining).
4. **Plots of the actual fields**, for each of those cases: the initial condition; the reference solution, our
   model's solution and their pointwise difference at the output times, side by side with shared colour scales and a
   separate scale for the difference. 3D: mid-plane slices (and one line cut). 4D: the x1–v1 slice at fixed x2, v2,
   the charge density rho(x), and the electric-field energy against time for reference and model on a log axis
   (showing the Landau damping rate and the two-stream growth rate against theory). Also one error-against-time curve
   per problem.
5. **"What we report against what we get"**: a table that puts the error you regenerate next to the error printed in
   the existing reports for the same configuration (reproduction check), and next to the error of the configuration
   that was actually TIMED in cost-split. Flag every place where a timing was taken at a different accuracy than the
   accuracy study quotes (known example: Vlasov Landau 4.89% in the timing configuration against about 0.2–0.4% in
   the accuracy study), and explain the cause where you can establish it by a run.
Finish with a one-page summary table across problems and a glossary. Keep the grids moderate (what the existing
studies used); this lane is about showing and checking, not scaling.
