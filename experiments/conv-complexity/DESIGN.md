# conv-complexity — convergence orders and cost exponents of the tunable model and of the full-order solvers (pre-registration)

**Status:** pre-registration, 2026-12-11, written before any new run of this lane. Amendments are appended at the end,
dated; nothing above them is rewritten.

**Origin.** Meeting of 2026-12-11 (Hari): a JCP reader wants (1) the empirical convergence order — error against grid
size fitted as $O(h^p)$ — and (2) the computational complexity — time to solution fitted as $O(n^\alpha)$ — for two or
three PDEs in 2D and 3D, plus the stability of accuracy in the latent dimension (bank width) as the problem grows, and
convergence in the number of empirical-quadrature points.

**Lane.** Worktree `worktrees/2026-12-11-convergence-complexity`, branch `exp/2026-12-11-convergence-complexity`, forked
from `exp/2026-12-05-unified-consolidated` @ `8e092f8b0` (the fork point `93f399faa` plus the later span-rule lanes;
contains every source lane used here). Mirror `origin/codeonly/exp/2026-12-11-convergence-complexity`. Cluster namespace
`/cluster/tufts/paralab/tawal01/conv-cx/`, at most 4 concurrent `cx_` jobs, GPU-hour cap 25.

## 0. What the model's "grid size" is

The span model's trial space is a fixed, continuous bank of $R'$ functions; the mesh enters only through input sampling
and output decoding. Existing data already show that its error against the reference does not change with the mesh
(2D $256^2$–$4096^2$, `jcp-p1-scaling` H-acc-N; 3D $64^3$–$384^3$, `jcp-speed3d` m1). Fitting $e\propto h^p$ to the
model therefore gives $p\approx0$ by construction, and the question "how does the error fall as I pay more" has to be
asked along the model's own resolution parameters:

| parameter | role | expected behaviour |
|---|---|---|
| time step $\Delta t$ | time discretisation of the reduced ODE | $O(\Delta t^{q})$, $q$ = order of the scheme (1 BE; 2 CN, CN-R, BDF2) |
| width $R'$ | trial space (latent dimension) | error floor $e_\infty(R')$ decreasing in $R'$ |
| quadrature points $m$ | hyper-reduction of the nonlinear term | Cauchy distances decreasing in $m$ |
| mesh $h$ | input/output only | $p_h\approx 0$ |

For the full-order solvers the classical $O(h^p)$ applies; both are reported side by side.

## 1. Questions and the evidence for each

| id | question | evidence | new runs |
|---|---|---|---|
| Q1 | full-order space order $p_h$ and cost exponent $\alpha$ (2D: central+CN-R second order, sign-upwind+BE first order; 3D) | `jcp-fom2d` C1 ladder (170 admissible configurations, 38 cases); 3D: `jcp-speed3d` m1 same-mesh FOM $64^3$–$384^3$; order of the E0 references (`jcp-references` G2) | none |
| Q2 | model error against the mesh ($p_h$ of the model) | `jcp-p1-scaling` P1d (2D, 38/16 cases, 3 meshes), `jcp-speed3d` m1 (3D, 64 cases, 4 meshes) | none |
| Q3 | observed time order $q$ of the model, per scheme and width, by self-convergence | new: 2D `c2o*`, 3D `c3f*` | yes |
| Q4 | total error against the reference as $\Delta t\to0$, and the width floor $e_\infty(R')$ | `jcp-combined` c2grid/c3grid E0 scores (anchors GAL-BDF2 at $\Delta t_0/8$, $/16$) + new runs | yes |
| Q5 | cost exponents of the model: solve, input, output, complete query against $n$; cost against $R'$; cost against $\Delta t$ | `jcp-p1-scaling` P1c (2D timing by mesh), P1a/P1b kernel fits in $r$; `jcp-speed3d` m1 H4.1 (3D) | none (new runs give descriptive per-run seconds only) |
| Q6 | quadrature convergence | new 2D panel (`gauss48`…`gauss192` at $R'\in\{256,384,512\}$); `jcp-p1-scaling` P1e 2D/3D | yes (2D) |

## 2. New runs

**2D (`c2order.py`, this lane; jcp-combined `c2common` unchanged).** Mesh $1024^2$, cohorts dev6 + val32 (38 cases),
settings and rules exactly as `jcp-combined` c2grid: R128 `fib4181`, R256 `gauss96`, R384 `gauss128`, R512 `gauss192`.
One job per setting (`c2oR128` … `c2oR512`). Ladder: forms/schemes LSPG-{BE, CN, CN-R, BDF2}, GAL-{CN, BDF2};
$\Delta t=\Delta t_0 f$, $\Delta t_0=0.005$, $f\in\{1,\tfrac12,\tfrac14,\tfrac18,\tfrac1{16}\}$; levels `prod`
(deployed tolerances) and `tight` (the p1 order-check tolerances), plus `tighter` at $f\in\{\tfrac18,\tfrac1{16}\}$.
Quadrature panel at R256, R384, R512: LSPG-CN, $\Delta t_0/4$, `tight`, Gauss rules $48^2,64^2,96^2,128^2,160^2,192^2$.
Gate G1a (generic LSPG-BE $\Delta t_0$ prod equals the vendor BE query, $\le10^{-8}$) in every job.

**3D (`jcp-combined/c3run.py`, unchanged, grid mode).** Mesh $65^3$, cohort 923801 = E0 val64 (64 cases), W1024 bank
prefixes W256 `gl24`, W512 `lat32768`, W768 `lat32768`, W1024 `lat65536` (c3grid's settings). One job per width
(`c3fW256` … `c3fW1024`). $\Delta t=0.01f$, $f\in\{1,\tfrac12,\tfrac14,\tfrac18\}$; fixed-sweep BE and CN ($K=1$) and
adaptive LSPG-{BE, CN} at `tight` and `tighter`. The driver's own G-FS1 gate and timing panels run unchanged.

**Reproduction controls.** 2D $f\in\{1,\tfrac12\}$ prod and 3D $f=1$ repeat runs archived in c2grid/c3grid. Their E0
errors must agree with the archived scores to $10^{-10}$ relative (same code, GPU type may differ; a larger difference
is reported, not hidden).

## 3. Metrics

Error against the E0 reference $R_{ST}$ (jcp-references store `3ec3b549`; its uncertainty $\epsilon_{\rm ref}$ is a
conditional Richardson estimate): $e=\max_{k=1..5}\lVert u(t_k)-R_{ST}(t_k)\rVert_2/\lVert R_{ST}(t_0)\rVert_2$ on the
scoring lattice. Scoring offline with `jcp-combined/score.py --refs 2d_e0|3d_e0` (independent decode), after
`--check` against the in-job first-order errors (G-score) on the same archive.

Self-convergence: $d(\Delta t)=\max_{k}\lVert u_{\Delta t}(t_k)-u_{\Delta t/2}(t_k)\rVert/\lVert u_0\rVert$ per case
(`selfconv.py`), observed order $q=\log_2 d(\Delta t)/d(\Delta t/2)$. Solver contamination
$s(\Delta t)=\lVert u^{\rm tight}-u^{\rm tighter}\rVert$ (and prod–tight). Quadrature: Cauchy distances between
consecutive rules and distance to the finest rule.

## 4. Fits (all frozen here)

- Log–log least squares on medians over cases; 95 % intervals by case bootstrap (2000 resamples, seed 20261211), the fit
  repeated on each resample. Pairwise (consecutive) orders are reported beside every fit.
- **Q1 space order:** per family, at the family's smallest $\Delta t$, meshes whose median error is at least
  $3\times$ the median error of the largest mesh at that $\Delta t$ (the time-error floor); fit $\log e$ on $\log h$.
  Time order of the FOM: largest mesh, all $\Delta t$ with error $\ge 3\times$ the error at the smallest $\Delta t$
  of the second-largest mesh. Cost exponent: per-run time against $n$ at fixed $\Delta t$ over the three largest meshes
  (GPU saturated); cost to accuracy: slope of $\log t$ on $\log e$ over the family's Pareto front.
  (Only medians are archived for the 2D ladder, so Q1 fits carry no case bootstrap; pairwise orders show the spread.)
- **Q2:** slope of $\log e$ on $\log h$ per configuration, case bootstrap; "flat" iff the 95 % interval of the slope
  lies within $[-0.1, 0.1]$.
- **Q3:** per ladder, the median over cases of $q$ for each consecutive pair of $d$, and the fit of $\log d$ on
  $\log\Delta t$ over pairs with median $d\ge 10\,\tilde s$ where $\tilde s$ is the median solver contamination at the
  finer step of the pair (pairs below are reported as solver-limited). Expected: $q\in[0.8,1.2]$ for BE,
  $[1.8,2.2]$ for CN/CN-R/BDF2 (outcome is reported either way; no tuning of the ladder after data).
- **Q4:** median $e(\Delta t)$ per arm; floor $e_\infty(R')$ = median E0 error of GAL-BDF2 at $\Delta t_0/16$ (2D) and
  $\Delta t_0/16$ (3D, c3grid anchor) — time-converged iff it differs from the $\Delta t_0/8$ anchor by $<1\%$ of
  itself; width rate = slope of $\log e_\infty$ on $\log R'$ (descriptive; 2D R512 is known to rise).
- **Q5:** slope of $\log t$ on $\log n$ per stage from the archived timing medians (no bootstrap: medians only);
  $n=L^d$.
- **Q6:** median distances against $m$; slope of $\log(\text{distance to finest})$ on $\log m$ descriptive.

## 5. Acceptance (per new job)

`jax_backend=gpu` in the log; `JAX_DEFAULT_MATMUL_PRECISION=highest`; job complete; G1a (2D) / G-FS1 (3D) passed;
every run finite or flagged; score.py `--check` (in-job first-order errors reproduced) passes; reproduction controls
reported; outputs pulled, SHA256-verified, cluster directory removed.

## 6. Code review

Every lane file (`c2order.py`, `selfconv.py`, `collect_sources.py`, `fits.py`, `make_report.py`, `cluster/*`,
configs) is reviewed by Codex `gpt-6.3-astra` (read-only brief) before the numbers are reported; findings and their
resolution are saved in `audits/`.

## Amendment A1 (2026-12-11, after Codex code review 1, `audits/codex-code-1.md`; before any 2D production job and before any new 3D result was read)

A1.1 **Mesh independence is not "by construction"** (review item 5). The reduced operators are built per mesh: projected
bank matrices and discrete-Laplacian eigenvalues depend on $L$ (`jcp-combined/c2common.py` Bank, `vendor/quad2d/vendor/hops.py`;
3D `jcp-speed3d/bigtables.py`). Section 0's sentence "gives $p\approx0$ by construction" is withdrawn: the flat error
against $h$ is an **empirical** result at fixed model resolution, reported with its confidence interval (Q2).

A1.2 **Expected time orders** (item 6). Only Galerkin (GAL) solves carry a formal expectation (BE 1; CN, BDF2 2).
LSPG minimises a step-dependent weighted residual, so the order of the underlying multistep scheme need not transfer;
LSPG and fixed-sweep orders are **empirical**, reported without a pass/fail band.

A1.3 **Solver contamination** (item 4). 2D: `tighter` is run at every step factor (configs updated), so every `tight`
ladder point has a measured contamination $s=\lVert u^{\rm tight}-u^{\rm tighter}\rVert$ and every `prod` point
$s=\lVert u^{\rm prod}-u^{\rm tight}\rVert$. A halving pair is **qualified** iff its median distance is at least
$10\max(\tilde s(\Delta t),\tilde s(\Delta t/2))$ (both endpoints). `tighter` ladders: no finer level exists; their
contamination is bounded by the measured tight–tighter distance at the same step (used as $\tilde s$). Fixed-sweep (`fs`,
$K=1$) ladders have no stopping tolerance (a fixed number of Gauss–Newton sweeps per step defines the method), so
$\tilde s=0$; their distance to the adaptive LSPG-tight solution at the same scheme and step is reported as a method
difference, not as contamination. An order is fitted only with at least two qualified pairs; otherwise "insufficient
qualified pairs". Pairs that are not qualified are "solver-limited" only when contamination was measured; unmeasured
pairs are reported as unmeasured.

A1.4 **Validity** (item 3). A case enters a ladder's fit only if every rollout of the ladder is valid by its driver's flag
(2D `verified` and `finite`; 3D `valid`) and every evolved frame is finite; the population and exclusions are reported.

A1.5 **Full-order fits** (items 7, 8). The registered rules of section 4 are reported **first**, as registered. Where a
registered rule admits only two points the result is labelled a two-point slope; where it admits none, "no admissible
range". The following are **sensitivity analyses** added after the data were seen, labelled as such: FOM time order on
$\Delta t\le0.0125$ at the largest mesh; cost-to-accuracy slope on the Pareto front for median errors in
$[3\times10^{-4},3\times10^{-2}]$. Wall-clock exponents use configurations of **one job** only (2D: CC from `fcc`; UB
from `fub`, i.e. $L\le2048$; the $L=4096$ UB row from `fub4k` is not mixed in). The E0 Richardson orders (production
cases) and the manufactured-solution gate G2 are reported separately; excluded E0 cases are counted.

A1.6 **Width floor** (item 9). The floor criterion of section 4 stays as a descriptive statistic. In addition, the
archived distance between the two GAL-BDF2 anchors ($\Delta t_0/8$, $\Delta t_0/16$) is reported per width, with the
Richardson estimate of the remaining time error of the finer anchor, $d/(2^2-1)$, relative to the floor. The width rate
is stated as conditional on the settings' different test counts ($M=4R'$) and quadrature rules.

A1.7 **Cost** (item 11). The 2D "query" time from P1 is the **sum of stage medians** (input, solve, output), labelled
so; it is not a measured complete-query latency. Cost against $\Delta t$ is taken from the 3D jobs' own A–B–A timing
panels (fixed-sweep BE and CN at each step); the 2D jobs record first-call seconds only (descriptive, compile included
for the first case).

A1.8 **Run hygiene** (items 2, 10, 12–14). Archived and new scores are kept in separate tables; the reproduction
control compares only identical (arm, step) pairs present in both, with case coverage reported. Smoke configs carry
`smoke: true`; fits read only the production attempts `c2oR128…c2oR512`, `c3fW256…c3fW1024` and refuse duplicate
observations. The 2D G-score is `gscore2d.py` (score.py's `--check` reads c2grid-only fields); E0 scoring uses
`score.py --refs 2d_e0|3d_e0` unchanged. The stager now fails on a failed dry-run inventory.

A1.9 **Concurrency** (2026-12-11): the lane cap is raised from 4 to 8 concurrent `cx_` jobs so the four 2D jobs run beside the four 3D jobs (CLAUDE.md: independent cells are submitted simultaneously). GPU-hour cap unchanged (25).

## Amendment A2 (2026-12-11, after Codex review 2, `audits/codex-code-2.md`; results of c2oR128, c3fW256, c3fW512 had been read, so every A2 change is labelled post data where it changes a statistic)

A2.1 **Family identities (report error, no rule change).** In the 2D full-order ladder (jcp-fom2d) CC is central advection
with Crank–Nicolson + Rannacher start (second order) and UB is sign-upwind advection with backward Euler (first order in
space and time). They share one initial-condition population. The UB orders near one are the expected first-order result.
The E0 Richardson orders certify the CD + CN reference solver only.

A2.2 **Cost to accuracy.** The registered front is jcp-fom2d's C1 Pareto front (configurations not beaten in screening
cost, median error and worst error), all points of one job, fit of $\log t$ on $\log(\text{median }e)$. The median-only
front restricted to $[3\times10^{-4},3\times10^{-2}]$ (A1.5) stays a labelled sensitivity analysis.

A2.3 **Validity populations (post data).** New-run E0 tables (Q4) use only rollouts valid by their driver's flag (2D
`verified` and `finite`, 3D `valid`); exclusions are counted. Contamination medians are taken over the ladder's own valid
case population; missing comparator measurements are counted. Archived score files carry no validity flag; archived
tables are labelled "all scored cases".

A2.4 **Bootstrap of Q3 (post data).** Qualification is repeated on every bootstrap resample (distances and contamination
resampled jointly by case); the interval is taken over resamples with at least two qualified pairs, and the fraction of
resamples with fewer is reported.

A2.5 **3D cost against steps (post data).** The A subject of each 3D A–B–A panel (fixed-sweep BE at $\Delta t_0$) enters
the BE ladder as the median over all invocations of $\tfrac12(t_{A1}+t_{A2})$; only valid panels are fitted. These are
end-to-end query timings (projection, adaptive start, sweeps, decode on the scoring lattice).

A2.6 **Inventory binding.** An attempt is accepted only if its gate passed and its gate, E0 score and self-convergence
files carry the same `result.json` sha256 and the result is complete; only accepted attempts enter any fit, and the report
is final only when all eight are accepted. `process.sh` accepts only the eight production names, always verifies
`OUTPUTS.sha256`, and checks the result job's own log.

A2.7 **Reporting.** The all-width floor rate leads; the fit up to the minimum is descriptive. The anchor-based residual
time error is a conditional Richardson estimate (assumes asymptotic second order), not a bound. Actual test counts $M$
(3D: eigenvalue shells complete, $M\ge4R'$) are reported. Fixed-sweep = adaptive start, then $K$ sweeps per step.
The archived P1e quadrature evidence is reported beside the new quadrature panel. Unavailable numbers are `null` in
fits.json (strict JSON).
