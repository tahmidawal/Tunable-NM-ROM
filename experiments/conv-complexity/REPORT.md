# Convergence orders and cost exponents of the full-order solver and the reduced model (2D and 3D Burgers)

Empirical space and time convergence orders, cost-versus-size exponents, width floors and quadrature convergence of the full-order finite-difference solvers and of the span model, as asked at the 2026-12-11 meeting. Every number is generated from `experiments/conv-complexity/checks/fits.json` (branch `exp/2026-12-11-convergence-complexity`). All eight production attempts are accepted (gate passed, all artifacts bound to the same result); the numbers are final for this design.

## The answer in brief

- **Full-order solvers.** The central-difference + Crank–Nicolson reference solver converges at order $p=1.994$ in 2D (95% CI [1.989, 1.998], 38 cases) and $p=1.999$ in 3D (64 cases) under joint space–time refinement ($\Delta t\propto h$). On the 2D grid-refinement ladder, CC (central advection, Crank-Nicolson with Rannacher start (second order in space and time)) gives space order 1.84 (two-point slope) and time order 1.67 (registered rule; 1.99 on $\Delta t\le0.0125$, post-data sensitivity); UB (sign-upwind advection, backward Euler (first order in space and time)) gives 0.92 and 0.86, as expected for a first-order scheme. Cost per run grows like $n^{\alpha}$ with $\alpha=0.99$ (2D CC) and $\alpha=1.05$ (3D), $n$ = number of grid points.
- **Reduced model against the mesh.** Over the tested meshes the model error is flat in $h$: fitted slopes lie in $[-0.003, 0.013]$ and 10 of 10 configurations have a 95% CI inside $\pm0.1$. The solve stage has $\alpha\in[-0.008, 0.003]$ (2D evolve stage; 3D mesh-free query), i.e. no measurable growth with $n$ over the tested range; decoding onto a mesh grows with $n$.
- **Width floor (2D).** The time-converged error floor falls with the bank width $R'$ at fitted rate $R'^{-1.65}$ over $R'\in\{128, 256, 384, 512\}$ (95% CI [-1.82, -1.34]); the floor is not monotone (minimum at $R'=384$, medians 0.414%, 0.091%, 0.034%, 0.0564%); up to the minimum the rate is -2.27 (descriptive). Conditional on each width's test count and quadrature rule.
- **Width floor (3D).** The time-converged error floor falls with the bank width $R'$ at fitted rate $R'^{-1.57}$ over $R'\in\{256, 512, 768, 1024\}$ (95% CI [-1.70, -1.40]). Conditional on each width's test count and quadrature rule.
- **Reduced model in time (Galerkin, the only form with a formal order).** Self-convergence orders: R128 · GAL · BDF2 $q=2.03$ (CI [2.01, 2.06]; pairwise medians 2.05, 2.02, 2.01); R128 · GAL · CN $q=2.00$ (CI [2.00, 2.00]; pairwise medians 2.00, 2.00, 2.00); R256 · GAL · BDF2 $q=2.03$ (CI [2.01, 2.07]; pairwise medians 2.05, 2.03, 2.01); R256 · GAL · CN $q=2.00$ (CI [2.00, 2.02]; pairwise medians 2.00, 2.00, 2.00); R384 · GAL · BDF2 $q=2.03$ (CI [2.01, 2.07]; pairwise medians 2.05, 2.02, 2.02); R384 · GAL · CN $q=2.00$ (CI [1.99, 2.07]; pairwise medians 2.00, 2.00, 2.00); R512 · GAL · BDF2 $q=2.03$ (CI [2.01, 2.07]; pairwise medians 2.05, 2.03, 2.01); R512 · GAL · CN $q=2.10$ (CI [1.99, 2.18]; pairwise medians 2.00, 2.00, 2.00). The fitted $q$ is the slope of the median distances; the pairwise medians are per-case orders, which are robust to a few cases that are pre-asymptotic at the coarsest step.
- **Reduced model in time (LSPG and fixed sweeps: empirical orders).** Fitted orders over qualified pairs: R128 · LSPG · BDF2 1.54; R128 · LSPG · BE 0.97; R128 · LSPG · CNR 1.81; R128 · LSPG · CN 1.02; R256 · LSPG · BDF2 1.95; R256 · LSPG · BE 0.97; R256 · LSPG · CNR 1.95; R256 · LSPG · CN 1.70; R384 · LSPG · BDF2 1.98; R384 · LSPG · BE 0.97; R384 · LSPG · CNR 1.96; R384 · LSPG · CN 1.72; R512 · LSPG · BDF2 1.93; R512 · LSPG · BE 0.97; R512 · LSPG · CNR 1.94; R512 · LSPG · CN 1.63; W1024 · ad-LSPG · BE 0.93; W1024 · ad-LSPG · CN 1.97; W256 · ad-LSPG · BE 0.92; W256 · ad-LSPG · CN 1.73; W512 · ad-LSPG · BE 0.92; W512 · ad-LSPG · CN 1.89; W768 · ad-LSPG · BE 0.93; W768 · ad-LSPG · CN 1.96. Pairwise orders per step are in Q3; where the second-order LSPG schemes fall toward one at small $\Delta t$, this is an observation, not a tested mechanism.

```mermaid
flowchart LR
  A["mesh h, step dt"] --> FOM["full-order FD solver"]
  W["bank width R', quadrature m"] --> ROM["span model solve"]
  ROM --> DEC["decode on output mesh"]
  FOM --> E["error vs E0 reference"]
  DEC --> E
  ROM --> SC["self-convergence in dt"]
  classDef fom fill:#fde2c8,stroke:#b5651d;
  classDef rom fill:#d4e8fb,stroke:#1f5f99;
  classDef meas fill:#e3f3d8,stroke:#3a7d22;
  class FOM fom; class ROM,DEC rom; class E,SC meas;
```

## Q1. Full-order solvers: convergence order and cost exponent

Richardson order of the E0 reference solver (central differences, Crank–Nicolson) from three nested levels (2D $L=2048/4096/8192$, 3D $L=128/256/512$). ST: $\Delta t\propto h$ (joint space–time order). S: backward Euler at fixed $\Delta t$ (space order).

| dim | kind | cases | excluded | median $p$ | 95% CI | range of case medians |
|---|---|---|---|---|---|---|
| 2D | ST | 38 | 0 | 1.994 | [1.989, 1.998] | 1.87–2.17 |
| 2D | S | 35 | 3 | 2.000 | [2.000, 2.000] | 2.00–2.00 |
| 3D | ST | 64 | 0 | 1.999 | [1.999, 1.999] | 1.99–2.01 |
| 3D | S | 64 | 0 | 2.001 | [2.000, 2.001] | 2.00–2.01 |

Manufactured-solution gate G2: 2D observed order 2.048–2.136 against true order 2.020–2.063, pass; 3D observed order 2.050–2.108 against true order 2.032–2.045, pass.

2D grid-refinement ladder (jcp-fom2d, 38 cases, the scoring metric). Registered rules first; sensitivity rows were chosen after the data were seen (A1.5).

| solver | quantity | value | fit | range / rule |
|---|---|---|---|---|
| CC | space order (registered) | 1.84 | two-point slope | $\Delta t=0.0025$, $L$ = 32, 64 |
| CC | time order (registered) | 1.67 | 5-point fit | $L=4096$; error $\ge$ 6.99e-04 (3 × the $L=2048$ smallest-step error) |
| CC | time order (sensitivity) | 1.99 | 4-point fit | $\Delta t\le0.0125$ |
| CC | cost per run $\alpha$ | 0.99 | range 0.98–0.99 | one job (fcc, id 5373119); $L$ = 1024, 2048, 4096 |
| CC | cost-to-accuracy slope (registered) | -0.68 | 26 front points | not beaten in screening cost, median and worst error (jcp-fom2d C1) |
| CC | cost-to-accuracy slope (sensitivity) | -0.47 | 14 points | median-only front, median errors in [3e-4, 3e-2] (A1.5, post data) |
| UB | space order (registered) | 0.92 | 4-point fit | $\Delta t=0.000625$, $L$ = 64, 128, 256, 512 |
| UB | time order (registered) | 0.86 | 4-point fit | $L=4096$; error $\ge$ 5.19e-03 (3 × the $L=2048$ smallest-step error) |
| UB | time order (sensitivity) | 0.92 | 5-point fit | $\Delta t\le0.0125$ |
| UB | cost per run $\alpha$ | 0.76 | range 0.75–0.77 | one job (fub, id 5373122); $L$ = 512, 1024, 2048 |
| UB | cost-to-accuracy slope (registered) | -1.41 | 24 front points | not beaten in screening cost, median and worst error (jcp-fom2d C1) |
| UB | cost-to-accuracy slope (sensitivity) | -1.64 | 13 points | median-only front, median errors in [3e-4, 3e-2] (A1.5, post data) |

CC is central advection, Crank-Nicolson with Rannacher start (second order in space and time); UB is sign-upwind advection, backward Euler (first order in space and time). Both use the same initial conditions. A cost-to-accuracy slope $s$ means time $\propto e^{s}$.

2D pairwise orders (consecutive meshes / steps), descriptive:

| solver | space, $L$ ascending | time, $\Delta t$ ascending |
|---|---|---|
| CC | 1.84, 1.74, 1.17, 0.19, 0.03, 0.01, 0.00 | 2.02, 1.98, 1.96, 1.90, 0.96 |
| UB | 0.92, 0.93, 0.91, 0.87, 0.66, 0.21 | 0.88, 0.92, 0.94, 0.92, 0.87, 0.79 |

3D full-order solvers at fixed $\Delta t=0.01$ (speed3d m1, one H200 job):

| solver | $L$ | median error | seconds per run | $\alpha$ ($L\ge128$) | registered space fit |
|---|---|---|---|---|---|
| CC | 64, 128, 256, 384 | 0.491%, 0.422%, 0.406%, 0.403% | 0.056, 0.227, 1.745, 7.458 | 1.05 | no admissible range |
| UB | 64, 128, 256, 384 | 6.43%, 4.13%, 2.95%, 2.55% | 0.062, 0.271, 2.131, 9.337 | 1.07 | no admissible range |

At fixed $\Delta t$ the 3D error stalls at the time-step error, so the registered rule admits no mesh range; the 3D order is the E0 Richardson value above.

## Q2. Reduced model: error against the output mesh

Slope of the median error against $h=1/L$, same trained model at every mesh (no retraining); "flat" iff the 95% CI lies in $[-0.1,0.1]$. The reduced operators are rebuilt per mesh, so flatness is an empirical result.

| dim | configuration | $L$ | median error | slope $p_h$ | 95% CI | verdict |
|---|---|---|---|---|---|---|
| 2D | R128 · BE | 256, 1024, 4096 | 1.37%, 1.37%, 1.37% | -0.0008 | [-0.0015, 0.0011] | flat |
| 2D | R128 · CNR | 256, 1024, 4096 | 0.694%, 0.694%, 0.694% | 0.0001 | [-0.0007, 0.0101] | flat |
| 2D | R256 · BE | 256, 1024, 4096 | 1.24%, 1.25%, 1.25% | -0.0015 | [-0.0016, 0.0016] | flat |
| 2D | R256 · CNR | 256, 1024, 4096 | 0.265%, 0.267%, 0.267% | -0.0027 | [-0.0094, 0.0110] | flat |
| 2D | R384 · BE | 256, 1024, 4096 | 0.981%, 0.978%, 0.978% | 0.0012 | [-0.0016, 0.0025] | flat |
| 2D | R384 · CNR | 256, 1024, 4096 | 0.201%, 0.198%, 0.198% | 0.0066 | [-0.0096, 0.0128] | flat |
| 2D | R512 · BE | 1024 | — | — | — | one mesh only; no fit |
| 2D | R512 · CNR | 1024 | — | — | — | one mesh only; no fit |
| 3D | C_W1024 | 64, 128, 256, 384 | 1.53%, 1.52%, 1.52%, 1.53% | 0.0013 | [-0.0072, 0.0128] | flat |
| 3D | C_old | 64, 128, 256, 384 | 1.57%, 1.57%, 1.57%, 1.57% | 0.0031 | [-0.0072, 0.0128] | flat |
| 3D | W_C_W768 | 64, 128, 256, 384 | 0.335%, 0.329%, 0.327%, 0.327% | 0.0132 | [-0.0024, 0.0411] | flat |
| 3D | W_C_old | 64, 128, 256, 384 | 0.642%, 0.631%, 0.632%, 0.632% | 0.0078 | [-0.0072, 0.0259] | flat |

## Q3. Reduced model: time order by self-convergence

$d(\Delta t)$ is the largest (over the five output times) relative distance between rollouts at $\Delta t$ and $\Delta t/2$; the pairwise order is $q=\log_2[d(\Delta t)/d(\Delta t/2)]$ (median over cases). A halving pair is qualified iff its median distance is at least ten times the solver-tolerance contamination at both steps (A1.3); the order is fitted over qualified pairs only, and the bootstrap repeats the qualification on every resample (A2.4). Only Galerkin carries a formal expectation (A1.2).

| dim | setting · form · scheme · level | valid cases | median $d$, coarse→fine | contamination | qualified | pairwise order | fitted $q$ | 95% CI | resamples < 2 pairs | fit |
|---|---|---|---|---|---|---|---|---|---|---|
| 2D | R128 · GAL · BDF2 · prod | 38/38 | 8.6e-04, 2.1e-04, 5.1e-05, 1.3e-05 | 2e-10, 2e-10, 9e-11, 1e-11 | QQQQ | 2.05, 2.02, 2.01 | 2.03 | [2.01, 2.06] | 0.000 | 4-point fit |
| 2D | R128 · GAL · BDF2 · tight | 38/38 | 8.6e-04, 2.1e-04, 5.1e-05, 1.3e-05 | 2e-13, 3e-13, 3e-13, 3e-13 | QQQQ | 2.05, 2.02, 2.01 | 2.03 | [2.01, 2.06] | 0.000 | 4-point fit |
| 2D | R128 · GAL · BDF2 · tighter | 38/38 | 8.6e-04, 2.1e-04, 5.1e-05, 1.3e-05 | 2e-13, 3e-13, 3e-13, 3e-13 | QQQQ | 2.05, 2.02, 2.01 | 2.03 | [2.01, 2.06] | 0.000 | 4-point fit |
| 2D | R128 · GAL · CN · prod | 38/38 | 1.9e-04, 4.6e-05, 1.2e-05, 2.9e-06 | 2e-10, 2e-10, 6e-11, 4e-12 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [2.00, 2.00] | 0.000 | 4-point fit |
| 2D | R128 · GAL · CN · tight | 38/38 | 1.9e-04, 4.6e-05, 1.2e-05, 2.9e-06 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [2.00, 2.00] | 0.000 | 4-point fit |
| 2D | R128 · GAL · CN · tighter | 38/38 | 1.9e-04, 4.6e-05, 1.2e-05, 2.9e-06 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [2.00, 2.00] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · BDF2 · prod | 38/38 | 9.1e-04, 2.3e-04, 7.6e-05, 3.9e-05 | 5e-06, 1e-05, 1e-05, 1e-05 | QQ·· | 1.83, 1.47, 1.05 | 1.99 | [1.68, 2.06] | 0.015 | two-point slope |
| 2D | R128 · LSPG · BDF2 · tight | 38/38 | 9.0e-04, 2.3e-04, 7.7e-05, 3.7e-05 | 2e-09, 2e-09, 1e-09, 1e-10 | QQQQ | 1.82, 1.43, 1.12 | 1.54 | [1.40, 1.80] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · BDF2 · tighter | 37/38 | 9.1e-04, 2.4e-04, 7.8e-05, 3.7e-05 | 2e-09, 2e-09, 1e-09, 1e-10 | QQQQ | 1.82, 1.42, 1.11 | 1.55 | [1.39, 1.82] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · BE · prod | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.5e-04 | 5e-06, 9e-06, 9e-06, 8e-06 | QQQQ | 0.95, 0.97, 0.98 | 0.96 | [0.95, 0.98] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · BE · tight | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.5e-04 | 2e-09, 3e-09, 3e-09, 7e-11 | QQQQ | 0.95, 0.97, 0.99 | 0.97 | [0.95, 0.98] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · BE · tighter | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.5e-04 | 2e-09, 3e-09, 3e-09, 7e-11 | QQQQ | 0.95, 0.97, 0.99 | 0.97 | [0.95, 0.98] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · CNR · prod | 38/38 | 1.4e-03, 3.8e-04, 1.1e-04, 3.7e-05 | 6e-06, 1e-05, 1e-05, 9e-06 | QQ·· | 1.87, 1.70, 1.35 | 1.91 | [1.68, 1.95] | 0.000 | two-point slope |
| 2D | R128 · LSPG · CNR · tight | 38/38 | 1.4e-03, 3.8e-04, 1.0e-04, 3.4e-05 | 2e-09, 2e-09, 1e-09, 2e-10 | QQQQ | 1.87, 1.73, 1.42 | 1.81 | [1.60, 1.88] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · CNR · tighter | 38/38 | 1.4e-03, 3.8e-04, 1.0e-04, 3.4e-05 | 2e-09, 2e-09, 1e-09, 2e-10 | QQQQ | 1.87, 1.73, 1.42 | 1.81 | [1.60, 1.88] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · CN · prod | 38/38 | 2.2e-04, 9.0e-05, 4.8e-05, 2.7e-05 | 6e-06, 1e-05, 1e-05, 9e-06 | Q··· | 1.08, 0.91, 0.97 | — | — | 0.802 | insufficient qualified pairs |
| 2D | R128 · LSPG · CN · tight | 38/38 | 2.2e-04, 8.7e-05, 4.9e-05, 2.5e-05 | 2e-09, 2e-09, 1e-09, 8e-11 | QQQQ | 1.12, 0.92, 0.94 | 1.02 | [0.92, 1.32] | 0.000 | 4-point fit |
| 2D | R128 · LSPG · CN · tighter | 38/38 | 2.2e-04, 8.7e-05, 4.9e-05, 2.5e-05 | 2e-09, 2e-09, 1e-09, 8e-11 | QQQQ | 1.12, 0.92, 0.94 | 1.02 | [0.92, 1.32] | 0.000 | 4-point fit |
| 2D | R256 · GAL · BDF2 · prod | 38/38 | 8.8e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 1e-10, 1e-10, 5e-11, 2e-11 | QQQQ | 2.05, 2.03, 2.01 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R256 · GAL · BDF2 · tight | 38/38 | 8.8e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.05, 2.03, 2.01 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R256 · GAL · BDF2 · tighter | 38/38 | 8.8e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.05, 2.03, 2.01 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R256 · GAL · CN · prod | 38/38 | 1.9e-04, 4.9e-05, 1.2e-05, 3.0e-06 | 1e-10, 1e-10, 4e-11, 2e-11 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [2.00, 2.02] | 0.000 | 4-point fit |
| 2D | R256 · GAL · CN · tight | 38/38 | 1.9e-04, 4.9e-05, 1.2e-05, 3.0e-06 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [2.00, 2.02] | 0.000 | 4-point fit |
| 2D | R256 · GAL · CN · tighter | 38/38 | 1.9e-04, 4.9e-05, 1.2e-05, 3.0e-06 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [2.00, 2.02] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · BDF2 · prod | 38/38 | 8.9e-04, 2.2e-04, 5.6e-05, 1.5e-05 | 1e-06, 4e-06, 6e-06, 6e-06 | QQ·· | 2.02, 1.92, 1.66 | 2.01 | [1.95, 2.08] | 0.000 | two-point slope |
| 2D | R256 · LSPG · BDF2 · tight | 38/38 | 8.9e-04, 2.2e-04, 5.6e-05, 1.6e-05 | 5e-10, 5e-10, 4e-10, 4e-11 | QQQQ | 2.02, 1.95, 1.68 | 1.95 | [1.79, 2.01] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · BDF2 · tighter | 38/38 | 8.9e-04, 2.2e-04, 5.6e-05, 1.6e-05 | 5e-10, 5e-10, 4e-10, 4e-11 | QQQQ | 2.02, 1.95, 1.68 | 1.95 | [1.79, 2.01] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · BE · prod | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 9e-07, 3e-06, 3e-06, 3e-06 | QQQQ | 0.95, 0.98, 0.99 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · BE · tight | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 4e-10, 4e-10, 3e-10, 4e-11 | QQQQ | 0.95, 0.97, 0.99 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · BE · tighter | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 4e-10, 4e-10, 3e-10, 4e-11 | QQQQ | 0.95, 0.97, 0.99 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · CNR · prod | 38/38 | 1.4e-03, 3.6e-04, 9.1e-05, 2.4e-05 | 1e-06, 3e-06, 3e-06, 3e-06 | QQQ· | 1.95, 1.98, 1.77 | 1.98 | [1.92, 2.01] | 0.000 | 3-point fit |
| 2D | R256 · LSPG · CNR · tight | 38/38 | 1.4e-03, 3.6e-04, 9.2e-05, 2.5e-05 | 6e-10, 6e-10, 3e-10, 4e-11 | QQQQ | 1.95, 1.96, 1.91 | 1.95 | [1.87, 1.98] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · CNR · tighter | 38/38 | 1.4e-03, 3.6e-04, 9.2e-05, 2.5e-05 | 6e-10, 6e-10, 3e-10, 4e-11 | QQQQ | 1.95, 1.96, 1.91 | 1.95 | [1.87, 1.98] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · CN · prod | 38/38 | 2.0e-04, 5.6e-05, 1.7e-05, 7.7e-06 | 2e-06, 4e-06, 4e-06, 3e-06 | QQ·· | 1.81, 1.23, 1.17 | 1.81 | [1.52, 1.99] | 0.042 | two-point slope |
| 2D | R256 · LSPG · CN · tight | 38/38 | 2.0e-04, 5.6e-05, 1.7e-05, 5.8e-06 | 5e-10, 5e-10, 4e-10, 4e-11 | QQQQ | 1.80, 1.46, 1.07 | 1.70 | [1.35, 1.81] | 0.000 | 4-point fit |
| 2D | R256 · LSPG · CN · tighter | 38/38 | 2.0e-04, 5.6e-05, 1.7e-05, 5.8e-06 | 5e-10, 5e-10, 4e-10, 4e-11 | QQQQ | 1.80, 1.46, 1.07 | 1.70 | [1.35, 1.81] | 0.000 | 4-point fit |
| 2D | R384 · GAL · BDF2 · prod | 38/38 | 8.8e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 1e-10, 1e-10, 6e-11, 2e-11 | QQQQ | 2.05, 2.02, 2.02 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R384 · GAL · BDF2 · tight | 38/38 | 8.8e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.05, 2.02, 2.02 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R384 · GAL · BDF2 · tighter | 38/38 | 8.8e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.05, 2.02, 2.02 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R384 · GAL · CN · prod | 38/38 | 1.9e-04, 4.9e-05, 1.2e-05, 3.0e-06 | 9e-11, 9e-11, 4e-11, 1e-11 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [1.99, 2.07] | 0.000 | 4-point fit |
| 2D | R384 · GAL · CN · tight | 38/38 | 1.9e-04, 4.9e-05, 1.2e-05, 3.0e-06 | 2e-13, 2e-13, 2e-13, 2e-13 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [1.99, 2.07] | 0.000 | 4-point fit |
| 2D | R384 · GAL · CN · tighter | 38/38 | 1.9e-04, 4.9e-05, 1.2e-05, 3.0e-06 | 2e-13, 2e-13, 2e-13, 2e-13 | QQQQ | 2.00, 2.00, 2.00 | 2.00 | [1.99, 2.07] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · BDF2 · prod | 38/38 | 8.8e-04, 2.2e-04, 5.5e-05, 1.4e-05 | 1e-06, 3e-06, 6e-06, 6e-06 | QQ·· | 2.02, 1.98, 1.78 | 2.03 | [1.96, 2.10] | 0.000 | two-point slope |
| 2D | R384 · LSPG · BDF2 · tight | 38/38 | 8.9e-04, 2.2e-04, 5.5e-05, 1.4e-05 | 3e-10, 3e-10, 1e-10, 2e-11 | QQQQ | 2.02, 1.99, 1.83 | 1.98 | [1.83, 2.03] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · BDF2 · tighter | 38/38 | 8.9e-04, 2.2e-04, 5.5e-05, 1.4e-05 | 3e-10, 3e-10, 1e-10, 2e-11 | QQQQ | 2.02, 1.99, 1.83 | 1.98 | [1.83, 2.03] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · BE · prod | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 6e-07, 3e-06, 3e-06, 3e-06 | QQQQ | 0.95, 0.98, 0.98 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · BE · tight | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 3e-10, 3e-10, 1e-10, 2e-11 | QQQQ | 0.95, 0.97, 0.99 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · BE · tighter | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 3e-10, 3e-10, 1e-10, 2e-11 | QQQQ | 0.95, 0.97, 0.99 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · CNR · prod | 38/38 | 1.4e-03, 3.6e-04, 9.0e-05, 2.3e-05 | 9e-07, 4e-06, 4e-06, 4e-06 | QQQ· | 1.96, 1.99, 1.87 | 1.99 | [1.92, 2.01] | 0.000 | 3-point fit |
| 2D | R384 · LSPG · CNR · tight | 38/38 | 1.4e-03, 3.6e-04, 9.2e-05, 2.4e-05 | 4e-10, 4e-10, 1e-10, 2e-11 | QQQQ | 1.95, 1.97, 1.96 | 1.96 | [1.90, 1.98] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · CNR · tighter | 38/38 | 1.4e-03, 3.6e-04, 9.2e-05, 2.4e-05 | 4e-10, 4e-10, 1e-10, 2e-11 | QQQQ | 1.95, 1.97, 1.96 | 1.96 | [1.90, 1.98] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · CN · prod | 38/38 | 1.9e-04, 5.2e-05, 1.7e-05, 6.0e-06 | 1e-06, 4e-06, 4e-06, 4e-06 | QQ·· | 1.92, 1.33, 1.24 | 1.90 | [1.63, 2.23] | 0.039 | two-point slope |
| 2D | R384 · LSPG · CN · tight | 38/38 | 2.0e-04, 5.2e-05, 1.6e-05, 5.5e-06 | 4e-10, 4e-10, 1e-10, 2e-11 | QQQQ | 1.93, 1.57, 1.17 | 1.72 | [1.49, 1.87] | 0.000 | 4-point fit |
| 2D | R384 · LSPG · CN · tighter | 38/38 | 2.0e-04, 5.2e-05, 1.6e-05, 5.5e-06 | 4e-10, 4e-10, 1e-10, 2e-11 | QQQQ | 1.93, 1.57, 1.17 | 1.72 | [1.49, 1.87] | 0.000 | 4-point fit |
| 2D | R512 · GAL · BDF2 · prod | 38/38 | 8.9e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 9e-11, 9e-11, 5e-11, 1e-11 | QQQQ | 2.05, 2.03, 2.01 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R512 · GAL · BDF2 · tight | 38/38 | 8.9e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.05, 2.03, 2.01 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R512 · GAL · BDF2 · tighter | 38/38 | 8.9e-04, 2.1e-04, 5.2e-05, 1.3e-05 | 2e-13, 3e-13, 3e-13, 2e-13 | QQQQ | 2.05, 2.03, 2.01 | 2.03 | [2.01, 2.07] | 0.000 | 4-point fit |
| 2D | R512 · GAL · CN · prod | 38/38 | 2.5e-04, 5.0e-05, 1.3e-05, 3.1e-06 | 8e-11, 8e-11, 5e-11, 1e-11 | QQQQ | 2.00, 2.00, 2.00 | 2.10 | [1.99, 2.18] | 0.000 | 4-point fit |
| 2D | R512 · GAL · CN · tight | 38/38 | 2.5e-04, 5.0e-05, 1.3e-05, 3.1e-06 | 2e-13, 2e-13, 2e-13, 2e-13 | QQQQ | 2.00, 2.00, 2.00 | 2.10 | [1.99, 2.18] | 0.000 | 4-point fit |
| 2D | R512 · GAL · CN · tighter | 38/38 | 2.5e-04, 5.0e-05, 1.3e-05, 3.1e-06 | 2e-13, 2e-13, 2e-13, 2e-13 | QQQQ | 2.00, 2.00, 2.00 | 2.10 | [1.99, 2.18] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · BDF2 · prod | 38/38 | 8.9e-04, 2.2e-04, 5.6e-05, 1.6e-05 | 9e-07, 4e-06, 7e-06, 7e-06 | QQ·· | 2.02, 1.95, 1.59 | 2.01 | [1.89, 2.08] | 0.000 | two-point slope |
| 2D | R512 · LSPG · BDF2 · tight | 38/38 | 8.9e-04, 2.2e-04, 5.6e-05, 1.6e-05 | 5e-10, 5e-10, 1e-10, 3e-11 | QQQQ | 2.02, 1.95, 1.63 | 1.93 | [1.75, 1.99] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · BDF2 · tighter | 38/38 | 8.9e-04, 2.2e-04, 5.6e-05, 1.6e-05 | 5e-10, 5e-10, 1e-10, 3e-11 | QQQQ | 2.02, 1.95, 1.63 | 1.93 | [1.75, 1.99] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · BE · prod | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 6e-07, 3e-06, 5e-06, 5e-06 | QQQQ | 0.95, 0.98, 0.98 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · BE · tight | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 5e-10, 5e-10, 1e-10, 2e-11 | QQQQ | 0.95, 0.97, 0.99 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · BE · tighter | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.4e-04 | 5e-10, 5e-10, 1e-10, 2e-11 | QQQQ | 0.95, 0.97, 0.99 | 0.97 | [0.96, 0.98] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · CNR · prod | 38/38 | 1.4e-03, 3.6e-04, 9.3e-05, 2.5e-05 | 1e-06, 5e-06, 5e-06, 5e-06 | QQQ· | 1.95, 1.98, 1.66 | 1.96 | [1.86, 2.00] | 0.000 | 3-point fit |
| 2D | R512 · LSPG · CNR · tight | 38/38 | 1.4e-03, 3.6e-04, 9.5e-05, 2.5e-05 | 6e-10, 6e-10, 8e-11, 2e-11 | QQQQ | 1.95, 1.96, 1.88 | 1.94 | [1.84, 1.98] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · CNR · tighter | 38/38 | 1.4e-03, 3.6e-04, 9.5e-05, 2.5e-05 | 6e-10, 6e-10, 8e-11, 2e-11 | QQQQ | 1.95, 1.96, 1.88 | 1.94 | [1.84, 1.98] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · CN · prod | 38/38 | 2.6e-04, 5.5e-05, 2.0e-05, 9.3e-06 | 1e-06, 5e-06, 5e-06, 5e-06 | QQ·· | 1.84, 1.12, 1.06 | 2.22 | [1.77, 2.53] | 0.354 | two-point slope |
| 2D | R512 · LSPG · CN · tight | 38/38 | 2.6e-04, 5.5e-05, 1.9e-05, 8.4e-06 | 5e-10, 5e-10, 9e-11, 2e-11 | QQQQ | 1.85, 1.33, 0.98 | 1.63 | [1.41, 1.78] | 0.000 | 4-point fit |
| 2D | R512 · LSPG · CN · tighter | 38/38 | 2.6e-04, 5.5e-05, 1.9e-05, 8.4e-06 | 5e-10, 5e-10, 9e-11, 2e-11 | QQQQ | 1.85, 1.33, 0.98 | 1.63 | [1.41, 1.78] | 0.000 | 4-point fit |
| 3D | W1024 · ad-LSPG · BE · tight | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 1e-10, 3e-10, 3e-10 | QQQ | 0.92, 0.96 | 0.93 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W1024 · ad-LSPG · BE · tighter | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 1e-10, 3e-10, 3e-10 | QQQ | 0.92, 0.96 | 0.93 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W1024 · ad-LSPG · CN · tight | 64/64 | 5.4e-04, 1.3e-04, 3.5e-05 | 1e-10, 2e-10, 2e-10 | QQQ | 2.00, 1.99 | 1.97 | [1.91, 2.01] | 0.000 | 3-point fit |
| 3D | W1024 · ad-LSPG · CN · tighter | 64/64 | 5.4e-04, 1.3e-04, 3.5e-05 | 1e-10, 2e-10, 2e-10 | QQQ | 2.00, 1.99 | 1.97 | [1.91, 2.01] | 0.000 | 3-point fit |
| 3D | W1024 · fs · BE · K1 | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 0e+00, 0e+00, 0e+00 | QQQ | 0.92, 0.96 | 0.93 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W1024 · fs · CN · K1 | 64/64 | 5.4e-04, 1.3e-04, 3.5e-05 | 0e+00, 0e+00, 0e+00 | QQQ | 2.00, 1.99 | 1.98 | [1.92, 2.00] | 0.000 | 3-point fit |
| 3D | W256 · ad-LSPG · BE · tight | 64/64 | 7.4e-03, 4.0e-03, 2.1e-03 | 9e-10, 3e-09, 3e-09 | QQQ | 0.91, 0.95 | 0.92 | [0.90, 0.95] | 0.000 | 3-point fit |
| 3D | W256 · ad-LSPG · BE · tighter | 64/64 | 7.4e-03, 4.0e-03, 2.1e-03 | 9e-10, 3e-09, 3e-09 | QQQ | 0.91, 0.95 | 0.92 | [0.90, 0.95] | 0.000 | 3-point fit |
| 3D | W256 · ad-LSPG · CN · tight | 64/64 | 5.1e-04, 1.5e-04, 4.6e-05 | 1e-09, 1e-09, 1e-09 | QQQ | 1.83, 1.35 | 1.73 | [1.39, 1.92] | 0.000 | 3-point fit |
| 3D | W256 · ad-LSPG · CN · tighter | 64/64 | 5.1e-04, 1.5e-04, 4.6e-05 | 1e-09, 1e-09, 1e-09 | QQQ | 1.83, 1.35 | 1.73 | [1.39, 1.92] | 0.000 | 3-point fit |
| 3D | W256 · fs · BE · K1 | 64/64 | 7.4e-03, 4.0e-03, 2.1e-03 | 0e+00, 0e+00, 0e+00 | QQQ | 0.91, 0.96 | 0.92 | [0.90, 0.95] | 0.000 | 3-point fit |
| 3D | W256 · fs · CN · K1 | 64/64 | 5.1e-04, 1.5e-04, 5.1e-05 | 0e+00, 0e+00, 0e+00 | QQQ | 1.87, 1.16 | 1.67 | [1.36, 1.90] | 0.000 | 3-point fit |
| 3D | W512 · ad-LSPG · BE · tight | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 4e-10, 1e-09, 1e-09 | QQQ | 0.92, 0.96 | 0.92 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W512 · ad-LSPG · BE · tighter | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 4e-10, 1e-09, 1e-09 | QQQ | 0.92, 0.96 | 0.92 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W512 · ad-LSPG · CN · tight | 64/64 | 5.3e-04, 1.4e-04, 3.9e-05 | 6e-10, 6e-10, 5e-10 | QQQ | 1.99, 1.93 | 1.89 | [1.81, 2.00] | 0.000 | 3-point fit |
| 3D | W512 · ad-LSPG · CN · tighter | 64/64 | 5.3e-04, 1.4e-04, 3.9e-05 | 6e-10, 6e-10, 5e-10 | QQQ | 1.99, 1.93 | 1.89 | [1.81, 2.00] | 0.000 | 3-point fit |
| 3D | W512 · fs · BE · K1 | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 0e+00, 0e+00, 0e+00 | QQQ | 0.92, 0.96 | 0.92 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W512 · fs · CN · K1 | 64/64 | 5.3e-04, 1.4e-04, 4.0e-05 | 0e+00, 0e+00, 0e+00 | QQQ | 1.99, 1.95 | 1.86 | [1.73, 2.00] | 0.000 | 3-point fit |
| 3D | W768 · ad-LSPG · BE · tight | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 2e-10, 5e-10, 5e-10 | QQQ | 0.92, 0.96 | 0.93 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W768 · ad-LSPG · BE · tighter | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 2e-10, 5e-10, 5e-10 | QQQ | 0.92, 0.96 | 0.93 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W768 · ad-LSPG · CN · tight | 64/64 | 5.4e-04, 1.4e-04, 3.6e-05 | 3e-10, 3e-10, 3e-10 | QQQ | 2.00, 1.97 | 1.96 | [1.87, 2.01] | 0.000 | 3-point fit |
| 3D | W768 · ad-LSPG · CN · tighter | 64/64 | 5.4e-04, 1.4e-04, 3.6e-05 | 3e-10, 3e-10, 3e-10 | QQQ | 2.00, 1.97 | 1.96 | [1.87, 2.01] | 0.000 | 3-point fit |
| 3D | W768 · fs · BE · K1 | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 0e+00, 0e+00, 0e+00 | QQQ | 0.92, 0.96 | 0.93 | [0.91, 0.95] | 0.000 | 3-point fit |
| 3D | W768 · fs · CN · K1 | 64/64 | 5.4e-04, 1.4e-04, 3.6e-05 | 0e+00, 0e+00, 0e+00 | QQQ | 2.00, 1.99 | 1.96 | [1.87, 2.01] | 0.000 | 3-point fit |

3D fixed-sweep against adaptive LSPG-tight at the same scheme and step (method difference, not contamination):

| setting · scheme · K | $\Delta t$ | median distance | worst distance |
|---|---|---|---|
| W1024 · BE · K1 | 0.00125, 0.0025, 0.005, 0.01 | 1.4e-07, 3.2e-08, 2.3e-07, 1.3e-06 | 5.6e-05, 5.9e-06, 6.9e-06, 3.0e-05 |
| W1024 · CN · K1 | 0.00125, 0.0025, 0.005, 0.01 | 1.4e-07, 4.3e-08, 1.6e-07, 1.6e-06 | 5.4e-05, 5.1e-06, 1.9e-05, 1.4e-04 |
| W256 · BE · K1 | 0.00125, 0.0025, 0.005, 0.01 | 6.0e-06, 1.4e-06, 8.1e-07, 4.5e-06 | 6.9e-05, 1.0e-04, 4.2e-05, 6.8e-05 |
| W256 · CN · K1 | 0.00125, 0.0025, 0.005, 0.01 | 5.2e-06, 1.0e-06, 2.4e-06, 7.5e-06 | 7.3e-05, 1.3e-04, 3.4e-05, 6.4e-05 |
| W512 · BE · K1 | 0.00125, 0.0025, 0.005, 0.01 | 4.6e-07, 3.0e-07, 2.3e-07, 2.0e-06 | 3.8e-05, 1.3e-05, 3.1e-05, 3.7e-05 |
| W512 · CN · K1 | 0.00125, 0.0025, 0.005, 0.01 | 3.7e-07, 6.5e-07, 6.3e-07, 2.9e-06 | 4.7e-05, 2.6e-05, 1.7e-05, 9.5e-05 |
| W768 · BE · K1 | 0.00125, 0.0025, 0.005, 0.01 | 2.0e-07, 4.7e-08, 2.3e-07, 1.7e-06 | 5.3e-05, 9.3e-06, 6.9e-06, 3.6e-05 |
| W768 · CN · K1 | 0.00125, 0.0025, 0.005, 0.01 | 1.5e-07, 3.7e-07, 4.5e-07, 2.3e-06 | 5.6e-05, 5.1e-06, 1.8e-05, 1.2e-04 |

## Q4. Width floor and total error against $\Delta t$

Floor = median E0 error of Galerkin-BDF2 with a tight solve at $\Delta t_0/16$. Registered time-convergence criterion: it differs from the $\Delta t_0/8$ anchor by less than 1% of itself. The residual time error is the conditional Richardson estimate $d/3$ from the distance $d$ between the two anchors (valid if the anchors are in the asymptotic second-order range).

| dim | $R'$ | $M$ | cases | median floor | worst floor | change vs $\Delta t_0/8$ | time-converged | anchor distance | residual estimate / floor |
|---|---|---|---|---|---|---|---|---|---|
| 2D | 128 | 512 | 38 | 0.414% | 5.64% | 0.012% | yes | 1.27e-05 | 0.1% |
| 2D | 256 | 1024 | 38 | 0.091% | 2.72% | 0.026% | yes | 1.29e-05 | 0.47% |
| 2D | 384 | 1536 | 38 | 0.034% | 1.84% | 0.019% | yes | 1.29e-05 | 1.3% |
| 2D | 512 | 2048 | 38 | 0.0564% | 2.31% | 0.032% | yes | 1.29e-05 | 0.77% |
| 3D | 256 | 1027 | 64 | 0.566% | 6.73% | 0.036% | yes | 4.40e-05 | 0.26% |
| 3D | 512 | 2052 | 64 | 0.167% | 6.09% | 0.3% | yes | 4.44e-05 | 0.88% |
| 3D | 768 | 3076 | 64 | 0.0878% | 8.4% | 0.19% | yes | 4.47e-05 | 1.7% |
| 3D | 1024 | 4097 | 64 | 0.0677% | 6.47% | 0.56% | yes | 4.47e-05 | 2.2% |

| dim | $R'$ | median floor | rate (all widths) | 95% CI | pairwise rates | rate up to minimum (descriptive) | 95% CI |
|---|---|---|---|---|---|---|---|
| 2D | 128, 256, 384, 512 | 0.414%, 0.091%, 0.034%, 0.0564% | -1.65 | [-1.823, -1.337] | -2.19, -2.43, 1.76 | -2.27 | [-2.442, -1.908] |
| 3D | 256, 512, 768, 1024 | 0.566%, 0.167%, 0.0878%, 0.0677% | -1.57 | [-1.701, -1.398] | -1.76, -1.59, -0.90 | — | — |

Rates are conditional on each setting's test count M and quadrature rule (A1.6, A2.7). $M$ is the number of test functions ($M\ge4R'$; 3D completes eigenvalue shells). Archived floors; validity flags are not archived in those score files.

2D total E0 error against $\Delta t$, new runs (driver-valid rollouts only; 1 invalid rollouts excluded):

| arm | $\Delta t$ | median error | worst error | cases |
|---|---|---|---|---|
| R128 · GAL · BDF2 · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.414%, 0.414%, 0.4142%, 0.4154%, 0.435% | 5.64%, 5.64%, 5.64%, 5.64%, 5.62% | 38 |
| R128 · GAL · BDF2 · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.414%, 0.414%, 0.4142%, 0.4154%, 0.435% | 5.64%, 5.64%, 5.64%, 5.64%, 5.62% | 38 |
| R128 · GAL · CN · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.414%, 0.414%, 0.4142%, 0.4148%, 0.4173% | 5.64%, 5.64%, 5.64%, 5.64%, 5.65% | 38 |
| R128 · GAL · CN · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.414%, 0.414%, 0.4142%, 0.4148%, 0.4173% | 5.64%, 5.64%, 5.64%, 5.64%, 5.65% | 38 |
| R128 · LSPG · BDF2 · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.4134%, 0.4129%, 0.4128%, 0.4131%, 0.4335% | 5.6%, 5.55%, 5.47%, 5.33%, 5.1% | 38 |
| R128 · LSPG · BDF2 · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.4135%, 0.4132%, 0.4128%, 0.4131%, 0.4335% | 5.6%, 5.55%, 5.47%, 5.33%, 5.1% | 38 |
| R128 · LSPG · BE · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.411%, 0.4243%, 0.4643%, 0.5821%, 1.095% | 5.47%, 5.31%, 5.08%, 4.81%, 4.84% | 38 |
| R128 · LSPG · BE · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.4111%, 0.4242%, 0.4643%, 0.5822%, 1.095% | 5.47%, 5.31%, 5.08%, 4.81%, 4.84% | 38 |
| R128 · LSPG · CNR · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.4135%, 0.4131%, 0.4122%, 0.4107%, 0.4505% | 5.61%, 5.57%, 5.51%, 5.39%, 5.2% | 38 |
| R128 · LSPG · CNR · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.4136%, 0.4132%, 0.4123%, 0.4107%, 0.4505% | 5.61%, 5.57%, 5.51%, 5.39%, 5.2% | 38 |
| R128 · LSPG · CN · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.4136%, 0.4133%, 0.413%, 0.4129%, 0.4146% | 5.61%, 5.57%, 5.51%, 5.4%, 5.22% | 38 |
| R128 · LSPG · CN · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.4136%, 0.4134%, 0.413%, 0.4129%, 0.4146% | 5.61%, 5.57%, 5.51%, 5.4%, 5.22% | 38 |
| R256 · GAL · BDF2 · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09095%, 0.09098%, 0.09127%, 0.09577%, 0.141% | 2.72%, 2.72%, 2.72%, 2.72%, 2.71% | 38 |
| R256 · GAL · BDF2 · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09095%, 0.09098%, 0.09127%, 0.09577%, 0.141% | 2.72%, 2.72%, 2.72%, 2.72%, 2.71% | 38 |
| R256 · GAL · CN · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09096%, 0.09098%, 0.09109%, 0.09177%, 0.0981% | 2.72%, 2.72%, 2.72%, 2.72%, 2.72% | 38 |
| R256 · GAL · CN · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09096%, 0.09098%, 0.09109%, 0.09177%, 0.0981% | 2.72%, 2.72%, 2.72%, 2.72%, 2.72% | 38 |
| R256 · LSPG · BDF2 · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09116%, 0.09149%, 0.09233%, 0.09764%, 0.1405% | 2.69%, 2.67%, 2.63%, 2.57%, 2.48% | 38 |
| R256 · LSPG · BDF2 · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09121%, 0.0915%, 0.09234%, 0.09765%, 0.1406% | 2.69%, 2.67%, 2.63%, 2.57%, 2.48% | 38 |
| R256 · LSPG · BE · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.1052%, 0.1518%, 0.2676%, 0.5167%, 0.9827% | 2.62%, 2.56%, 2.49%, 2.59%, 3.32% | 38 |
| R256 · LSPG · BE · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.1052%, 0.1518%, 0.2676%, 0.5167%, 0.9828% | 2.62%, 2.56%, 2.49%, 2.59%, 3.32% | 38 |
| R256 · LSPG · CNR · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09112%, 0.09131%, 0.09244%, 0.1039%, 0.2086% | 2.7%, 2.68%, 2.65%, 2.59%, 2.52% | 38 |
| R256 · LSPG · CNR · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09112%, 0.09131%, 0.09244%, 0.1039%, 0.2086% | 2.7%, 2.68%, 2.65%, 2.59%, 2.52% | 38 |
| R256 · LSPG · CN · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09115%, 0.09134%, 0.09187%, 0.09327%, 0.1006% | 2.7%, 2.68%, 2.65%, 2.6%, 2.52% | 38 |
| R256 · LSPG · CN · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.09115%, 0.09137%, 0.09187%, 0.09328%, 0.1007% | 2.7%, 2.68%, 2.65%, 2.6%, 2.52% | 38 |
| R384 · GAL · BDF2 · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.03397%, 0.03398%, 0.03465%, 0.04935%, 0.1244% | 1.84%, 1.84%, 1.84%, 1.84%, 1.88% | 38 |
| R384 · GAL · BDF2 · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.03397%, 0.03398%, 0.03465%, 0.04935%, 0.1244% | 1.84%, 1.84%, 1.84%, 1.84%, 1.88% | 38 |
| R384 · GAL · CN · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.03398%, 0.03398%, 0.03401%, 0.03475%, 0.04948% | 1.84%, 1.84%, 1.84%, 1.84%, 1.85% | 38 |
| R384 · GAL · CN · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.03398%, 0.03398%, 0.03401%, 0.03475%, 0.04948% | 1.84%, 1.84%, 1.84%, 1.84%, 1.85% | 38 |
| R384 · LSPG · BDF2 · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.03401%, 0.03402%, 0.03473%, 0.05019%, 0.1244% | 1.83%, 1.83%, 1.81%, 1.78%, 1.74% | 38 |
| R384 · LSPG · BDF2 · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.03399%, 0.03402%, 0.03473%, 0.0502%, 0.1244% | 1.83%, 1.82%, 1.81%, 1.78%, 1.74% | 38 |
| R384 · LSPG · BE · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.07802%, 0.1326%, 0.2634%, 0.5061%, 0.978% | 1.77%, 1.72%, 1.73%, 1.99%, 3.01% | 38 |
| R384 · LSPG · BE · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.07801%, 0.1326%, 0.2634%, 0.5061%, 0.978% | 1.77%, 1.73%, 1.73%, 1.99%, 3.01% | 38 |
| R384 · LSPG · CNR · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.034%, 0.03418%, 0.03673%, 0.06684%, 0.1979% | 1.84%, 1.82%, 1.82%, 1.8%, 1.78% | 38 |
| R384 · LSPG · CNR · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.034%, 0.03415%, 0.03673%, 0.06683%, 0.1979% | 1.83%, 1.83%, 1.82%, 1.8%, 1.78% | 38 |
| R384 · LSPG · CN · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.034%, 0.03401%, 0.03407%, 0.0349%, 0.05075% | 1.84%, 1.82%, 1.82%, 1.8%, 1.78% | 38 |
| R384 · LSPG · CN · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.03399%, 0.03401%, 0.03407%, 0.0349%, 0.0508% | 1.83%, 1.83%, 1.82%, 1.8%, 1.78% | 38 |
| R512 · GAL · BDF2 · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05636%, 0.05638%, 0.0565%, 0.06055%, 0.1266% | 2.31%, 2.31%, 2.32%, 2.34%, 2.39% | 38 |
| R512 · GAL · BDF2 · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05636%, 0.05638%, 0.0565%, 0.06055%, 0.1266% | 2.31%, 2.31%, 2.32%, 2.34%, 2.39% | 38 |
| R512 · GAL · CN · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05636%, 0.05637%, 0.05641%, 0.05664%, 0.07529% | 2.31%, 2.31%, 2.32%, 2.32%, 2.35% | 38 |
| R512 · GAL · CN · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05636%, 0.05637%, 0.05641%, 0.05664%, 0.07529% | 2.31%, 2.31%, 2.32%, 2.32%, 2.35% | 38 |
| R512 · LSPG · BDF2 · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05659%, 0.05667%, 0.05705%, 0.06221%, 0.1264% | 2.29%, 2.27%, 2.24%, 2.21%, 2.21% | 38 |
| R512 · LSPG · BDF2 · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05653%, 0.05669%, 0.05705%, 0.06221%, 0.1264% | 2.29%, 2.27%, 2.24%, 2.21%, 2.21% | 38 |
| R512 · LSPG · BE · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.08451%, 0.133%, 0.2635%, 0.5105%, 0.9795% | 2.2%, 2.12%, 2.08%, 2.19%, 3.09% | 38 |
| R512 · LSPG · BE · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.0845%, 0.1329%, 0.2635%, 0.5105%, 0.9795% | 2.2%, 2.12%, 2.08%, 2.19%, 3.09% | 38 |
| R512 · LSPG · CNR · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05647%, 0.05659%, 0.05689%, 0.07101%, 0.1993% | 2.29%, 2.27%, 2.25%, 2.21%, 2.17% | 38 |
| R512 · LSPG · CNR · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05648%, 0.05659%, 0.05689%, 0.071%, 0.1992% | 2.3%, 2.28%, 2.25%, 2.21%, 2.17% | 38 |
| R512 · LSPG · CN · prod | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05648%, 0.0566%, 0.05685%, 0.05719%, 0.06542% | 2.29%, 2.27%, 2.25%, 2.21%, 2.17% | 38 |
| R512 · LSPG · CN · tight | 0.0003125, 0.000625, 0.00125, 0.0025, 0.005 | 0.05649%, 0.05661%, 0.05685%, 0.0572%, 0.06546% | 2.3%, 2.28%, 2.25%, 2.21%, 2.17% | 38 |

3D total E0 error against $\Delta t$, new runs (driver-valid rollouts only; 0 invalid rollouts excluded):

| arm | $\Delta t$ | median error | worst error | cases |
|---|---|---|---|---|
| W1024 · LSPG · BE · tight | 0.00125, 0.0025, 0.005, 0.01 | 0.2228%, 0.4217%, 0.8111%, 1.53% | 5.79%, 5.28%, 4.68%, 4.59% | 64 |
| W1024 · LSPG · CN · tight | 0.00125, 0.0025, 0.005, 0.01 | 0.068%, 0.06855%, 0.07728%, 0.1203% | 6.32%, 6.18%, 5.94%, 5.58% | 64 |
| W1024 · fs · BE · K1 | 0.00125, 0.0025, 0.005, 0.01 | 0.2228%, 0.4217%, 0.8111%, 1.53% | 5.79%, 5.28%, 4.68%, 4.59% | 64 |
| W1024 · fs · CN · K1 | 0.00125, 0.0025, 0.005, 0.01 | 0.06799%, 0.06855%, 0.0772%, 0.1202% | 6.32%, 6.18%, 5.94%, 5.57% | 64 |
| W256 · LSPG · BE · tight | 0.00125, 0.0025, 0.005, 0.01 | 0.6004%, 0.7634%, 0.9644%, 1.684% | 6.37%, 6.12%, 5.83%, 5.9% | 64 |
| W256 · LSPG · CN · tight | 0.00125, 0.0025, 0.005, 0.01 | 0.5645%, 0.5634%, 0.5624%, 0.5699% | 6.67%, 6.62%, 6.52%, 6.37% | 64 |
| W256 · fs · BE · K1 | 0.00125, 0.0025, 0.005, 0.01 | 0.6005%, 0.7636%, 0.9646%, 1.685% | 6.37%, 6.12%, 5.83%, 5.9% | 64 |
| W256 · fs · CN · K1 | 0.00125, 0.0025, 0.005, 0.01 | 0.5645%, 0.5634%, 0.5624%, 0.5698% | 6.67%, 6.62%, 6.52%, 6.37% | 64 |
| W512 · LSPG · BE · tight | 0.00125, 0.0025, 0.005, 0.01 | 0.2885%, 0.4684%, 0.8518%, 1.574% | 5.65%, 5.31%, 4.89%, 4.86% | 64 |
| W512 · LSPG · CN · tight | 0.00125, 0.0025, 0.005, 0.01 | 0.1673%, 0.1673%, 0.17%, 0.2077% | 6.04%, 6%, 5.92%, 5.8% | 64 |
| W512 · fs · BE · K1 | 0.00125, 0.0025, 0.005, 0.01 | 0.2885%, 0.4684%, 0.8519%, 1.574% | 5.65%, 5.31%, 4.89%, 4.86% | 64 |
| W512 · fs · CN · K1 | 0.00125, 0.0025, 0.005, 0.01 | 0.1673%, 0.1673%, 0.17%, 0.2076% | 6.04%, 6%, 5.92%, 5.8% | 64 |
| W768 · LSPG · BE · tight | 0.00125, 0.0025, 0.005, 0.01 | 0.244%, 0.4286%, 0.8152%, 1.538% | 7.51%, 6.81%, 5.88%, 5.29% | 64 |
| W768 · LSPG · CN · tight | 0.00125, 0.0025, 0.005, 0.01 | 0.08819%, 0.08895%, 0.09511%, 0.1587% | 8.2%, 8.01%, 7.68%, 7.17% | 64 |
| W768 · fs · BE · K1 | 0.00125, 0.0025, 0.005, 0.01 | 0.244%, 0.4286%, 0.8152%, 1.538% | 7.51%, 6.81%, 5.88%, 5.28% | 64 |
| W768 · fs · CN · K1 | 0.00125, 0.0025, 0.005, 0.01 | 0.08819%, 0.08895%, 0.09507%, 0.158% | 8.2%, 8.01%, 7.68%, 7.17% | 64 |

Reproduction of archived arms at identical (arm, $\Delta t$): 80 cells, 3664 case comparisons, worst relative difference 2.43e-12.

## Q5. Cost exponents of the reduced model

2D (p1-scaling, H200): stage medians against $n=L^2$. "Sum" is the sum of the stage medians, not a measured end-to-end latency. "frozen" uses one test-mode list for every mesh; "nominal" uses each mesh's own list.

| configuration | $L$ | evolve time (ms) | $\alpha$ input | $\alpha$ evolve | $\alpha$ decode | $\alpha$ sum |
|---|---|---|---|---|---|---|
| R128 · BE · frozen | 256, 1024, 4096 | 22.1, 22, 21.1 | 0.013 | -0.008 | 0.68 | 0.034 |
| R128 · CNR · frozen | 256, 1024, 4096 | 21.9, 21.9, 21.9 | 0.007 | -0.000 | 0.68 | 0.040 |
| R256 · BE · frozen | 256, 1024, 4096 | 51.7, 51.6, 51.8 | 0.002 | 0.000 | 0.75 | 0.031 |
| R256 · CNR · frozen | 256, 1024, 4096 | 51.2, 51.6, 51.3 | 0.002 | 0.001 | 0.75 | 0.032 |
| R384 · BE · frozen | 256, 1024, 4096 | 87.8, 86.6, 88.3 | -0.001 | 0.001 | 0.79 | 0.028 |
| R384 · BE · nominal | 256, 1024, 4096 | 87.2, 86.6, 87.7 | -0.006 | 0.001 | 0.79 | 0.028 |
| R384 · CNR · frozen | 256, 1024, 4096 | 87.2, 88.7, 87.9 | 0.008 | 0.001 | 0.79 | 0.028 |
| R384 · CNR · nominal | 256, 1024, 4096 | 86.8, 88.7, 88.5 | 0.000 | 0.003 | 0.79 | 0.030 |

3D (speed3d m1, H200), mesh-free query on the scoring lattice. C_old, C_W768, C_W1024 are speed3d's deployed comparators; W_C is speed3d's screening winner against comparator C:

| configuration | $L$ | query time (ms) | $\alpha$ |
|---|---|---|---|
| C_W1024 | 64, 128, 256, 384 | 522, 522, 525, 523 | 0.0007 |
| C_old | 64, 128, 256, 384 | 60.7, 64.9, 61, 61.4 | -0.0013 |
| W_C_W768 | 64, 128, 256, 384 | 28.4, 28.9, 28.7, 28.6 | 0.0009 |
| W_C_old | 64, 128, 256, 384 | 29.2, 31.9, 30.3, 29.7 | 0.0008 |

Per-step kernels against the width $R'$ at fixed test count and quadrature (exponent of time in $R'$; CIs: p1-scaling contract: 10000 resamples, seed 20261017 (jcp-p1-scaling/p1stats.py)):

| dim | kernel | measured exponent | 95% CI | flop-count exponent | byte-count exponent |
|---|---|---|---|---|---|
| 2D | J | 1.08 | [1.081, 1.088] | 1.00 | 1.00 |
| 2D | JTJ | 1.92 | [1.897, 1.955] | 2.00 | 1.16 |
| 2D | N | 1.17 | [1.095, 1.255] | 1.00 | 1.00 |
| 2D | chol | 1.24 | [1.223, 1.244] | 2.97 | 2.00 |
| 3D | J | 1.03 | [1.028, 1.035] | 1.00 | 1.00 |
| 3D | JTJ | 1.33 | [1.314, 1.338] | 2.00 | 1.22 |
| 3D | N | 1.01 | [0.985, 1.036] | 1.00 | 1.00 |
| 3D | chol | 1.03 | [1.031, 1.037] | 2.98 | 2.00 |

3D query time against the number of steps (in-job A–B–A panels, valid panels only; end-to-end query incl. projection, adaptive start and decode):

| arm | steps | median time (ms) | exponent | pairwise |
|---|---|---|---|---|
| W1024 · fs · BE · K1 | 200, 100, 50, 25 | 3.76e+03, 1.89e+03, 965, 530 | 0.945 | 0.99, 0.97, 0.86 |
| W1024 · fs · CN · K1 | 200, 100, 50, 25 | 3.76e+03, 1.89e+03, 963, 527 | 0.948 | 0.99, 0.97, 0.87 |
| W256 · fs · BE · K1 | 200, 100, 50, 25 | 126, 67.6, 34.6, 18.7 | 0.923 | 0.90, 0.97, 0.89 |
| W256 · fs · CN · K1 | 200, 100, 50, 25 | 125, 66.8, 34.2, 18.3 | 0.927 | 0.90, 0.97, 0.90 |
| W512 · fs · BE · K1 | 200, 100, 50, 25 | 503, 253, 130, 70.3 | 0.948 | 0.99, 0.96, 0.89 |
| W512 · fs · CN · K1 | 200, 100, 50, 25 | 504, 253, 129, 70 | 0.952 | 0.99, 0.97, 0.88 |
| W768 · fs · BE · K1 | 200, 100, 50, 25 | 1.14e+03, 552, 282, 156 | 0.958 | 1.05, 0.97, 0.85 |
| W768 · fs · CN · K1 | 200, 100, 50, 25 | 1.15e+03, 552, 280, 157 | 0.958 | 1.05, 0.98, 0.84 |

## Q6. Quadrature convergence

New panel (2D, LSPG-CN, $\Delta t_0/4$, tight): distance to the finest rule against the point count $m$.

| setting | rules | finest | valid cases | median distance to finest | worst distance to finest | slope in $m$ | 95% CI |
|---|---|---|---|---|---|---|---|
| R256 | gauss48, gauss64, gauss96, gauss128, gauss160 | gauss192 | 38/38 | 5.3e-05, 1.2e-05, 1.9e-06, 9.9e-07, 3.3e-07 | 1.4e-03, 6.0e-04, 2.8e-04, 8.8e-05, 4.2e-05 | -2.03 | [-2.353, -1.861] |
| R384 | gauss48, gauss64, gauss96, gauss128, gauss160 | gauss192 | 38/38 | 5.5e-05, 1.1e-05, 1.6e-06, 9.5e-07, 3.7e-07 | 4.3e-03, 1.2e-03, 1.9e-04, 7.8e-05, 3.7e-05 | -2.03 | [-2.441, -1.821] |
| R512 | gauss48, gauss64, gauss96, gauss128, gauss160 | gauss192 | 38/38 | 2.5e-04, 1.5e-05, 4.2e-06, 1.4e-06, 6.1e-07 | 1.2e-02, 1.6e-03, 6.8e-04, 5.5e-04, 2.3e-04 | -2.32 | [-2.879, -1.965] |

Archived evidence (archived P1e quadrature check (jcp-p1-scaling); rollout_bar = registered pass flag):

| setting | rules | $m$ | cases | median distance | worst distance | rollout criterion | worst residual ratio |
|---|---|---|---|---|---|---|---|
| 2d · R256 | gauss64 → gauss96 | 4096 → 9216 | 6 | 8.8e-06 | 4.9e-05 | pass | 5.5e-02 |
| 2d · R256 | gauss64 → gauss128 | 4096 → 16384 | 6 | 8.7e-06 | 4.9e-05 | pass | 5.7e-02 |
| 2d · R256 | gauss128 → gauss160 | 16384 → 25600 | 6 | 5.0e-07 | 1.0e-05 | pass | 8.3e-03 |
| 2d · R256 | gauss160 → gauss192 | 25600 → 36864 | 6 | 2.0e-07 | 2.5e-06 | pass | 3.0e-03 |
| 3d · W512 | gl56 → gl64 | 175616 → 262144 | 6 | 8.8e-10 | 4.4e-06 | pass | 1.2e-04 |
| 3d · W512 | lat32768 → gl56 | 32768 → 175616 | 6 | 1.1e-07 | 1.6e-05 | pass | 3.1e-04 |
| 3d · W512 | lat8192 → lat32768 | 8192 → 32768 | 6 | 1.7e-05 | 4.2e-03 | FAIL | 5.6e-02 |

## Attempts and gates

| attempt | status | job | GPU | gate comparisons | gate worst difference | invalid rollouts |
|---|---|---|---|---|---|---|
| c2oR128 | accepted | 8223091 | NVIDIA A100 80GB PCIe | 61560 | 3.47e-17 | 1/3420 |
| c2oR256 | accepted | 8223092 | NVIDIA A100 80GB PCIe | 65664 | 7.29e-17 | 0/3648 |
| c2oR384 | accepted | 8223093 | NVIDIA A100 80GB PCIe | 65664 | 5.90e-17 | 0/3648 |
| c2oR512 | accepted | 8223097 | NVIDIA A100 80GB PCIe | 65664 | 7.63e-17 | 0/3648 |
| c3fW256 | accepted | 8222997 | NVIDIA H200 | 9600 | 4.16e-17 | 0/1600 |
| c3fW512 | accepted | 8223000 | NVIDIA H200 | 9600 | 5.55e-17 | 0/1600 |
| c3fW768 | accepted | 8223001 | NVIDIA H200 | 9600 | 5.55e-17 | 0/1600 |
| c3fW1024 | accepted | 8223004 | NVIDIA H200 | 9600 | 8.33e-17 | 0/1600 |

## Glossary

- **error $e$**: largest, over the five output times, relative $L^2$ distance between a solution and the E0 reference, normalised by the norm of the initial field, on the scoring lattice.
- **E0 reference**: very fine central-difference + Crank–Nicolson solution (2D up to $8192^2$, 3D up to $512^3$) used as truth.
- **CC, UB**: the two 2D finite-difference solvers of the ladder: CC = central advection + Crank–Nicolson with Rannacher start (second order); UB = sign-upwind advection + backward Euler (first order). Same initial conditions.
- **span model / reduced model**: the trained ordered bank; the solution is a combination of $R'$ bank functions whose coefficients are solved for.
- **width $R'$**: number of bank functions used; the accuracy knob.
- **$M$**: number of test functions in the reduced residual.
- **$m$, quadrature rule**: number of off-mesh quadrature points for the nonlinear term (e.g. gauss96 = $96^2$ points, gl24 = 3D Gauss–Legendre, lat = lattice rule).
- **$h$, $L$, $n$**: grid spacing $h=1/L$ with $L$ cells per direction; $n=L^d$ grid points.
- **$p$, $p_h$**: convergence order in space: error $\propto h^p$.
- **$q$**: convergence order in time: error or self-distance $\propto \Delta t^q$.
- **$\alpha$**: cost exponent: time $\propto n^{\alpha}$ (or number of steps, where stated).
- **Richardson order**: order estimated from three nested grids without the exact solution.
- **G2**: manufactured-solution check of the reference solver: observed order must match the true order.
- **self-convergence / Cauchy order**: order estimated from distances between rollouts at $\Delta t$ and $\Delta t/2$.
- **contamination**: distance between the same rollout solved at two nonlinear-solver tolerances; distances below ten times it are not used.
- **qualified pair (Q, ·)**: halving pair whose distance is at least ten times the contamination at both steps (Q) or not (·).
- **resamples < 2 pairs**: fraction of bootstrap resamples in which fewer than two pairs qualified (no slope).
- **BE, CN, CNR, BDF2**: backward Euler (order 1), Crank–Nicolson (2), Crank–Nicolson with Rannacher start (2), backward-difference formula (2).
- **GAL, LSPG**: Galerkin and least-squares Petrov–Galerkin projections of the residual.
- **fs, $K$**: fixed-sweep solve: adaptive start, then exactly $K$ Gauss–Newton sweeps per step (no stopping tolerance); ad = adaptive solve.
- **prod, tight, tighter**: production, tight and tighter solver tolerances.
- **floor**: error left once the time step is fine enough; set by the width, test count and quadrature.
- **anchor distance**: distance between the two finest-step Galerkin-BDF2 rollouts; one third of it estimates the floor's remaining time error if second order holds.
- **registered / sensitivity / descriptive**: fit rule fixed before the data were seen / chosen after (labelled) / no inferential claim.
- **95% CI**: case-bootstrap percentile interval, 2000 resamples, seed 20261211, unless a row says otherwise.
- **kernels N, J, JTJ, chol**: nonlinear term, its Jacobian, the normal matrix $J^{\mathsf T}J$, and its Cholesky solve (p1-scaling).
- **flop / byte-count exponent**: exponent in $R'$ of the kernel's operation count / memory traffic.
- **A–B–A panel**: timing design in which each subject B is timed between two runs of a baseline A on the same GPU.
- **reproduction**: new runs at an archived (arm, step) must reproduce the archived per-case errors.
- **gate**: independent re-decoding of every saved coefficient that must reproduce the in-job first-order errors, with negative controls that must break.
- **accepted attempt**: gate passed and gate, E0 score and self-convergence files bound to the same result hash.
- **provisional**: based on fewer than all eight production attempts.
