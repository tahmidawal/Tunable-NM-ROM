# Convergence orders and cost exponents of the full-order solver and the reduced model (2D and 3D Burgers)

Empirical spatial and temporal convergence orders, cost-versus-size exponents, width floors and quadrature convergence for the full-order central-difference solver and the span model, as asked at the 2026-12-11 meeting. Numbers are generated from `experiments/conv-complexity/checks/fits.json` on branch `exp/2026-12-11-convergence-complexity`. 3 of the 8 production attempts are in; every table built on them is marked provisional.

## The answer in brief

- **Full-order solver.** Second order in space and time, as designed: the Richardson order of the reference solver is $p=1.994$ in 2D (95% CI [1.989, 1.998], 38 cases) and $p=1.999$ in 3D (64 cases). Its cost per run grows like $n^{\alpha}$ with $\alpha=0.99$ (2D) and $\alpha=1.05$ (3D), where $n$ is the number of grid points.
- **Reduced model against the mesh.** The model error does not change with the output mesh: the fitted $e\propto h^{p}$ slopes lie in $[-0.003, 0.013]$ over 6 2D and 4 3D configurations, with every bootstrap CI inside $\pm 0.1$. The model solve time has $\alpha\in[-0.008, 0.003]$, so it is independent of $n$; only decoding onto a mesh grows with $n$.
- **Reduced model against its width.** The converged error floor falls with the bank width $R'$ at rate $R'^{-2.27}$ in 2D (up to $R'=384$) and $R'^{-1.57}$ in 3D. These rates are conditional on the quadrature sizes used.
- **Reduced model in time.** By self-convergence (distance between rollouts at $\Delta t$ and $\Delta t/2$), Galerkin rollouts reach their scheme order: R128 BDF2 $q=2.03$ (CI [2.01, 2.06]), R128 CN $q=2.00$ (CI [2.00, 2.00]). LSPG second-order schemes lose order as $\Delta t$ falls (finest-pair orders R128 BDF2 1.12, R128 CNR 1.42, R128 CN 0.94, W256 CN 1.35, W512 CN 1.93), consistent with the LSPG test space itself depending on $\Delta t$ (not tested here); their error is dominated by the width floor at every step used here. *(provisional: production attempts gated so far: c2oR128, c3fW256, c3fW512)*

```mermaid
flowchart LR
  A[mesh size h, step dt] --> FOM[full-order CD solver]
  W[bank width R', quadrature m] --> ROM[span model solve]
  ROM --> DEC[decode on output mesh]
  FOM --> E[error vs E0 reference]
  DEC --> E
  ROM --> SC[self-convergence in dt]
  classDef fom fill:#fde2c8,stroke:#b5651d;
  classDef rom fill:#d4e8fb,stroke:#1f5f99;
  classDef meas fill:#e3f3d8,stroke:#3a7d22;
  class FOM fom; class ROM,DEC rom; class E,SC meas;
```

## Q1. Full-order solver: convergence order and cost exponent

Richardson order from the three nested reference levels (2D $L=2048/4096/8192$, 3D $L=128/256/512$). ST is Crank–Nicolson with $\Delta t\propto h$ (space–time order); S is backward Euler at fixed $\Delta t$ (space order).

| dim | kind | cases | excluded | median $p$ | 95% CI | range of case medians |
|---|---|---|---|---|---|---|
| 2D | ST | 38 | 0 | 1.994 | [1.989, 1.998] | 1.87–2.17 |
| 2D | S | 35 | 3 | 2.000 | [2.000, 2.000] | 2.00–2.00 |
| 3D | ST | 64 | 0 | 1.999 | [1.999, 1.999] | 1.99–2.01 |
| 3D | S | 64 | 0 | 2.001 | [2.000, 2.001] | 2.00–2.01 |

Manufactured-solution gate G2 (observed against true order at five times): 2D $p_{\rm obs}\in[2.048, 2.136]$, $p_{\rm true}\in[2.020, 2.063]$, pass; 3D $p_{\rm obs}\in[2.050, 2.108]$, $p_{\rm true}\in[2.032, 2.045]$, pass.

Full-order ladder at the scoring metric (jcp-fom2d, 38 cases). The registered rules are given first; the sensitivity rows were chosen after the data were seen (amendment A1.5) and are labelled as such.

| family | quantity | value | fit | range |
|---|---|---|---|---|
| CC | space order $p_h$ (registered) | 1.84 | two-point slope | $\Delta t=0.0025$, $L\in[32, 64]$ |
| CC | time order $q$ (registered) | 1.67 | 5-point fit | $L=4096$, $\Delta t\in[0.005, 0.01, 0.0125, 0.025, 0.05]$ |
| CC | time order $q$ (sensitivity) | 1.99 | 4-point fit | dt <= 0.0125 (A1.5, post data) |
| CC | cost per run $\alpha$ | 0.99 | range 0.98–0.99 | one job (fcc, id 5373119), $L\in[1024, 2048, 4096]$ |
| CC | cost-to-accuracy slope | -0.47 | 14 front points | sensitivity (A1.5, post data); errors in [0.0003, 0.03] |
| UB | space order $p_h$ (registered) | 0.92 | 4-point fit | $\Delta t=0.000625$, $L\in[64, 128, 256, 512]$ |
| UB | time order $q$ (registered) | 0.86 | 4-point fit | $L=4096$, $\Delta t\in[0.005, 0.01, 0.025, 0.05]$ |
| UB | time order $q$ (sensitivity) | 0.92 | 5-point fit | dt <= 0.0125 (A1.5, post data) |
| UB | cost per run $\alpha$ | 0.76 | range 0.75–0.77 | one job (fub, id 5373122), $L\in[512, 1024, 2048]$ |
| UB | cost-to-accuracy slope | -1.64 | 13 front points | sensitivity (A1.5, post data); errors in [0.0003, 0.03] |

CC is the smooth initial-condition family; UB is the sharper family. UB orders below two mean that the UB ladder is pre-asymptotic at these meshes, not that the scheme is first order (the E0 references show order 2).

3D full-order solver at fixed $\Delta t=0.01$ (speed3d m1, one H200 job):

| family | $L$ | median error | seconds per run | $\alpha$ ($L\ge128$) | space fit |
|---|---|---|---|---|---|
| CC | 64, 128, 256, 384 | 0.491%, 0.422%, 0.406%, 0.403% | 0.056, 0.227, 1.745, 7.458 | 1.05 | no admissible range |
| UB | 64, 128, 256, 384 | 6.43%, 4.13%, 2.95%, 2.55% | 0.062, 0.271, 2.131, 9.337 | 1.07 | no admissible range |

At fixed $\Delta t$ the 3D error stalls at the time-step error, so no space order can be fitted from this ladder; the 3D space order is the E0 Richardson value above.

## Q2. Reduced model: error against the output mesh

Slope of the median error against $h=1/L$; a slope of zero means the model error does not depend on the mesh the solution is decoded onto. Same trained model at every mesh (no retraining).

| dim | configuration | $L$ | median error | slope $p_h$ | 95% CI | verdict |
|---|---|---|---|---|---|---|
| 2D | R128|BE | 256, 1024, 4096 | 1.37%, 1.37%, 1.37% | -0.0008 | [-0.0015, 0.0011] | flat |
| 2D | R128|CNR | 256, 1024, 4096 | 0.694%, 0.694%, 0.694% | 0.0001 | [-0.0007, 0.0101] | flat |
| 2D | R256|BE | 256, 1024, 4096 | 1.24%, 1.25%, 1.25% | -0.0015 | [-0.0016, 0.0016] | flat |
| 2D | R256|CNR | 256, 1024, 4096 | 0.265%, 0.267%, 0.267% | -0.0027 | [-0.0094, 0.0110] | flat |
| 2D | R384|BE | 256, 1024, 4096 | 0.981%, 0.978%, 0.978% | 0.0012 | [-0.0016, 0.0025] | flat |
| 2D | R384|CNR | 256, 1024, 4096 | 0.201%, 0.198%, 0.198% | 0.0066 | [-0.0096, 0.0128] | flat |
| 2D | R512|BE | 1024 | — | — | — | one mesh only; no fit |
| 2D | R512|CNR | 1024 | — | — | — | one mesh only; no fit |
| 3D | C_W1024 | 64, 128, 256, 384 | 1.53%, 1.52%, 1.52%, 1.53% | 0.0013 | [-0.0072, 0.0128] | flat |
| 3D | C_old | 64, 128, 256, 384 | 1.57%, 1.57%, 1.57%, 1.57% | 0.0031 | [-0.0072, 0.0128] | flat |
| 3D | W_C_W768 | 64, 128, 256, 384 | 0.335%, 0.329%, 0.327%, 0.327% | 0.0132 | [-0.0024, 0.0411] | flat |
| 3D | W_C_old | 64, 128, 256, 384 | 0.642%, 0.631%, 0.632%, 0.632% | 0.0078 | [-0.0072, 0.0259] | flat |

## Q3. Reduced model: time order by self-convergence *(provisional: production attempts gated so far: c2oR128, c3fW256, c3fW512)*

Observed order $q=\log_2 d(\Delta t)/d(\Delta t/2)$, where $d$ is the distance between rollouts at $\Delta t$ and $\Delta t/2$. A halving pair counts only if its distance is at least ten times the solver-tolerance contamination of both rollouts. Only Galerkin (GAL) carries a formal order expectation (the scheme order); LSPG and fixed-sweep (fs) orders are empirical.

| dim | setting|form|scheme|level | valid cases | median $d$ (coarse→fine) | pairwise order | qualified pairs | fitted $q$ | 95% CI | fit |
|---|---|---|---|---|---|---|---|---|
| 2D | R128|GAL|BDF2|prod | 38/38 | 8.6e-04, 2.1e-04, 5.1e-05, 1.3e-05 | 2.05, 2.02, 2.01 | 4 | 2.03 | [2.01, 2.06] | 4-point fit |
| 2D | R128|GAL|BDF2|tight | 38/38 | 8.6e-04, 2.1e-04, 5.1e-05, 1.3e-05 | 2.05, 2.02, 2.01 | 4 | 2.03 | [2.01, 2.06] | 4-point fit |
| 2D | R128|GAL|BDF2|tighter | 38/38 | 8.6e-04, 2.1e-04, 5.1e-05, 1.3e-05 | 2.05, 2.02, 2.01 | 4 | 2.03 | [2.01, 2.06] | 4-point fit |
| 2D | R128|GAL|CN|prod | 38/38 | 1.9e-04, 4.6e-05, 1.2e-05, 2.9e-06 | 2.00, 2.00, 2.00 | 4 | 2.00 | [2.00, 2.00] | 4-point fit |
| 2D | R128|GAL|CN|tight | 38/38 | 1.9e-04, 4.6e-05, 1.2e-05, 2.9e-06 | 2.00, 2.00, 2.00 | 4 | 2.00 | [2.00, 2.00] | 4-point fit |
| 2D | R128|GAL|CN|tighter | 38/38 | 1.9e-04, 4.6e-05, 1.2e-05, 2.9e-06 | 2.00, 2.00, 2.00 | 4 | 2.00 | [2.00, 2.00] | 4-point fit |
| 2D | R128|LSPG|BDF2|prod | 38/38 | 9.1e-04, 2.3e-04, 7.6e-05, 3.9e-05 | 1.83, 1.47, 1.05 | 2 | 1.99 | [1.68, 2.06] | two-point slope |
| 2D | R128|LSPG|BDF2|tight | 38/38 | 9.0e-04, 2.3e-04, 7.7e-05, 3.7e-05 | 1.82, 1.43, 1.12 | 4 | 1.54 | [1.40, 1.80] | 4-point fit |
| 2D | R128|LSPG|BDF2|tighter | 37/38 | 9.1e-04, 2.4e-04, 7.8e-05, 3.7e-05 | 1.82, 1.42, 1.11 | 4 | 1.55 | [1.39, 1.82] | 4-point fit |
| 2D | R128|LSPG|BE|prod | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.5e-04 | 0.95, 0.97, 0.98 | 4 | 0.96 | [0.95, 0.98] | 4-point fit |
| 2D | R128|LSPG|BE|tight | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.5e-04 | 0.95, 0.97, 0.99 | 4 | 0.97 | [0.95, 0.98] | 4-point fit |
| 2D | R128|LSPG|BE|tighter | 38/38 | 4.8e-03, 2.5e-03, 1.3e-03, 6.5e-04 | 0.95, 0.97, 0.99 | 4 | 0.97 | [0.95, 0.98] | 4-point fit |
| 2D | R128|LSPG|CNR|prod | 38/38 | 1.4e-03, 3.8e-04, 1.1e-04, 3.7e-05 | 1.87, 1.70, 1.35 | 2 | 1.91 | [1.75, 1.96] | two-point slope |
| 2D | R128|LSPG|CNR|tight | 38/38 | 1.4e-03, 3.8e-04, 1.0e-04, 3.4e-05 | 1.87, 1.73, 1.42 | 4 | 1.81 | [1.60, 1.88] | 4-point fit |
| 2D | R128|LSPG|CNR|tighter | 38/38 | 1.4e-03, 3.8e-04, 1.0e-04, 3.4e-05 | 1.87, 1.73, 1.42 | 4 | 1.81 | [1.60, 1.88] | 4-point fit |
| 2D | R128|LSPG|CN|prod | 38/38 | 2.2e-04, 9.0e-05, 4.8e-05, 2.7e-05 | 1.08, 0.91, 0.97 | 1 | — | — | insufficient qualified pairs |
| 2D | R128|LSPG|CN|tight | 38/38 | 2.2e-04, 8.7e-05, 4.9e-05, 2.5e-05 | 1.12, 0.92, 0.94 | 4 | 1.02 | [0.92, 1.32] | 4-point fit |
| 2D | R128|LSPG|CN|tighter | 38/38 | 2.2e-04, 8.7e-05, 4.9e-05, 2.5e-05 | 1.12, 0.92, 0.94 | 4 | 1.02 | [0.92, 1.32] | 4-point fit |
| 3D | W256|ad-LSPG|BE|tight | 64/64 | 7.4e-03, 4.0e-03, 2.1e-03 | 0.91, 0.95 | 3 | 0.92 | [0.90, 0.95] | 3-point fit |
| 3D | W256|ad-LSPG|BE|tighter | 64/64 | 7.4e-03, 4.0e-03, 2.1e-03 | 0.91, 0.95 | 3 | 0.92 | [0.90, 0.95] | 3-point fit |
| 3D | W256|ad-LSPG|CN|tight | 64/64 | 5.1e-04, 1.5e-04, 4.6e-05 | 1.83, 1.35 | 3 | 1.73 | [1.39, 1.92] | 3-point fit |
| 3D | W256|ad-LSPG|CN|tighter | 64/64 | 5.1e-04, 1.5e-04, 4.6e-05 | 1.83, 1.35 | 3 | 1.73 | [1.39, 1.92] | 3-point fit |
| 3D | W256|fs|BE|K1 | 64/64 | 7.4e-03, 4.0e-03, 2.1e-03 | 0.91, 0.96 | 3 | 0.92 | [0.90, 0.95] | 3-point fit |
| 3D | W256|fs|CN|K1 | 64/64 | 5.1e-04, 1.5e-04, 5.1e-05 | 1.87, 1.16 | 3 | 1.67 | [1.36, 1.90] | 3-point fit |
| 3D | W512|ad-LSPG|BE|tight | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 0.92, 0.96 | 3 | 0.92 | [0.91, 0.95] | 3-point fit |
| 3D | W512|ad-LSPG|BE|tighter | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 0.92, 0.96 | 3 | 0.92 | [0.91, 0.95] | 3-point fit |
| 3D | W512|ad-LSPG|CN|tight | 64/64 | 5.3e-04, 1.4e-04, 3.9e-05 | 1.99, 1.93 | 3 | 1.89 | [1.81, 2.00] | 3-point fit |
| 3D | W512|ad-LSPG|CN|tighter | 64/64 | 5.3e-04, 1.4e-04, 3.9e-05 | 1.99, 1.93 | 3 | 1.89 | [1.81, 2.00] | 3-point fit |
| 3D | W512|fs|BE|K1 | 64/64 | 7.3e-03, 3.9e-03, 2.0e-03 | 0.92, 0.96 | 3 | 0.92 | [0.91, 0.95] | 3-point fit |
| 3D | W512|fs|CN|K1 | 64/64 | 5.3e-04, 1.4e-04, 4.0e-05 | 1.99, 1.95 | 3 | 1.86 | [1.73, 2.00] | 3-point fit |

## Q4. Width floor and total error against $\Delta t$

Floor = Galerkin-BDF2 error at $\Delta t_0/16$ with a tight solve, i.e. the error left once time stepping has converged. The residual time error is estimated as one third of the distance between the $\Delta t_0/8$ and $\Delta t_0/16$ anchors (second-order extrapolation).

| dim | $R'$ | cases | median floor | worst floor | residual time error | residual / floor |
|---|---|---|---|---|---|---|
| 2D | 128 | 38 | 0.414% | 5.64% | 4.24e-06 | 0.1% |
| 2D | 256 | 38 | 0.091% | 2.72% | 4.31e-06 | 0.47% |
| 2D | 384 | 38 | 0.034% | 1.84% | 4.31e-06 | 1.3% |
| 2D | 512 | 38 | 0.0564% | 2.31% | 4.31e-06 | 0.77% |
| 3D | 256 | 64 | 0.566% | 6.73% | 1.47e-05 | 0.26% |
| 3D | 512 | 64 | 0.167% | 6.09% | 1.48e-05 | 0.88% |
| 3D | 768 | 64 | 0.0878% | 8.4% | 1.49e-05 | 1.7% |
| 3D | 1024 | 64 | 0.0677% | 6.47% | 1.49e-05 | 2.2% |

| dim | $R'$ | rate (all) | 95% CI | rate up to minimum | 95% CI | pairwise rates |
|---|---|---|---|---|---|---|
| 2D | 128, 256, 384, 512 | -1.65 | [-1.823, -1.337] | -2.27 | [-2.442, -1.908] | -2.19, -2.43, 1.76 |
| 3D | 256, 512, 768, 1024 | -1.57 | [-1.701, -1.398] | — | — | -1.76, -1.59, -0.90 |

Rates are conditional on M = 4R' and the settings' quadrature rules (A1.6). In 2D the floor at $R'=512$ is above the $R'=384$ floor, so the fit up to the minimum is reported alongside the all-width fit.

Reproduction of archived arms by the new runs at identical (arm, $\Delta t$): 26 cells compared, worst relative difference 3.12e-13. *(provisional: production attempts gated so far: c2oR128, c3fW256, c3fW512)*

## Q5. Cost exponents of the reduced model

2D (p1-scaling, H200): stage medians against $n=L^2$; "sum" is the sum of the stage medians, not a measured end-to-end latency.

| configuration | $L$ | evolve time | $\alpha$ evolve | $\alpha$ decode | $\alpha$ sum |
|---|---|---|---|---|---|
| R128|BE|frozen | 256, 1024, 4096 | 22.1 ms, 22 ms, 21.1 ms | -0.008 | 0.68 | 0.034 |
| R128|CNR|frozen | 256, 1024, 4096 | 21.9 ms, 21.9 ms, 21.9 ms | -0.000 | 0.68 | 0.040 |
| R256|BE|frozen | 256, 1024, 4096 | 51.7 ms, 51.6 ms, 51.8 ms | 0.000 | 0.75 | 0.031 |
| R256|CNR|frozen | 256, 1024, 4096 | 51.2 ms, 51.6 ms, 51.3 ms | 0.001 | 0.75 | 0.032 |
| R384|BE|frozen | 256, 1024, 4096 | 87.8 ms, 86.6 ms, 88.3 ms | 0.001 | 0.79 | 0.028 |
| R384|BE|nominal | 256, 1024, 4096 | 87.2 ms, 86.6 ms, 87.7 ms | 0.001 | 0.79 | 0.028 |
| R384|CNR|frozen | 256, 1024, 4096 | 87.2 ms, 88.7 ms, 87.9 ms | 0.001 | 0.79 | 0.028 |
| R384|CNR|nominal | 256, 1024, 4096 | 86.8 ms, 88.7 ms, 88.5 ms | 0.003 | 0.79 | 0.030 |

3D (speed3d m1, H200), mesh-free query on the scoring lattice:

| configuration | $L$ | seconds | $\alpha$ |
|---|---|---|---|
| C_W1024 | 64, 128, 256, 384 | 522 ms, 522 ms, 525 ms, 523 ms | 0.0007 |
| C_old | 64, 128, 256, 384 | 60.7 ms, 64.9 ms, 61 ms, 61.4 ms | -0.0013 |
| W_C_W768 | 64, 128, 256, 384 | 28.4 ms, 28.9 ms, 28.7 ms, 28.6 ms | 0.0009 |
| W_C_old | 64, 128, 256, 384 | 29.2 ms, 31.9 ms, 30.3 ms, 29.7 ms | 0.0008 |

Per-step kernels against the width $R'$ at fixed quadrature (exponent of time in $R'$):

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

3D solve time against the number of steps (in-job A–B–A timing panels): *(provisional: production attempts gated so far: c2oR128, c3fW256, c3fW512)*

| arm | steps | median seconds | exponent | panel valid |
|---|---|---|---|---|
| W256|fs|BE|K1 | 200, 100, 50 | 126 ms, 67.6 ms, 34.6 ms | 0.933 | True |
| W256|fs|CN|K1 | 200, 100, 50, 25 | 125 ms, 66.8 ms, 34.2 ms, 18.3 ms | 0.927 | True |
| W512|fs|BE|K1 | 200, 100, 50 | 503 ms, 253 ms, 130 ms | 0.976 | True |
| W512|fs|CN|K1 | 200, 100, 50, 25 | 504 ms, 253 ms, 129 ms, 70 ms | 0.952 | True |

## Q6. Quadrature convergence *(provisional: production attempts gated so far: c2oR128, c3fW256, c3fW512)*

*Pending: no production quadrature panel yet.*

## Gates

| attempt | status | compared | worst | controls break |
|---|---|---|---|---|
| c2oR128 | pass | 61560 | 3.47e-17 | True |
| c3fW256 | pass | 9600 | 4.16e-17 | True |
| c3fW512 | pass | 9600 | 5.55e-17 | True |

## Glossary

- **error $e$**: largest, over the five output times, relative $L^2$ distance between a solution and the E0 reference, normalised by the norm of the initial field, on the scoring lattice.
- **E0 reference**: very fine full-order solution (2D up to $8192^2$, 3D up to $512^3$) used as truth.
- **full-order solver (FOM)**: the central-difference finite-difference solver on the full grid.
- **span model / reduced model**: the trained ordered bank; the solution is a combination of $R'$ bank functions whose coefficients are solved for.
- **width $R'$**: number of bank functions used; the accuracy knob.
- **$m$, quadrature**: number of off-mesh quadrature points used to evaluate the nonlinear term.
- **$h$, $L$, $n$**: grid spacing $h=1/L$ with $L$ cells per direction; $n=L^d$ grid points.
- **$p$, $p_h$**: convergence order in space: error $\propto h^p$.
- **$q$**: convergence order in time: error or self-distance $\propto \Delta t^q$.
- **$\alpha$**: cost exponent: time $\propto n^{\alpha}$.
- **Richardson order**: order estimated from three nested grids without knowing the exact solution.
- **self-convergence / Cauchy order**: order estimated from distances between rollouts at $\Delta t$ and $\Delta t/2$.
- **contamination**: distance between the same rollout solved at two nonlinear-solver tolerances; a lower limit on usable distances.
- **qualified pair**: halving pair whose distance is at least ten times the contamination of both rollouts.
- **BE, CN, CNR, BDF2**: backward Euler (order 1), Crank–Nicolson (2), Crank–Nicolson with Rannacher start (2), backward-difference formula (2).
- **GAL, LSPG**: Galerkin and least-squares Petrov–Galerkin projections of the residual.
- **fs, $K$**: fixed-sweep solve: exactly $K$ Gauss–Newton sweeps per step, no stopping tolerance.
- **prod, tight, tighter**: production, tight and tighter solver tolerances.
- **floor**: error left once the time step is fine enough; set by the width and the quadrature.
- **anchor distance**: distance between the two finest-step Galerkin-BDF2 rollouts; bounds the floor's residual time error.
- **CC, UB**: smooth and sharper initial-condition families of the 2D full-order ladder.
- **registered / sensitivity**: fit rule fixed before the data were seen / chosen after (amendment A1.5).
- **95% CI**: case-bootstrap percentile interval, 2000 resamples, seed 20261211.
- **G-score gate**: independent re-decoding of every saved coefficient that must reproduce the in-job errors, plus negative controls that must break.
- **provisional**: based on fewer than all eight production attempts.
