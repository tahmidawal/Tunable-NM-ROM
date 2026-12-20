# What the reduced model gets right, field by field

All **8 families** reproduced their archived model errors. The largest change in any checked frame score was 7.45e-16. These comparisons are final for the specified runs. All errors are **provisional against the continuum** because the references are finite numerical solutions.

### How the error changes with the comparison

| Family | Error in timed setup | Error in accuracy study | Error if initial fit is counted |
| --- | --- | --- | --- |
| Burgers 2D | 0.43562% | 0.414% | 1.83372% |
| Burgers 3D | 0.366562% | 0.566% | 0.664392% |
| Vortex pair | 0.0116719% | 0.01308% | 0.0116719% |
| Double shear | 0.17654% | 0.1773% | 0.17654% |
| Navier–Stokes 3D · B | 0.181218% | 0.17% | 0.181218% |
| Landau | **4.89% sampled** · **5.75% full** | 0.23546% | 4.89% sampled |
| Two-stream | **3.33% sampled** · **4.78% full** | 0.14878% | 3.33% sampled |
| Cold beams | 0.221034% (separate study) | 0.22103% | 0.221034% |

Each entry is a provisional median of case peak errors. The accuracy column uses the published study’s own settings. The last column adds $t=0$ to the timing score for each case before taking the median. For cold beams both comparisons use the separate nonlinear study. For plasma, we reconstructed the initial error from the saved starting coefficients and the analytic initial distribution.

For the two weak waves, **sampled** uses the four timed cases at $t=8,16$ on $16^4$ nodes. **Full** uses the same step count and solver settings on six cases at $t=4,8,12,16$ on $64^4$ nodes. The samples, output times and cohort all change. Only the first four cases were timed. The breakdowns below also give the full scores on those four alone. The [summary](#one-page-summary) explains which reference samples remain available.

**The case swap fails to discriminate for two-stream case 4 at 64 steps.** On the full grid the swapped peak is 4.526% against 4.492% for the correct case, only 1.01×. The sampled ratio is 1.48×. This case is outside the original timing cohort. With 2,048 steps and the same tolerance, the full-grid swap ratio rises to 32.09×.

**The number of steps explains most of the plasma error gap.** With the timing cases, weights, tolerance, scoring nodes and output times fixed, changing only the number of steps reduced Landau from **4.89207% to 0.193025%** and two-stream from **3.32775% to 0.145794%**. Both original timings were above the requested one-percent target. There is no measured speed at that target here.

**Initialization also matters.** On the Burgers square the median rises from 0.43562% to 1.8337% if the initial fit counts. The nonlinear cold-beam result reproduced at 0.221034% over a short horizon. Its timing belongs to a different study.

[Burgers square](#burgers-2d) · [Burgers cube](#burgers-3d) · [Planar flows](#navier-stokes-2d) · [Family B](#navier-stokes-3d) · [Plasmas](#vlasov-poisson-4d) · [Verification](#verification) · [Controls by case](#negative-controls-by-case) · [One-page summary](#one-page-summary)

### How to read the gallery

A **bank** is a fixed list of learned fields. Its **width** is the number retained. Encoding fits the initial field, solving advances a small set of numbers, and decoding draws the field from them. The standard solver advances a grid of values. The reference is a separate grid calculation used for checking both methods.

The plots cover 24 of 38 regenerated case trajectories. Open the lower-middle and easy cases below each visible example. Ranks come from the archived error before rerunning. For even cohorts the lower middle is an actual trajectory. The median in the tables averages the two middle scores. The Burgers cases are reused validation cases held out of training. No cohort here is new blind evidence.

Read paired blocks down the left, then down the right. Each field and its reference share a color scale. Two-stream ripple plots use a separate scale at each time, with limits printed on every tile. Other field plots keep the same scale through time. A separate signed scale shows **model minus reference**, with red positive and blue negative. Compare the printed limits before comparing colors. Images use the saved nodes, without spatial smoothing. Each figure comes from one GPU allocation. All coordinates, fields and times are in dimensionless simulation units.

Burgers grid sizes count intervals. Each plotted axis includes one more node to show both walls. Periodic grids count distinct nodes. The run records give full precision for each case parameter.

**The 3D slices and line cuts use the scoring lattices.** Navier–Stokes uses $32^3$ sampled nodes from the $128^3$ output grid. Burgers uses $33^3$ nodes including both walls from the $65^3$ output grid.

For Burgers and the fluids, the case score is

$$
e=\max_{j>0}\frac{\lVert u_j-u_j^{\rm ref}\rVert_2}{\lVert u_0^{\rm ref}\rVert_2}.
$$

The norm sums squares at the same sampled nodes and over all velocity components, even when a plot shows only one component. Initial errors are separate. Plasma errors use the size of the disturbance at each time. Tables report percentages. Outliers exceed three times the cohort median and stay in the calculation. The cost-split rows give errors from the actual timed calls. This study reran the model and the reference without timing them.

The [registration](DESIGN.md) fixes the case selection. [Source records](checks/context.json) pin the reports and manuscript. Source paths below are relative to `experiments/` unless identified as paper sections. The joint-refinement study uses other evaluation seeds and fixed output grids. Its halving targets cannot substitute for the scores here.

## Burgers 2D

The largest evolved error is 2.7488%. The bump is already poorly represented at initialization in that case (5.7091%). The error falls to 0.30533% at the last frame.

One scalar moves along the diagonal and diffuses. With $d$ the dimension, the equation and walls are

$$
u_t+u\sum_{\ell=1}^{d}\partial_{x_\ell}u=\nu\Delta u,\qquad
x\in(0,1)^d,\qquad u|_{\partial\Omega}=0 .
$$

Viscosity is log-uniform on $[0.01,0.1]$. The outputs are $t_j=0.05j$ for $j=0,\ldots,5$, ending at $T=0.25$.

On interior nodes

$$u_0(x)=a\exp[-\lVert x-c\rVert^2/(2w^2)].$$

Draw the two center coordinates independently on $[0.15,0.85)$, then $w$ on $[0.05,0.20)$ and $a$ on $[0.5,2)$, all uniform. The generator draws one column at a time. It explicitly overwrites the wall nodes with zero, so the Gaussian can have a jump to the prescribed wall value.

**Standard solver**

1. Place the initial field on the uniform grid. Use centered first differences for advection and the nearest-neighbor Laplacian.
2. Replace the first two Crank–Nicolson steps by four backward Euler half steps to damp startup oscillations. Solve each implicit equation by Newton iteration. The alternative UB solver uses sign-upwind advection and backward Euler throughout.

**Reduced model**

1. Fit the initial coefficients by weighted QR on bilinear samples at $48^2$ Gauss nodes.
2. Test the equation against low sine modes. Approximate the nonlinear integral from the bank and its analytic directional derivative. Solve for the span coefficients and multiply by the sampled bank to decode.

For tested bank $A$, positive discrete diffusion eigenvalues $\Lambda$ and tested advection $N$, set $F(c)=N(c)+\nu\Lambda Ac$. Each model step minimizes

$$
\left\|(I+\tfrac h2\nu\Lambda)^{-1}
\left[A(c^+-c)+\tfrac h2\{F(c^+)+F(c)\}\right]\right\|_2 .
$$

Here $h$ is the time step. The linear operators are frozen on a fixed grid. The nonlinear term integrates $u\sum_\ell \partial_\ell u$ against the tests at off-grid points.

Nominal step counts for centered CN include the two steps replaced at startup. The solver performs two extra implicit solves. The earlier [E0 reference design](../jcp-references/DESIGN.md) doubles the resolution and step count together, starting with 2048, 4096 and 8192 intervals at 200, 400 and 800 steps. It estimates the uncertainty of the finest field by Richardson extrapolation and allows additional refinement. The fine-step Galerkin solver takes one backward Euler step before BDF2 and targets a relative residual of $10^{-13}$.

**Run settings**

Seed `20260927` generated 32 rows. The replay used 4. The model grid was $256^2$ and the primary comparison used $128^2$.

| Operation | Standard method | Model |
| --- | --- | --- |
| Space | Centered CN (CC) or upwind Euler (UB) | Rotated coordinate network, width 128 of 512. 512 sine tests, 4,181 Fibonacci points |
| Time | 25 nominal steps | LSPG, 50 CN steps of 0.005 |
| Equation solve | Newton and BiCGStab with sine-transform diffusion inverse | Adaptive LM, stationarity $10^{-3}$, residual option $10^{-9}$ |
| Reference for both | $2048^2$, 200 nominal steps | Same reference and output times for each paired score |
| Accuracy study | E0 refined CC, scored on $257^2$ nodes | Tight Galerkin BDF2, 800 steps at the same width and rule |

**Code, design and paper**

`mr-burgers2d/engines.py` draws the bump. `jcp-combined/c2common.py` fixes the linear grid at 256 intervals here. The paper’s `05-burgers.tex` width test uses full-node stencil advection, same-step truth and counts initialization. Its `imp-benchmarks.tex` headline uses a fixed $63^2$ lattice for advection and evolved times. The timing replay uses Fibonacci integration and a finer independent truth. The paper’s full-node test-count sweep is separate. The family agrees with `imp-benchmarks.tex`. Its sign-upwind backward Euler benchmark differs from the centered reference and analytic model advection here. [burgers.py](burgers.py), [dirichlet.py](dirichlet.py) and `jcp-combined/t2core.py` implement the cost-split settings. The reference uses nonlinear and linear tolerances $10^{-10}$ and $10^{-9}$, compared with $10^{-8}$ and $10^{-7}$ for the timed standard solves.

#### What we report against what we get

| Comparison · provisional errors | Cases | Printed median | New median | New worst | Outliers |
| --- | --- | --- | --- | --- | --- |
| Timed setting | 4 | 0.4356% | 0.43562% | 2.7488% | 1 |
| Accuracy study, context only | 38 | 0.414% | — | — | — |

**Different accuracy settings.** The [convergence study](../conv-complexity/REPORT.md) reports the fine-step Galerkin estimate above. The timed row changes the solver, step count, reference, scoring nodes and cohort. These changes are confounded. Its accuracy cohort includes development and validation cases.

At the replay mesh, the same timed cases gave CC 0.31665%, UB 2.0829%. These are archived classical errors.

<details>
<summary>All original cost-split meshes and methods · provisional median errors</summary>

| Side | Model | CC | UB |
| --- | --- | --- | --- |
| 256 | 0.43562% | 0.31665% | 2.0829% |
| 512 | 0.42947% | 0.31315% | 1.9274% |
| 1024 | 0.42845% | 0.31229% | 1.862% |
| 2048 | 0.42738% | 0.31207% | 1.814% |
| 3072 | 0.42738% | 0.31203% | 1.7978% |
| 4096 | 0.42738% | 0.31201% | 1.7901% |
| 5120 | 0.42738% | 0.31201% | 1.7856% |

Job `8471517` on NVIDIA A100 80GB PCIe. A dash means the method was outside that mesh menu. Each value uses the saved complete call. No time ratio is inferred.

</details>

**Cases shown**

| Rank | ID | Archived peak | Replayed peak | Initial error | Time of peak after start |
| --- | --- | --- | --- | --- | --- |
| Easy | 1 | 0.1067414% | 0.1067414% | 0.81623% | 0.05 |
| Lower middle | 2 | 0.3717198% | 0.3717198% | 2.3423% | 0.05 |
| Worst | 3 | 2.748849% | 2.748849% | 5.7091% | 0.05 |

<details>
<summary>Initial conditions for the illustrated cases · rounded for display</summary>

| ID | $c_x$ | $c_y$ | $w$ | $a$ | $\nu$ |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.430479 | 0.35125 | 0.0706312 | 0.763636 | 0.0513827 |
| 2 | 0.182729 | 0.469142 | 0.129835 | 0.95723 | 0.0349702 |
| 3 | 0.778825 | 0.339352 | 0.0546071 | 0.864793 | 0.0153435 |

</details>

Counting initialization changes the full replay cohort median from 0.43562% to **1.8337%**. This sensitivity changes only the scoring window.

#### Fields and errors

![Burgers 2D · trajectory errors for the three selected cases](figures/b2-errors.png)

**Burgers 2D · worst case 3**

![Burgers 2D · worst case 3 · first field component](figures/b2-3.png)

<details>
<summary>Burgers 2D · lower middle case 2 · all fields and times</summary>

![Burgers 2D · lower middle case 2 · first field component](figures/b2-2.png)

</details>

<details>
<summary>Burgers 2D · easy case 1 · all fields and times</summary>

![Burgers 2D · easy case 1 · first field component](figures/b2-1.png)

</details>

[Run record](runs/b2_2/archive/output/result.json) · [all plotted arrays](runs/b2_2/archive/output) · largest absolute change from the archived frame scores 2.15e-16.

## Burgers 3D

The largest evolved error is 1.9337%. The worst case peaks just before the final output. The error at the end is 1.9278%. The slice shows the mid-plane, while the score includes the entire sampled cube.

One scalar moves along the diagonal and diffuses. With $d$ the dimension, the equation and walls are

$$
u_t+u\sum_{\ell=1}^{d}\partial_{x_\ell}u=\nu\Delta u,\qquad
x\in(0,1)^d,\qquad u|_{\partial\Omega}=0 .
$$

Viscosity is log-uniform on $[0.01,0.1]$. The outputs are $t_j=0.05j$ for $j=0,\ldots,5$, ending at $T=0.25$.

Draw a uniform count $B\in\{1,2,3\}$ and generate three sets of blob parameters even when fewer contribute. Each coordinate of $c_b$ is uniform on $[0.2,0.8)$, each width on $[0.10,0.20)$, each weight $\rho_b$ on $[0.5,1)$ and the amplitude $a$ on $[0.5,2)$.

$$
S(x)=64\prod_{\ell=1}^3 x_\ell(1-x_\ell)
\sum_{b=1}^{B}\rho_b e^{-\lVert x-c_b\rVert^2/(2w_b^2)},\qquad
u_0(x)=a\,S(x)/\max_{j\in\{0,\ldots,256\}^3}S(j/256).
$$

All meshes use the same peak normalization. The sampled maximum on a coarser mesh can be smaller.

**Standard solver**

1. Place the initial field on the uniform grid. Use centered first differences for advection and the nearest-neighbor Laplacian.
2. Replace the first two Crank–Nicolson steps by four backward Euler half steps to damp startup oscillations. Solve each implicit equation by Newton iteration. The alternative UB solver uses sign-upwind advection and backward Euler throughout.

**Reduced model**

1. Restrict to the fixed grid with 65 nodes per side. Project the interior field by a Cholesky solve.
2. Test the equation against low sine modes. Approximate the nonlinear integral from the bank and its analytic directional derivative. Solve for the span coefficients and multiply by the sampled bank to decode.

For tested bank $A$, positive discrete diffusion eigenvalues $\Lambda$ and tested advection $N$, set $F(c)=N(c)+\nu\Lambda Ac$. Each model step minimizes

$$
\left\|(I+\tfrac h2\nu\Lambda)^{-1}
\left[A(c^+-c)+\tfrac h2\{F(c^+)+F(c)\}\right]\right\|_2 .
$$

Here $h$ is the time step. The linear operators are frozen on a fixed grid. The nonlinear term integrates $u\sum_\ell \partial_\ell u$ against the tests at off-grid points.

Nominal step counts for centered CN include the two steps replaced at startup. The solver performs two extra implicit solves. The earlier [E0 reference design](../jcp-references/DESIGN.md) doubles the resolution and step count together, starting with 128, 256 and 512 intervals at 100, 200 and 400 steps. It estimates the uncertainty of the finest field by Richardson extrapolation and allows additional refinement. The fine-step Galerkin solver takes one backward Euler step before BDF2 and targets a relative residual of $10^{-13}$.

**Run settings**

Seed `923801` generated 64 rows. The replay used 4. The model grid was $64^3$ and the primary comparison used $32^3$.

| Operation | Standard method | Model |
| --- | --- | --- |
| Space | Centered CN (CC) or upwind Euler (UB) | Rotated coordinate network, width 256 of 1024. 1027 sine tests, 13,824 product Gauss points |
| Time | 25 nominal steps | LSPG, 25 CN steps of 0.01 |
| Equation solve | Newton and BiCGStab with sine-transform diffusion inverse | Adaptive LM, stationarity $10^{-7}$ |
| Reference for both | $256^3$, 100 nominal steps | Same reference and output times for each paired score |
| Accuracy study | E0 refined CC, scored on $63^3$ interior nodes | Tight Galerkin BDF2, 400 steps at the same width and rule |

**Code, design and paper**

`jcp-combined/vendor/quad3d/vendor/paper-b3d/vendor/b3d_common.py` draws and normalizes the blobs. `c3common.py` completes the sine eigenvalue group on a grid of 64 intervals. The paper’s `imp-appendix.tex` uses a width-512 parent and switches to fixed sweeps after startup. The replay uses the width-1024 parent and adaptive iterations throughout. The convergence study tests fixed and adaptive paths. Its first-order timing path is separate. The family agrees with `imp-benchmarks.tex`. Its sign-upwind backward Euler benchmark differs from the centered reference and analytic model advection here. [burgers.py](burgers.py), [dirichlet.py](dirichlet.py) and `jcp-combined/t2core.py` implement the cost-split settings. The reference uses nonlinear and linear tolerances $10^{-10}$ and $10^{-9}$, compared with $10^{-8}$ and $10^{-7}$ for the timed standard solves.

#### What we report against what we get

| Comparison · provisional errors | Cases | Printed median | New median | New worst | Outliers |
| --- | --- | --- | --- | --- | --- |
| Timed setting | 4 | 0.3666% | 0.366562% | 1.9337% | 1 |
| Accuracy study, context only | 64 | 0.566% | — | — | — |

**Different accuracy settings.** The [convergence study](../conv-complexity/REPORT.md) reports the fine-step Galerkin estimate above. The timed row changes the solver, step count, reference, scoring nodes and cohort. These changes are confounded. The smaller timing median cannot establish improved accuracy.

At the replay mesh, the same timed cases gave CC 0.31219%, UB 4.792%. These are archived classical errors.

<details>
<summary>All original cost-split meshes and methods · provisional median errors</summary>

| Side | Model | CC | UB |
| --- | --- | --- | --- |
| 64 | 0.36656% | 0.31219% | 4.792% |
| 128 | 0.36656% | 0.27148% | 3.0163% |
| 192 | 0.36656% | 0.27004% | 2.4385% |
| 256 | 0.36656% | 0.26964% | 2.2286% |
| 320 | 0.36656% | 0.26946% | 2.1437% |
| 384 | 0.36656% | 0.26938% | 2.0899% |

Job `8471514` on NVIDIA H200. A dash means the method was outside that mesh menu. Each value uses the saved complete call. No time ratio is inferred.

</details>

**Cases shown**

| Rank | ID | Archived peak | Replayed peak | Initial error | Time of peak after start |
| --- | --- | --- | --- | --- | --- |
| Easy | 2 | 0.1713986% | 0.1713986% | 0.082328% | 0.1 |
| Lower middle | 1 | 0.3560058% | 0.3560058% | 0.72429% | 0.05 |
| Worst | 0 | 1.933721% | 1.933721% | 1.2575% | 0.2 |

<details>
<summary>Initial conditions for the illustrated cases · rounded for display</summary>

| ID | Blob | $c_x$ | $c_y$ | $c_z$ | $w$ | $\rho$ | $a$ | $\nu$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 0.467545 | 0.56457 | 0.379075 | 0.193355 | 0.711394 | 1.62415 | 0.0363263 |
| 1 | 1 | 0.324493 | 0.59428 | 0.642711 | 0.110432 | 0.832829 | 1.91963 | 0.0539387 |
| 1 | 2 | 0.545813 | 0.347105 | 0.704201 | 0.125512 | 0.593773 | 1.91963 | 0.0539387 |
| 1 | 3 | 0.786597 | 0.516058 | 0.348535 | 0.187745 | 0.575557 | 1.91963 | 0.0539387 |
| 0 | 1 | 0.409001 | 0.770484 | 0.795361 | 0.13806 | 0.718958 | 1.34553 | 0.0157205 |
| 0 | 2 | 0.426977 | 0.737706 | 0.551752 | 0.194012 | 0.561847 | 1.34553 | 0.0157205 |
| 0 | 3 | 0.209354 | 0.468362 | 0.762641 | 0.109323 | 0.607804 | 1.34553 | 0.0157205 |

Only active blobs are listed. Each case has a single amplitude and viscosity.

</details>

Counting initialization changes the full replay cohort median from 0.366562% to **0.66439%**. This sensitivity changes only the scoring window.

#### Fields and errors

![Burgers 3D · trajectory errors for the three selected cases](figures/b3-errors.png)

**Burgers 3D · worst case 0**

![Burgers 3D · worst case 0 · central plane](figures/b3-0.png)

<details>
<summary>Line cut and supplementary views</summary>

![Burgers 3D · worst case 0 · fixed line in the central plane](figures/b3-0-cut.png)

</details>

<details>
<summary>Burgers 3D · lower middle case 1 · all fields and times</summary>

![Burgers 3D · lower middle case 1 · central plane](figures/b3-1.png)

![Burgers 3D · lower middle case 1 · fixed line in the central plane](figures/b3-1-cut.png)

</details>

<details>
<summary>Burgers 3D · easy case 2 · all fields and times</summary>

![Burgers 3D · easy case 2 · central plane](figures/b3-2.png)

![Burgers 3D · easy case 2 · fixed line in the central plane](figures/b3-2-cut.png)

</details>

[Run record](runs/b3_2/archive/output/result.json) · [all plotted arrays](runs/b3_2/archive/output) · largest absolute change from the archived frame scores 4.25e-17.

## Navier-Stokes 2D

Both flows have zero mean and no forcing on the periodic unit square. The standard spectral solver advances vorticity $\omega$. The comparisons use velocity $u$.

$$
\omega_t+\nabla\cdot(u\omega)=\nu\Delta\omega,\qquad
u=(\psi_y,-\psi_x),\qquad -\Delta\psi=\omega .
$$

### Vortex pair

Two smooth vortices rotate together. The position parameter is uniform in the square. Let $c_\pm=c\pm d(1,1)/(2\sqrt2)$ and set

$$
\psi_0=0.2(P_-+\gamma P_+),\qquad
P_\pm(x)=\exp\!\left[2\sum_j\{\cos(2\pi(x_j-c_{\pm,j}))-1\}\right].
$$

Separation $d$ is uniform on $[0.12,0.24)$, relative strength $\gamma$ uniform on $[0.6,1.4)$ and viscosity log-uniform on $[0.002,0.01]$. Outputs are $t_j=0.04j$ for $j=0,\ldots,5$ through $T=0.2$.

**Standard solver**

1. Take the curl and discard modes with $3\max_i|k_i|\ge N$. Start with Euler advection. Recover velocity by Fourier inversion.
2. Use CN diffusion and two-step Adams–Bashforth advection. Invert the linear factors mode by mode.

**Reduced model**

1. Recover a circular centroid from kinetic energy. Shift the input to that center and project the transverse Fourier components onto the learned bank.
2. Advance both translations and the coefficients together. Rotate the modes back and invert the Fourier series to recover both velocity components.

The reduced midpoint equation uses the increment in coefficients and a displacement $\delta$ over one time step $h$. Write $A$ for the tested bank, $L$ for its diffusion matrix, $T$ for the tested rotational advection and $D_j$ for a tested spatial derivative. With $b=(a^++a)/2$, the solver reduces the length of

$$
R=A(a^+-a)+h[\nu Lb-T(b,b)]-\sum_j\delta_j D_j b.
$$

The pair uses the unweighted residual. For the shear layer below, $\delta=0$ and QR reduces the number of equations. The accuracy studies also solve Galerkin equations by Newton iteration. The matched width comparisons in the tables use LSPG.

The shortest allowed prefix of tests has to capture at least 98% of each bank column’s squared norm. The minimum coverage here is 98.239%. The fine-step LSPG check uses stationarity tolerance $10^{-9}$.

**Run settings**

Seed `2026121803` generated 16 rows. The replay used 4. The model grid was $256^2$ and the primary comparison used $128^2$.

| Operation | Standard method | Model |
| --- | --- | --- |
| Space | Spectral vorticity, strict two-thirds cutoff | Fourier velocities from a learned potential, width 64. 516 sine and cosine tests, product Gauss with 9,216 points |
| Time | 640 nominal steps | LSPG midpoint, 40 steps of 0.005 |
| Equation solve | Direct Fourier inversion. Timed FD variants use FFT, CG or multigrid CG | LM, stationarity $10^{-7}$, cap 250 |
| Reference for both | $128^2$, 1600 nominal steps | Same reference and output times for each paired score |
| Accuracy study | Same spectral reference, all its nodes | LSPG, 1280 tight steps. Common valid subset |

The [finite-difference comparators](periodic.py) place every velocity component on the same uniform grid. Centered differences form the curl and the rotational advection term. After an Euler start, the solvers use AB2 for advection and CN for diffusion. A pressure correction on interleaved subgrids projects the velocity to zero discrete divergence at initialization and after each step.

**Code, design and paper**

The [timing adapter](fluids.py) uses `conv-ns2d/v2/flow.py`, `bank.py` and `reduced.py`. The matching design agrees on the family. The paper’s planar cylinder is a different boundary-value problem. Neither periodic planar family appears in that benchmark.

The meeting notes call these Gaussian vortices and give the pilot training count. The code uses periodic cosine potentials, with 512 training trajectories in v2. The cost-split FD implementations use collocated velocity. The earlier accuracy study also used an Arakawa vorticity discretization, a different FD method.

#### What we report against what we get

| Comparison · provisional errors | Cases | Printed median | New median | New worst | Outliers |
| --- | --- | --- | --- | --- | --- |
| Timed setting | 4 | 0.01167% | 0.0116719% | 0.016597% | 0 |
| Accuracy study, context only | 15 | 0.01308% | — | — | — |

**Different settings.** The [vortex study](../conv-ns2d/REPORT-v2.md) used the fine-step extension and its common valid subset. The timed model uses fewer steps, a looser tolerance and a smaller cohort.

At the replay mesh, the same timed cases gave CG 0.022724%, CNAB2 7.2344e-05%, FD-FFT 0.022723%, MGPCG 0.022725%. These are archived classical errors.

<details>
<summary>All original cost-split meshes and methods · provisional median errors</summary>

| Side | Model | CG | CNAB2 | FD-FFT | MGPCG |
| --- | --- | --- | --- | --- | --- |
| 256 | 0.011672% | 0.022724% | 7.2344e-05% | 0.022723% | 0.022725% |
| 512 | 0.011672% | 0.0056617% | 7.2344e-05% | 0.0056609% | 0.0056617% |
| 1024 | 0.011672% | 0.0014002% | 7.2344e-05% | 0.0013994% | 0.0014001% |
| 1536 | 0.011672% | — | 7.2344e-05% | 0.00061121% | — |
| 2048 | 0.011672% | — | 7.2344e-05% | 0.00033626% | 0.00033665% |
| 3072 | 0.011672% | — | 7.2344e-05% | 0.00014404% | — |
| 4096 | 0.011672% | — | 7.2344e-05% | 8.1556e-05% | — |
| 5120 | 0.011672% | — | 7.2344e-05% | 6.678e-05% | — |

Job `8471515` on NVIDIA A100-PCIE-40GB. A dash means the method was outside that mesh menu. Each value uses the saved complete call. No time ratio is inferred.

</details>

**Cases shown**

| Rank | ID | Archived peak | Replayed peak | Initial error | Time of peak after start |
| --- | --- | --- | --- | --- | --- |
| Easy | 1 | 0.008407864% | 0.008407864% | 0.0044231% | 0.2 |
| Lower middle | 2 | 0.009054482% | 0.009054482% | 0.0042957% | 0.2 |
| Worst | 0 | 0.01659671% | 0.01659671% | 0.0041594% | 0.2 |

<details>
<summary>Initial conditions for the illustrated cases · rounded for display</summary>

| ID | $c_x$ | $c_y$ | $d$ | $\gamma$ | $\nu$ |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.329293 | 0.176191 | 0.165841 | 0.666554 | 0.0090903 |
| 2 | 0.334542 | 0.725259 | 0.199439 | 0.880673 | 0.00964716 |
| 0 | 0.775958 | 0.204131 | 0.120677 | 1.12992 | 0.0089125 |

</details>

#### Fields and errors

![Vortex pair · trajectory errors for the three selected cases](figures/easy-errors.png)

**Vortex pair · worst case 0**

![Vortex pair · worst case 0 · first field component](figures/easy-0.png)

<details>
<summary>Second velocity component</summary>

![Vortex pair · worst case 0 · second velocity component](figures/easy-0-vertical.png)

</details>

<details>
<summary>Vortex pair · lower middle case 2 · all fields and times</summary>

![Vortex pair · lower middle case 2 · first field component](figures/easy-2.png)

![Vortex pair · lower middle case 2 · second velocity component](figures/easy-2-vertical.png)

</details>

<details>
<summary>Vortex pair · easy case 1 · all fields and times</summary>

![Vortex pair · easy case 1 · first field component](figures/easy-1.png)

![Vortex pair · easy case 1 · second velocity component](figures/easy-1-vertical.png)

</details>

[Run record](runs/easy_2/archive/output/result.json) · [all plotted arrays](runs/easy_2/archive/output) · largest absolute change from the archived frame scores 2.38e-17.

### Double shear

The largest differences follow the thin boundaries between opposing streams. The second component shows the transverse perturbation. With $X=x-c_x$ and $Y=y-c_y$,

$$
u_0=\left(\tanh\frac{\sin(2\pi Y)}{2\pi\delta},
a\sin(16\pi X)+b\sin(32\pi X)\right),\qquad\delta=0.00225 .
$$

Draw independent uniforms $c_x\in[0,1/8)$, $c_y\in[0,1)$, $a\in[0.06,0.10)$ and $b\in[-0.035,0.035)$. Viscosity is log-uniform on $[1.6,3.2]\times10^{-5}$. The timing outputs are $t_j=0.008j$ for $j=0,\ldots,5$ through $T=0.04$. The accuracy study checks every $0.002$.

**Standard solver**

1. Transform the base profile from the high-resolution input and add the two exact transverse harmonics. Start the dealiased strip calculation with Euler advection.
2. Use CN diffusion and two-step Adams–Bashforth advection. Invert the linear factors mode by mode. Repeat the strip eight times for output.

**Reduced model**

1. Use the first harmonics on a strip of width $1/8$ to recover the two translations. Align the field and project onto the sine bank.
2. Keep that translation fixed by symmetry, solve for coefficients, mask frequencies at or beyond Nyquist and tile the inverse transform across the square.

The shortest allowed prefix of tests has to capture at least 98% of each bank column’s squared norm. The minimum coverage here is 98%. The fine-step LSPG check uses stationarity tolerance $10^{-9}$.

The timed solver list includes both the full-square Fourier solver and the repeating strip. The strip compresses the horizontal domain using symmetry. The reference starts from the restricted input profile, while the timed solvers start from values sampled on their own grids.

**Run settings**

Seed `2026121903` generated 12 rows. The replay used 4. The model grid was $1024^2$ and the primary comparison used $256^2$.

| Operation | Standard method | Model |
| --- | --- | --- |
| Space | Spectral vorticity, strict two-thirds cutoff on one repeating strip | Odd Fourier velocities, width 64. 13,852 paired tests, 6,926 active rows compressed to 384 by QR. Shifted strip rule, 65,536 points |
| Time | 800 nominal steps | LSPG midpoint, 80 steps of 0.0005 |
| Equation solve | Direct Fourier inversion. Timed FD variants use FFT, CG or multigrid CG | LM, stationarity $10^{-7}$, cap 250 |
| Reference for both | $2048^2$, 1600 nominal steps | Same reference and output times for each paired score |
| Accuracy study | Same strip truth Fourier-restricted to side 1024, dense window | LSPG, 2560 steps, tight solve on the original bank |

The [finite-difference comparators](periodic.py) place every velocity component on the same uniform grid. Centered differences form the curl and the rotational advection term. After an Euler start, the solvers use AB2 for advection and CN for diffusion. A pressure correction on interleaved subgrids projects the velocity to zero discrete divergence at initialization and after each step.

**Code, design and paper**

The [timing adapter](fluids.py) uses `conv-ns2d/v3/flow.py`, `bank.py` and `reduced.py`. The matching design agrees on the family. The paper’s planar cylinder is a different boundary-value problem. Neither periodic planar family appears in that benchmark.

The notes describe two moving shifts for planar flow. Here both phases stay fixed after encoding. The reference uses a spectrally restricted 4096-point base profile, while the timed model samples the native grid. Coarse projections can alias and the decoder masks unresolved modes. The width study's replacement POD bank gave 0.011299% at this width. That bank was never timed in cost-split.

#### What we report against what we get

| Comparison · provisional errors | Cases | Printed median | New median | New worst | Outliers |
| --- | --- | --- | --- | --- | --- |
| Timed setting | 4 | 0.1765% | 0.17654% | 0.21662% | 0 |
| Accuracy study, context only | 12 | 0.1773% | — | — | — |

**Different window and settings.** The [shear study](../conv-ns2d/REPORT.md) value is the later fine-step check on the original learned bank. The timing row uses fewer cases, steps, scoring nodes and output times.

At the replay mesh, the same timed cases gave CG 0.73129%, CNAB2 0.0053962%, FD-FFT 0.73129%, MGPCG 0.73134%, Strip 0.0053962%. These are archived classical errors.

<details>
<summary>All original cost-split meshes and methods · provisional median errors</summary>

| Side | Model | CG | CNAB2 | FD-FFT | MGPCG | Strip |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 10.676% | 5.3657% | 2.0284% | 5.3657% | 5.3657% | 2.0284% |
| 512 | 0.1919% | 2.2706% | 0.29196% | 2.2706% | 2.2706% | 0.29196% |
| 1024 | 0.17654% | 0.73129% | 0.0053962% | 0.73129% | 0.73134% | 0.0053962% |
| 1536 | 0.17654% | — | 0.00017265% | 0.33822% | — | 0.00017265% |
| 2048 | 0.17654% | — | 0.00010856% | 0.19425% | 0.19426% | 0.00010856% |
| 3072 | 0.17654% | — | 0.00010902% | 0.087646% | — | 0.00010902% |
| 4096 | 0.17654% | — | 0.00010902% | 0.049554% | — | 0.00010902% |
| 5120 | 0.17654% | — | 0.00010902% | 0.031786% | — | 0.00010902% |

Job `8471516` on NVIDIA A100 80GB PCIe. A dash means the method was outside that mesh menu. Each value uses the saved complete call. No time ratio is inferred.

</details>

**Cases shown**

| Rank | ID | Archived peak | Replayed peak | Initial error | Time of peak after start |
| --- | --- | --- | --- | --- | --- |
| Easy | 0 | 0.1683421% | 0.1683421% | 0.12177% | 0.04 |
| Lower middle | 2 | 0.1765332% | 0.1765332% | 0.12267% | 0.04 |
| Worst | 3 | 0.2166183% | 0.2166183% | 0.12865% | 0.04 |

<details>
<summary>Initial conditions for the illustrated cases · rounded for display</summary>

| ID | $c_x$ | $c_y$ | $a$ | $b$ | $\nu$ |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.0849212 | 0.158109 | 0.0973295 | -0.0220802 | 2.31028e-05 |
| 2 | 0.11782 | 0.176627 | 0.0966499 | -0.029919 | 2.36902e-05 |
| 3 | 0.0886952 | 0.484332 | 0.084082 | 0.027649 | 1.66264e-05 |

</details>

#### Fields and errors

![Double shear · trajectory errors for the three selected cases](figures/shear-errors.png)

**Double shear · worst case 3**

![Double shear · worst case 3 · first field component](figures/shear-3.png)

<details>
<summary>Second velocity component</summary>

![Double shear · worst case 3 · second velocity component](figures/shear-3-vertical.png)

</details>

<details>
<summary>Double shear · lower middle case 2 · all fields and times</summary>

![Double shear · lower middle case 2 · first field component](figures/shear-2.png)

![Double shear · lower middle case 2 · second velocity component](figures/shear-2-vertical.png)

</details>

<details>
<summary>Double shear · easy case 0 · all fields and times</summary>

![Double shear · easy case 0 · first field component](figures/shear-0.png)

![Double shear · easy case 0 · second velocity component](figures/shear-0-vertical.png)

</details>

[Run record](runs/shear_2/archive/output/result.json) · [all plotted arrays](runs/shear_2/archive/output) · largest absolute change from the archived frame scores 4.23e-17.

## Navier-Stokes 3D

**Family B uses a learned coefficient map.** At the same width the prior full-cohort median was 0.16952% at the requested outputs and 0.74147% when checked every 0.01. Output spacing matters even with the same model.

In the unforced periodic unit cube,

$$
u_t+(u\cdot\nabla)u=-\nabla p+\nu\Delta u,\qquad \nabla\cdot u=0.
$$

Let $c_\pm=c\pm d(1,1,1)/(2\sqrt3)$, $b_-=(0,0,1)$ and $b_+=(1,1,0)/\sqrt2$. Use

$$
P_\pm(x)=\exp\!\left[8\sum_j\{\cos(2\pi(x_j-c_{\pm,j}))-1\}\right],\qquad
u_0=\mathcal P\left[0.1\{\nabla P_-\times b_-+\gamma\nabla P_+\times b_+\}\right].
$$

The projection $\mathcal P$ removes divergence and unresolved modes. The center is uniform in the cube, separation $d$ uniform on $[0.06,0.12)$, strength $\gamma$ uniform on $[0.6,1.4)$ and viscosity log-uniform on $[0.0005,0.0025]$. Outputs are $t_j=0.04j$ for $j=0,\ldots,5$ through $T=0.2$.

**Standard solver**

1. Evaluate the projected rotational nonlinearity. Start with an implicit diffusion predictor and a CN/Heun correction.
2. Use CN diffusion and two-step Adams–Bashforth advection. Invert the linear factors mode by mode.

**Reduced model**

1. Center the velocity by its circular energy centroid. Project on the POD bank, select the closest stored coefficient example and refine its code with twelve damped sweeps.
2. Advance the latent variables and translation by minimizing the weighted midpoint residual. The head maps the code to coefficients. Accumulate displacements and Fourier shift the decoded field.

The reduced midpoint equation uses the increment in coefficients and a displacement $\delta$ over one time step $h$. Write $A$ for the tested bank, $L$ for its diffusion matrix, $T$ for the tested rotational advection and $D_j$ for a tested spatial derivative. With $b=(a^++a)/2$, the solver reduces the length of

$$
R=A(a^+-a)+h[\nu Lb-T(b,b)]-\sum_j\delta_j D_j b.
$$

Here $a^+$ is constrained to the output of the learned map. Each test row is divided by $1+h\nu\lambda/2$ for that mode’s positive Laplacian eigenvalue $\lambda$. The step code uses Cholesky solves with diagonal damping $10^{-6}$ times the diagonal of the normal matrix. See `unified-head-span/hard/ns3d-shift/shift_rom.py` and `ns3d-shift-head/head_rom.py`.

**Run settings**

Seed `2026121703` generated 16 rows. The replay used 4. The model grid was $128^3$ and the primary comparison used $32^3$.

| Operation | Standard method | Model |
| --- | --- | --- |
| Space | Divergence-free Fourier velocity with a strict two-thirds cutoff | Centered POD, width 96. Head with 8 inputs and hidden width 256, plus three shifts. 584 transverse Fourier tests. Offline products on $144^3$ padded nodes |
| Time | 160 nominal steps | LSPG midpoint, 20 steps of 0.01 |
| Equation solve | Direct Fourier inversion. Timed FD variants use FFT, CG or multigrid CG | 3 damped Gauss–Newton sweeps per step, fixed budget |
| Reference for both | $256^3$, 800 nominal steps | Same reference and output times for each paired score |
| Accuracy study | Spectral $256^3$, 3200 steps, Fourier restriction to $128^3$ | Same head, steps and tests, full cohort. Primary reference provisional |

The [finite-difference comparators](periodic.py) place every velocity component on the same uniform grid. Centered differences form the curl and the rotational advection term. After an Euler start, the solvers use AB2 for advection and CN for diffusion. A pressure correction on interleaved subgrids projects the velocity to zero discrete divergence at initialization and after each step.

**Code, design and paper**

`unified-head-span/hard/ns3d-hard/hard_fom.py` agrees with the family in `imp-appendix.tex`. The paper uses a spectral reference at $192^3$ with 800 steps truncated to $128^3$. Its `04-navier-stokes.tex` and `imp-benchmarks.tex` now emphasize a span built from 21 frames. The [timed implementation](fluids.py) and `conv-ns3d/v2/engine.py` retain the six-frame bank with a head and a fixed 128-grid input map. Their 584 tests use the archived tensor, separate from the convergence lane’s shifted quadrature sweep. An input FFT and dense output still touch the grid. The time per query cannot be assigned to the newer span.

#### What we report against what we get

| Comparison · provisional errors | Cases | Printed median | New median | New worst | Outliers |
| --- | --- | --- | --- | --- | --- |
| Timed setting | 4 | 0.1812% | 0.181218% | 0.24835% | 0 |
| Accuracy study, context only | 16 | 0.17% | — | — | — |

**Different comparison.** The [accuracy table](../conv-ns3d/v2/MATCHES.md) prints a fractional error converted here to percent. More cases, a finer time reference and a different scoring lattice separate that comparison from this replay. Its high-frequency check failed initially and a later refinement passed. The original timed spectral solver also returned nonfinite fields on the largest sizes. Those cells stay rejected.

At the replay mesh, the same timed cases gave CG 1.6774%, CNAB2 0.057974%, FD-FFT 1.6774%, MGPCG 1.6774%. These are archived classical errors.

<details>
<summary>All original cost-split meshes and methods · provisional median errors</summary>

| Side | Model | CG | CNAB2 | FD-FFT | MGPCG |
| --- | --- | --- | --- | --- | --- |
| 32 | 2.5399% | 23.908% | 10.102% | 23.908% | 23.908% |
| 64 | 0.26023% | 6.8618% | 1.1335% | 6.8618% | 6.8618% |
| 96 | 0.18119% | — | 0.21518% | 3.0355% | — |
| 128 | 0.18122% | 1.6774% | 0.057974% | 1.6774% | 1.6774% |
| 192 | 0.18122% | — | 0.037525% | 0.73282% | — |
| 256 | 0.18122% | — | rejected | 0.40601% | 0.40601% |
| 320 | 0.18122% | — | rejected | 0.25556% | — |

Job `8471513` on NVIDIA H200. A dash means the method was outside that mesh menu. Each value uses the saved complete call. No time ratio is inferred.

</details>

After the nonfinite outputs, cost-split repeated the spectral calculation with 640 steps. All listed sizes finished. At side 128 its provisional median was 0.035864%. This single change leaves the minimum stable step count open.

<details>
<summary>Separate cost-split sensitivity run · provisional median errors</summary>

| Side | Model | CNAB2 | FD-FFT |
| --- | --- | --- | --- |
| 32 | 2.5399% | 10.097% | 23.908% |
| 64 | 0.26023% | 1.1305% | 6.8618% |
| 96 | 0.18119% | 0.20939% | 3.0355% |
| 128 | 0.18122% | 0.035864% | 1.6774% |
| 192 | 0.18122% | 0.0017413% | 0.73282% |
| 256 | 0.18122% | 0.00087663% | 0.40601% |
| 320 | 0.18122% | 0.00090957% | 0.25556% |

Job 8471683 on NVIDIA H200, [cost-split amendment A2](../cost-split/DESIGN.md). The model and finite-difference settings stayed fixed. The original rejected cells remain excluded.

</details>

**Cases shown**

| Rank | ID | Archived peak | Replayed peak | Initial error | Time of peak after start |
| --- | --- | --- | --- | --- | --- |
| Easy | 2 | 0.1344674% | 0.1344674% | 0.056213% | 0.2 |
| Lower middle | 3 | 0.1635279% | 0.1635279% | 0.038841% | 0.04 |
| Worst | 0 | 0.248352% | 0.248352% | 0.092834% | 0.12 |

<details>
<summary>Initial conditions for the illustrated cases · rounded for display</summary>

| ID | $c_x$ | $c_y$ | $c_z$ | $d$ | $\gamma$ | $\nu$ |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.329366 | 0.0771326 | 0.313628 | 0.0750177 | 1.13793 | 0.00184464 |
| 3 | 0.647474 | 0.224436 | 0.252915 | 0.103417 | 0.928132 | 0.00241324 |
| 0 | 0.822428 | 0.301882 | 0.5188 | 0.117843 | 1.05218 | 0.000585284 |

</details>

The mid-plane misses the core of some translated vortices. The extra plane passes through the strongest initial first-component magnitude. The line cut follows a fixed row through the strongest initial point on the mid-plane.

#### Fields and errors

![Navier–Stokes 3D · B · trajectory errors for the three selected cases](figures/hard-errors.png)

**Navier–Stokes 3D · B · worst case 0**

![Navier–Stokes 3D · B · worst case 0 · central plane](figures/hard-0.png)

<details>
<summary>Line cut and supplementary views</summary>

![Navier–Stokes 3D · B · worst case 0 · fixed line in the central plane](figures/hard-0-cut.png)

![Navier–Stokes 3D · B · worst case 0 · plane through the initial vortex](figures/hard-0-core.png)

</details>

<details>
<summary>Navier–Stokes 3D · B · lower middle case 3 · all fields and times</summary>

![Navier–Stokes 3D · B · lower middle case 3 · central plane](figures/hard-3.png)

![Navier–Stokes 3D · B · lower middle case 3 · fixed line in the central plane](figures/hard-3-cut.png)

![Navier–Stokes 3D · B · lower middle case 3 · plane through the initial vortex](figures/hard-3-core.png)

</details>

<details>
<summary>Navier–Stokes 3D · B · easy case 2 · all fields and times</summary>

![Navier–Stokes 3D · B · easy case 2 · central plane](figures/hard-2.png)

![Navier–Stokes 3D · B · easy case 2 · fixed line in the central plane](figures/hard-2-cut.png)

![Navier–Stokes 3D · B · easy case 2 · plane through the initial vortex](figures/hard-2-core.png)

</details>

[Run record](runs/hard_2/archive/output/result.json) · [all plotted arrays](runs/hard_2/archive/output) · largest absolute change from the archived frame scores 7.45e-16.

## Vlasov-Poisson 4D

Two coordinates describe position and two describe velocity. The unknown $f$ is the electron distribution. The fixed positive ion background has density one. The code calls the electron number density $\rho=\int f\,dv$. The net charge is $1-\rho$. Both are plotted.

$$
f_t+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
E=-\nabla_x\phi,\qquad -\Delta_x\phi=1-\rho .
$$

Write $z=Kx$. Position is periodic on $[0,2\pi/K)^2$. Velocities lie in $[-6,6)^2$ with periodic translations. Using uniform left endpoints and $N_v$ points per velocity axis, the implemented symbols are

$$
\rho=(12/N_v)^2\sum_{i,j}f_{ij},\qquad
\widehat E_\ell=\frac{i\widetilde\ell}{K\lVert\ell\rVert^2}\widehat\rho_\ell
\quad(\ell\ne0),\qquad \widehat E_0=0 .
$$

The gradient sets each unpaired Nyquist component of $\widetilde\ell$ to zero. The Laplacian keeps its full squared frequency. Removing the mean in Poisson allows for the small mass discrepancy from velocity truncation. Define

$$
G_s(v)=\frac{e^{-v^2/(2s^2)}}{\sqrt{2\pi}s},\quad F(v)=H(v_1)H(v_2),\quad
e=\max_{j>0}\frac{\lVert f_j-f_j^{\rm ref}\rVert_2}{\lVert f_j^{\rm ref}-F\rVert_2},\quad
\mathcal E=\tfrac12\operatorname{mean}_x \lVert E\rVert^2 .
$$

The denominator measures the ripple, so two almost identical distribution plots can conceal a large relative error. Color scales for each difference column are independent. Slices hold $x_2=0$ and the stated $v_2$ fixed. Output times use the physical simulation clock.

**Rates against linear theory.** For an axis wave, integrate out the second velocity. Linearizing the equation about the uniform mixture with equal component weights gives the dispersion relation below. Use the infinite-velocity Gaussian approximation, with $\mu_b$ the component centers and $s$ their common standard deviation.

$$
1+\frac{1}{B k^2s^2}\sum_{b=1}^B[1+\zeta_b Z(\zeta_b)]=0,\quad
\zeta_b=\frac{\omega/k-\mu_b}{\sqrt2 s},\qquad Z(\zeta)=i\sqrt{\pi}\,w(\zeta).
$$

Here $w(z)=e^{-z^2}\operatorname{erfc}(-iz)$ is the Faddeeva function. Under $e^{i(kx-\omega t)}$ the amplitude rate is $\gamma=\operatorname{Im}\omega$. The dotted line has the theoretical energy slope $2\gamma$ and a vertical offset chosen to touch the observed envelope. It does not predict the initial amplitude. [audit.py](audit.py) solves for the oscillatory damped root or the purely growing root at each case’s $k$.

On Landau, fit the signed fundamental cosine amplitude of the density to $e^{\gamma t}(A\cos\omega_r t+B\sin\omega_r t)$ from $t=3$ through $16$. On two-stream, halve the least-squares slope of $\log\mathcal E$ from $8$ through $16$. The reference and both model settings supply samples every $0.25$. The rates are finite-window diagnostics per unit time. The nonlinear beam test has several oblique waves and no single-mode rate claim.

### Landau damping

The field oscillates under a decaying envelope. Where the energy approaches zero, small phase errors move the minima. The fine-step run follows the reference much more closely.

Use a Maxwellian $H(v)=G_1(v)$.

Use $K=k$ and $f_0=F(1+a\cos z_1+a\cos z_2)$. Each row draws independent uniforms $a\in[0.0008,0.0012)$, $k\in[0.48,0.52)$. Evolve to $T=16$. The timing calls return $t=8,16$. The accuracy comparison and gallery also include $4,12$.

**Standard solver**

1. Start from the analytic distribution. Drift for half a time step by shifting Fourier phases in position.
2. Integrate over velocity, invert Poisson by FFT, kick velocities by the electric field and finish the drift. Adjacent half drifts can be combined.

**Reduced model**

1. Encode the ripple analytically from its amplitude. The bank represents $g=f-F$. Select product tests by energy and orthogonalize the tested map by QR.
2. Integrate the weak transport terms by parts. Advance the coefficients by implicit CN and fixed-point updates. Contract the ordered core with the spatial and velocity factors, then restore $F$.

The time derivative of the coefficient vector has the form

$$
\dot c=K Lc+K^{-1}\{Jc+H_{\rm quad}(c,c)\}.
$$

Here $L$ represents drift, $J$ the field acting on equilibrium and $H_{\rm quad}$ its action on the ripple. The projection uses at least four tests per column and covers at least 98% of each column’s energy. The shifted tensor rule starts 0.375 cell off the grid on each axis.

In the archived centered-difference variant the drift and kick replace each integer frequency $\ell$ on a side of length $N$ by $N\sin(2\pi\ell/N)/(2\pi)$. The field still uses the same spectral Poisson solve. The reference uses the Fourier transport frequencies with the unpaired Nyquist mode removed.

**Run settings**

Seed `2026121802` generated 6 rows. The replay used 6. The model grid was $64^4$ and the primary comparison used $16^4$.

| Operation | Standard method | Model |
| --- | --- | --- |
| Space | Periodic spectral Strang or centered-symbol Strang | Fourier position modes through total degree two and shared neural velocity factors, width 40. 2,772 Fourier product tests, 451,584 points ($7^2\times96^2$) |
| Time | 64 nominal steps | Galerkin CN, 64 steps of 0.25 |
| Equation solve | Explicit split flows, direct FFT Poisson | Dense linear inverse plus fixed point, tolerance $10^{-10}$, cap 60 |
| Reference for both | $64^4$, 1024 nominal steps | Same reference and output times for each paired score |
| Accuracy study | Same truth on all $64^4$ nodes at four times | 2048 steps, tolerance $10^{-13}$, same width and rule |

**Code, design and paper**

`vlasov4d/physics.py` and `neural.py` agree with the long-horizon [design](../vlasov4d/DESIGN-v2.md). The pilot’s amplitude range and horizon were superseded. The cost-split [adapter](plasma.py) returns fewer times and uses a smaller scoring lattice. The accuracy study’s separate matched-cost benchmark scores only the final field. The current manuscript has no plasma benchmark. The largest absolute difference across all Landau checkpoint arrays is 2.6e-14. The weights agree to numerical precision.

#### What we report against what we get

| Comparison · provisional errors | Cases | Printed median | New median | New worst | Outliers |
| --- | --- | --- | --- | --- | --- |
| Timed setting, sampled | 4 | 4.892% | 4.89207% | 5.4715% | 0 |
| Same settings, full grid and all outputs | 6 | — | 5.75115% | 6.0577% | 0 |
| Accuracy setting | 6 | 0.23546% | 0.235458% | 0.23599% | 0 |

**Different accuracy settings.** The [accuracy report](../vlasov4d/REPORT.md) uses all test rows, all nodes and more outputs. The controlled runs below isolate step count and then tolerance. Reloading the accuracy checkpoint only checks consistency. It supplies no independent test of different weights.

At the replay mesh, the same timed cases gave Centered 2.3749%, Strang 0.64156%. These are archived classical errors.

<details>
<summary>All original cost-split meshes and methods · provisional median errors</summary>

| Side | Model | Centered | Strang |
| --- | --- | --- | --- |
| 32 | 4.8921% | 9.5281% | 0.64164% |
| 48 | 4.8921% | 4.2398% | 0.64156% |
| 64 | 4.8921% | 2.3749% | 0.64156% |
| 80 | 4.8921% | 1.5163% | 0.64156% |
| 96 | 4.8921% | 1.0577% | 0.64156% |
| 112 | 4.8921% | 0.79% | 0.64156% |
| 128 | 4.8921% | 0.62505% | 0.64156% |
| 144 | 4.8921% | 0.54011% | 0.64156% |

Job `8471518` on NVIDIA A100 80GB PCIe. A dash means the method was outside that mesh menu. Each value uses the saved complete call. No time ratio is inferred.

</details>

**Cases shown**

| Rank | ID | Archived peak | Replayed peak | Timed, full grid | Accuracy, full grid |
| --- | --- | --- | --- | --- | --- |
| Easy | 3 | 4.593706% | 4.593706% | 5.6196% | 0.23287% |
| Lower middle | 0 | 4.646974% | 4.646974% | 5.6467% | 0.23585% |
| Worst | 1 | 5.471516% | 5.471516% | 6.0577% | 0.23546% |

<details>
<summary>Initial conditions for the illustrated cases · rounded for display</summary>

| ID | $a$ | $k$ |
| --- | --- | --- |
| 3 | 0.00111449 | 0.487224 |
| 0 | 0.000876034 | 0.489377 |
| 1 | 0.000968915 | 0.517588 |

</details>

The two full-grid columns use every accuracy output on the selected cases. The rank and first two error columns use the original timing grid and times.

#### What changed the answer

| Cumulative change | Steps | Tolerance | Timing score, first four | Full score, first four | Full score, all six |
| --- | --- | --- | --- | --- | --- |
| Timed settings | 64 | $10^{-10}$ | 4.892072% | 5.770315% | 5.751148% |
| Only increase steps | 2048 | $10^{-10}$ | 0.1930246% | 0.2356562% | 0.2354575% |
| Then tighten tolerance | 2048 | $10^{-13}$ | 0.1930246% | 0.2356562% | 0.2354575% |

Keeping the timing score definition fixed, the step change alone gives **0.193025%**. Tightening tolerance then changes the median by 3.93e-09 percentage points. Columns change scoring nodes and times together, then add cases. No timing for a more accurate model is inferred.

| Case | Wave number | Linear rate | Reference fit | Timed model fit | Accuracy model fit |
| --- | --- | --- | --- | --- | --- |
| 3 | 0.487224 | -0.14074 | -0.14145 | -0.13762 | -0.14178 |
| 0 | 0.489377 | -0.14284 | -0.14353 | -0.13966 | -0.14390 |
| 1 | 0.517588 | -0.17135 | -0.17186 | -0.16691 | -0.17235 |

The reference rate differs from the linear prediction by 0.299% to 0.502% across these cases. The fit uses the signed wave to avoid fitting logarithms at energy zeros.

Velocity slice at $v_2=0$. The extra ripple view subtracts the same equilibrium from both fields. Error curves use all four accuracy outputs on the full grid for both model settings.

#### Fields and errors

![Landau · trajectory errors for the three selected cases](figures/landau-errors.png)

![Landau · field energy on a logarithmic scale](figures/landau-energy.png)

**Landau · worst case 1**

![Landau · worst case 1 · velocity slice relative to equilibrium](figures/landau-1-ripple.png)

<details>
<summary>Full distribution, electron density and charge through time</summary>

![Landau · worst case 1 · full velocity range](figures/landau-1-field.png)

![Landau · worst case 1 · electron density](figures/landau-1-density.png)

![Landau · worst case 1 · net charge](figures/landau-1-charge.png)

</details>

<details>
<summary>Landau · lower middle case 0 · all fields and times</summary>

![Landau · lower middle case 0 · velocity slice relative to equilibrium](figures/landau-0-ripple.png)

![Landau · lower middle case 0 · full velocity range](figures/landau-0-field.png)

![Landau · lower middle case 0 · electron density](figures/landau-0-density.png)

![Landau · lower middle case 0 · net charge](figures/landau-0-charge.png)

</details>

<details>
<summary>Landau · easy case 3 · all fields and times</summary>

![Landau · easy case 3 · velocity slice relative to equilibrium](figures/landau-3-ripple.png)

![Landau · easy case 3 · full velocity range](figures/landau-3-field.png)

![Landau · easy case 3 · electron density](figures/landau-3-density.png)

![Landau · easy case 3 · net charge](figures/landau-3-charge.png)

</details>

[Run record](runs/landau_1/archive/output/result.json) · [all plotted arrays](runs/landau_1/archive/output) · largest absolute change from the archived frame scores 2.03e-16.

### Two-stream growth

After several early oscillations the field grows. The finite-window reference grows more slowly than the linear eigenmode. Both models follow this transient closely in field energy. The distribution errors still separate them.

Use $H(v)=\tfrac12[G_{0.65}(v-1.9)+G_{0.65}(v+1.9)]$. This makes four velocity peaks in the two-dimensional velocity plane.

Use $K=k$ and $f_0=F(1+a\cos z_1+a\cos z_2)$. Each row draws independent uniforms $a\in[0.0003,0.0006)$, $k\in[0.3,0.33)$. Evolve to $T=16$. The timing calls return $t=8,16$. The accuracy comparison and gallery also include $4,12$.

**Standard solver**

1. Start from the analytic distribution. Drift for half a time step by shifting Fourier phases in position.
2. Integrate over velocity, invert Poisson by FFT, kick velocities by the electric field and finish the drift. Adjacent half drifts can be combined.

**Reduced model**

1. Encode the ripple analytically from its amplitude. The bank represents $g=f-F$. Select product tests by energy and orthogonalize the tested map by QR.
2. Integrate the weak transport terms by parts. Advance the coefficients by implicit CN and fixed-point updates. Contract the ordered core with the spatial and velocity factors, then restore $F$.

The time derivative of the coefficient vector has the form

$$
\dot c=K Lc+K^{-1}\{Jc+H_{\rm quad}(c,c)\}.
$$

Here $L$ represents drift, $J$ the field acting on equilibrium and $H_{\rm quad}$ its action on the ripple. The projection uses at least four tests per column and covers at least 98% of each column’s energy. The shifted tensor rule starts 0.375 cell off the grid on each axis.

In the archived centered-difference variant the drift and kick replace each integer frequency $\ell$ on a side of length $N$ by $N\sin(2\pi\ell/N)/(2\pi)$. The field still uses the same spectral Poisson solve. The reference uses the Fourier transport frequencies with the unpaired Nyquist mode removed.

**Run settings**

Seed `2026121812` generated 6 rows. The replay used 6. The model grid was $64^4$ and the primary comparison used $16^4$.

| Operation | Standard method | Model |
| --- | --- | --- |
| Space | Periodic spectral Strang or centered-symbol Strang | Fourier position modes through total degree two and shared neural velocity factors, width 40. 2,416 Fourier product tests, 451,584 points ($7^2\times96^2$) |
| Time | 64 nominal steps | Galerkin CN, 64 steps of 0.25 |
| Equation solve | Explicit split flows, direct FFT Poisson | Dense linear inverse plus fixed point, tolerance $10^{-10}$, cap 60 |
| Reference for both | $64^4$, 1024 nominal steps | Same reference and output times for each paired score |
| Accuracy study | Same truth on all $64^4$ nodes at four times | 2048 steps, tolerance $10^{-13}$, same width and rule |

**Code, design and paper**

`vlasov4d/physics.py` and `neural.py` agree with the long-horizon [design](../vlasov4d/DESIGN-v2.md). The pilot’s amplitude range and horizon were superseded. The cost-split [adapter](plasma.py) returns fewer times and uses a smaller scoring lattice. The accuracy study’s separate matched-cost benchmark scores only the final field. The current manuscript has no plasma benchmark. The two-stream checkpoint files are byte-identical.

#### What we report against what we get

| Comparison · provisional errors | Cases | Printed median | New median | New worst | Outliers |
| --- | --- | --- | --- | --- | --- |
| Timed setting, sampled | 4 | 3.328% | 3.32775% | 3.5935% | 0 |
| Same settings, full grid and all outputs | 6 | — | 4.78033% | 5.1544% | 0 |
| Accuracy setting | 6 | 0.14878% | 0.148777% | 0.15553% | 0 |

**Different accuracy settings.** The [accuracy report](../vlasov4d/REPORT.md) uses all test rows, all nodes and more outputs. The controlled runs below isolate step count and then tolerance. Reloading the accuracy checkpoint only checks consistency. It supplies no independent test of different weights.

At the replay mesh, the same timed cases gave Centered 5.6458%, Strang 1.3449%. These are archived classical errors.

<details>
<summary>All original cost-split meshes and methods · provisional median errors</summary>

| Side | Model | Centered | Strang |
| --- | --- | --- | --- |
| 32 | 3.3278% | 23.715% | 1.3462% |
| 48 | 3.3278% | 10.703% | 1.3449% |
| 64 | 3.3278% | 5.6458% | 1.3449% |
| 80 | 3.3278% | 3.2141% | 1.3449% |
| 96 | 3.3278% | 1.8758% | 1.3449% |
| 112 | 3.3278% | 1.0819% | 1.3449% |
| 128 | 3.3278% | 0.70599% | 1.3449% |
| 144 | 3.3278% | 0.4775% | 1.3449% |

Job `8471519` on NVIDIA A100 80GB PCIe. A dash means the method was outside that mesh menu. Each value uses the saved complete call. No time ratio is inferred.

</details>

**Cases shown**

| Rank | ID | Archived peak | Replayed peak | Timed, full grid | Accuracy, full grid |
| --- | --- | --- | --- | --- | --- |
| Easy | 0 | 2.958066% | 2.958066% | 4.672% | 0.15553% |
| Lower middle | 3 | 3.190388% | 3.190388% | 4.8541% | 0.1494% |
| Worst | 1 | 3.593475% | 3.593475% | 5.1544% | 0.14304% |

<details>
<summary>Initial conditions for the illustrated cases · rounded for display</summary>

| ID | $a$ | $k$ |
| --- | --- | --- |
| 0 | 0.000595405 | 0.311005 |
| 3 | 0.000495921 | 0.31631 |
| 1 | 0.000365129 | 0.325212 |

</details>

The two full-grid columns use every accuracy output on the selected cases. The rank and first two error columns use the original timing grid and times.

#### What changed the answer

| Cumulative change | Steps | Tolerance | Timing score, first four | Full score, first four | Full score, all six |
| --- | --- | --- | --- | --- | --- |
| Timed settings | 64 | $10^{-10}$ | 3.327752% | 4.956736% | 4.780333% |
| Only increase steps | 2048 | $10^{-10}$ | 0.1457938% | 0.1470565% | 0.1487776% |
| Then tighten tolerance | 2048 | $10^{-13}$ | 0.1457935% | 0.1470562% | 0.1487773% |

Keeping the timing score definition fixed, the step change alone gives **0.145794%**. Tightening tolerance then changes the median by 3.03e-07 percentage points. Columns change scoring nodes and times together, then add cases. No timing for a more accurate model is inferred.

| Case | Wave number | Linear rate | Reference fit | Timed model fit | Accuracy model fit |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.311005 | 0.27946 | 0.24660 | 0.24690 | 0.24666 |
| 3 | 0.316310 | 0.27981 | 0.24814 | 0.24788 | 0.24819 |
| 1 | 0.325212 | 0.28010 | 0.25113 | 0.24995 | 0.25117 |

The reference rate differs from the linear prediction by 10.3% to 11.8% across these cases. The growth window still includes oscillations. The fitted rate describes that finite transient.

Velocity slice at $v_2=1.875$. The extra ripple view subtracts the same equilibrium from both fields. Error curves use all four accuracy outputs on the full grid for both model settings.

Each ripple row has one common field scale and separate difference scales. Compare the printed limits to see the amplitude growth across time.

#### Fields and errors

![Two-stream · trajectory errors for the three selected cases](figures/stream-errors.png)

![Two-stream · field energy on a logarithmic scale](figures/stream-energy.png)

**Two-stream · worst case 1**

![Two-stream · worst case 1 · velocity slice relative to equilibrium](figures/stream-1-ripple.png)

<details>
<summary>Full distribution, electron density and charge through time</summary>

![Two-stream · worst case 1 · full velocity range](figures/stream-1-field.png)

![Two-stream · worst case 1 · electron density](figures/stream-1-density.png)

![Two-stream · worst case 1 · net charge](figures/stream-1-charge.png)

</details>

<details>
<summary>Two-stream · lower middle case 3 · all fields and times</summary>

![Two-stream · lower middle case 3 · velocity slice relative to equilibrium](figures/stream-3-ripple.png)

![Two-stream · lower middle case 3 · full velocity range](figures/stream-3-field.png)

![Two-stream · lower middle case 3 · electron density](figures/stream-3-density.png)

![Two-stream · lower middle case 3 · net charge](figures/stream-3-charge.png)

</details>

<details>
<summary>Two-stream · easy case 0 · all fields and times</summary>

![Two-stream · easy case 0 · velocity slice relative to equilibrium](figures/stream-0-ripple.png)

![Two-stream · easy case 0 · full velocity range](figures/stream-0-field.png)

![Two-stream · easy case 0 · electron density](figures/stream-0-density.png)

![Two-stream · easy case 0 · net charge](figures/stream-0-charge.png)

</details>

[Run record](runs/stream_1/archive/output/result.json) · [all plotted arrays](runs/stream_1/archive/output) · largest absolute change from the archived frame scores 6.77e-16.

### Nonlinear cold beams

The median peak error is **0.221034%**. Even the worst case finishes at 0.23245%. The thin velocity peaks and high spatial frequencies are visible in the positive-beam detail. Field energy falls during this short transient.

Here $K=k/13$. The product equilibrium has four cold populations. Use

$$
H(v)=\tfrac12[G_{0.128}(v-3)+G_{0.128}(v+3)],\quad
f_0=F\left[1+a\sum_{q\in Q}\cos(q\cdot z)\right],\quad
Q=\{(12,1),(1,12),(13,-2),(-2,13)\}.
$$

Draw $a$ uniformly on $[0.03,0.034)$ and $k$ independently on $[0.49,0.51)$. Evolved outputs are $t_j=0.0375j$ for $j=1,\ldots,8$ through $T=0.3$. The original short output window uses the middle and last frames. The primary score here uses all evolved frames.

**Standard solver**

1. Start from the analytic distribution. Drift for half a time step by shifting Fourier phases in position.
2. Integrate over velocity, invert Poisson by FFT, kick velocities by the electric field and finish the drift. Adjacent half drifts can be combined.

**Reduced model**

1. Encode the ripple analytically from its amplitude. The bank represents $g=f-F$. Select product tests by energy and orthogonalize the tested map by QR.
2. Integrate the weak transport terms by parts. Advance the coefficients by implicit CN and fixed-point updates. Contract the ordered core with the spatial and velocity factors, then restore $F$.

The time derivative of the coefficient vector has the form

$$
\dot c=K Lc+K^{-1}\{Jc+H_{\rm quad}(c,c)\}.
$$

Here $L$ represents drift, $J$ the field acting on equilibrium and $H_{\rm quad}$ its action on the ripple. The projection uses at least four tests per column and covers at least 98% of each column’s energy. The shifted tensor rule starts 0.375 cell off the grid on each axis.

**Run settings**

Seed `2026121852` generated 6 rows. The replay used 6. The model grid was $112^2\times 128^2$ and the primary comparison used $112^2\times 128^2$.

| Operation | Standard method | Model |
| --- | --- | --- |
| Space | Periodic spectral Strang with real FFT alternative | Learned spatial and velocity factors with cardinal Fourier interpolation, width 16. 1,168 learned product tests, 1,358,954,496 points ($192^4$) |
| Time | Real FFT Strang, eight steps for the fastest eligible classical solver | Galerkin CN, 48 steps of 0.00625 |
| Equation solve | Explicit split flows, direct FFT Poisson | Dense linear inverse plus fixed point, tolerance $10^{-10}$, cap 60 |
| Reference for both | $112^2\times 128^2$, 48 steps | Same reference and output times for each paired score |
| Accuracy study | Same nonlinear reference and all evolved frames | Same bank, rule and step count |

**Code, design and paper**

The [beam solver](beam/physics.py) and [bank](beam/neural.py) agree with `vlasov4d-large/DESIGN-v2.md` on the initial waves, duration and reference. Its four-axis rule uses factorized contractions. The point count describes the full tensor product evaluated through smaller factors. The conventional output window and the full comparison window are different. The current manuscript has no plasma benchmark.

#### What we report against what we get

| Comparison · provisional errors | Cases | Printed median | New median | New worst | Outliers |
| --- | --- | --- | --- | --- | --- |
| Nonlinear study, all outputs | 6 | 0.22103% | 0.221034% | 0.23245% | 0 |

**Separate study.** The printed result comes from `vlasov4d-large/REPORT.md`, registered nonlinear v2. It is limited to the narrow amplitude and wavelength range and short duration above. The earlier near-linear family is outside this comparison.

The fastest tested classical solver meeting both the model’s median and worst-case targets used the real FFT at $80^2\times128^2$ with eight steps. Its median error was **0.0688%** against **0.221%** for the model. The worst errors were 0.072063% and 0.23245%, respectively. The classical solver was more accurate. The comparison measured time to meet a target, with unequal errors. Cost-split has no cold-beam timing.

**Cases shown**

| Rank | ID | Archived peak | Replayed peak | First output | Last output |
| --- | --- | --- | --- | --- | --- |
| Easy | 2 | 0.2060831% | 0.2060831% | 0.0072858% | 0.20608% |
| Lower middle | 0 | 0.2186012% | 0.2186012% | 0.0074918% | 0.2186% |
| Worst | 5 | 0.2324542% | 0.2324542% | 0.0077427% | 0.23245% |

<details>
<summary>Initial conditions for the illustrated cases · rounded for display</summary>

| ID | $a$ | $k$ |
| --- | --- | --- |
| 2 | 0.0309444 | 0.502864 |
| 0 | 0.0311675 | 0.492173 |
| 5 | 0.0325762 | 0.499637 |

</details>

Velocity slice at $v_2=3$. The detail magnifies the positive beam in addition to the full velocity range.

#### Fields and errors

![Cold beams · trajectory errors for the three selected cases](figures/beam-errors.png)

![Cold beams · field energy on a logarithmic scale](figures/beam-energy.png)

**Cold beams · worst case 5**

![Cold beams · worst case 5 · detail of the positive velocity beam](figures/beam-5-zoom.png)

<details>
<summary>Full distribution, electron density and charge through time</summary>

![Cold beams · worst case 5 · full velocity range](figures/beam-5-field.png)

![Cold beams · worst case 5 · electron density](figures/beam-5-density.png)

![Cold beams · worst case 5 · net charge](figures/beam-5-charge.png)

</details>

<details>
<summary>Cold beams · lower middle case 0 · all fields and times</summary>

![Cold beams · lower middle case 0 · detail of the positive velocity beam](figures/beam-0-zoom.png)

![Cold beams · lower middle case 0 · full velocity range](figures/beam-0-field.png)

![Cold beams · lower middle case 0 · electron density](figures/beam-0-density.png)

![Cold beams · lower middle case 0 · net charge](figures/beam-0-charge.png)

</details>

<details>
<summary>Cold beams · easy case 2 · all fields and times</summary>

![Cold beams · easy case 2 · detail of the positive velocity beam](figures/beam-2-zoom.png)

![Cold beams · easy case 2 · full velocity range](figures/beam-2-field.png)

![Cold beams · easy case 2 · electron density](figures/beam-2-density.png)

![Cold beams · easy case 2 · net charge](figures/beam-2-charge.png)

</details>

[Run record](runs/beam_1/archive/output/result.json) · [all plotted arrays](runs/beam_1/archive/output) · largest absolute change from the archived frame scores 1.16e-16.

## Verification

All 8 completed jobs reproduced their frame scores. The revised negative controls are assessed separately below. The 5 earlier jobs failed before saving their first case because the field and the iteration counts used the same archive key. Amendment A1 renamed the diagnostics. No scores were retained from the failed jobs. Total allocation was 1,228 GPU-seconds (0.3411 GPU-hours), including 269 failed GPU-seconds.

Jobs ran on Tufts under `problem-gallery`. All accepted logs show `jax_backend=gpu`, float64 and highest matmul precision. Some nodes logged CPU affinity warnings. This study makes no performance estimate. Manifests and scheduler records accompany each job. All job directories were removed after checksum verification. The checked source is `7116436276277e71d563e8f193dd891cffe7afd7`. The paper comparison uses `0987569bbfb42f5b0100ef158670aa08a5fc7280`.

**Independent checks.** The spatial jobs read the saved coefficients back, used host evaluations of the coordinate networks or independent Fourier synthesis, and rescored the arrays. A second pass compared both fields to the original cost-split samples. Phase-space jobs reopened the saved coefficients, evaluated the learned factors independently in NumPy and accumulated direct differences over spatial blocks of the full reference. The archive retains block sums, slices and densities in place of entire four-dimensional trajectories. The local pass rechecks each block-based score and both controls. Recreating the entire reference requires the cluster run.

The worst normalized replay discrepancy was 6.27e-14, below the $10^{-8}$ tolerance. The archive and replay discrepancies are fractions, without the percentage multiplier.

An [additional offline check](verify_fields.py) reconstructed 240 model slices and 3,120 model density frames across all plasma settings from the saved coefficients and frozen weights. The [largest absolute discrepancy](checks/fields.json) was 1.24e-14 in simulation units.

| Family | Job | GPU | Seed | Replay max | Swap ratio min | Shift ratio min | Archive gap max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | [8490438](runs/b2_2/archive/logs/8490438.out) | A100-PCIE-40GB | 20260927 | 3.74e-15 | 35.53× | 16.24× | 2.15e-16 |
| Burgers 3D | [8490435](runs/b3_2/archive/logs/8490435.out) | A100-PCIE-40GB | 923801 | 1.51e-15 | 35.38× | 23.73× | 4.25e-17 |
| Vortex pair | [8490437](runs/easy_2/archive/logs/8490437.out) | A100-PCIE-40GB | 2026121803 | 3.39e-16 | 9,484.9× | 1,243.3× | 2.38e-17 |
| Double shear | [8490436](runs/shear_2/archive/logs/8490436.out) | A100-PCIE-40GB | 2026121903 | 3.72e-16 | 745.7× | 54.19× | 4.23e-17 |
| Navier–Stokes 3D · B | [8490433](runs/hard_2/archive/logs/8490433.out) | H200 | 2026121703 | 7.02e-15 | 537.7× | 298.5× | 7.45e-16 |
| Landau | [8490439](runs/landau_1/archive/logs/8490439.out) | A100-PCIE-40GB | 2026121802 | 4.43e-14 | 3.85× | 22.94× | 2.03e-16 |
| Two-stream | [8490440](runs/stream_1/archive/logs/8490440.out) | A100-PCIE-40GB | 2026121812 | 6.27e-14 | 1.01× | 291.0× | 6.77e-16 |
| Cold beams | [8490434](runs/beam_1/archive/logs/8490434.out) | H200 | 2026121852 | 1.50e-14 | 7.82× | 1,130.6× | 1.16e-16 |

### Negative controls by case

**Post-run correction A2.** We withdraw the earlier claim that all controls discriminate. The original rule could accept a small change at one time even when the wrong and correct peaks were almost identical. We now require each wrong peak to be at least **2×** the correct peak. This descriptive threshold asks for at least a doubling. It was chosen after seeing the results.

Take the maximum of each error trajectory over the same positive times, then divide the wrong peak by the true peak. For Burgers and the fluids we compare the current model with the next reference and use that reference’s initial norm. For plasma we compare the other model with the current reference. The first four weak-wave cases cycle within the timing cohort. Additional cases use the next case modulo the full cohort. The time control rotates model outputs one frame forward with wraparound.

**2 of 122 paired checks fail** across the archived settings. Both failures are case swaps for the same trajectory, one on each scoring lattice. Every time shift passes. We count the identical cold-beam scoring paths once. The checkpoint replays below repeat the accuracy setting to check reproducibility.

**The case swap fails to discriminate for two-stream case 4 at 64 steps.** On the full grid the swapped peak is 4.526% against 4.492% for the correct case, only 1.01×. The sampled ratio is 1.48×. This case is outside the original timing cohort. With 2,048 steps and the same tolerance, the full-grid swap ratio rises to 32.09×.

<details>
<summary>Burgers 2D · all cases and controls · 0 failed checks</summary>

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Scoring nodes | 0.49952% | 277.55% | 555.6× | 40.475% | 81.03× | Pass |
| 1 | 2 | Scoring nodes | 0.10674% | 83.762% | 784.7× | 41.055% | 384.6× | Pass |
| 2 | 3 | Scoring nodes | 0.37172% | 241.3% | 649.2× | 43.625% | 117.4× | Pass |
| 3 | 0 | Scoring nodes | 2.7488% | 97.66% | 35.53× | 44.642% | 16.24× | Pass |

</details>

<details>
<summary>Burgers 3D · all cases and controls · 0 failed checks</summary>

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Scoring nodes | 1.9337% | 68.42% | 35.38× | 45.892% | 23.73× | Pass |
| 1 | 2 | Scoring nodes | 0.35601% | 66.753% | 187.5× | 42.889% | 120.5× | Pass |
| 2 | 3 | Scoring nodes | 0.1714% | 91.554% | 534.2× | 45.647% | 266.3× | Pass |
| 3 | 0 | Scoring nodes | 0.37712% | 97.662% | 259.0× | 38.76% | 102.8× | Pass |

</details>

<details>
<summary>Vortex pair · all cases and controls · 0 failed checks</summary>

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Scoring nodes | 0.016597% | 173.05% | 10,426.9× | 20.635% | 1,243.3× | Pass |
| 1 | 2 | Scoring nodes | 0.0084079% | 140.92% | 16,761.0× | 21.868% | 2,600.9× | Pass |
| 2 | 3 | Scoring nodes | 0.0090545% | 130.02% | 14,359.2× | 26.242% | 2,898.2× | Pass |
| 3 | 0 | Scoring nodes | 0.014289% | 135.53% | 9,484.9× | 28.031% | 1,961.7× | Pass |

</details>

<details>
<summary>Double shear · all cases and controls · 0 failed checks</summary>

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Scoring nodes | 0.16834% | 164.98% | 980.0× | 12.925% | 76.78× | Pass |
| 1 | 2 | Scoring nodes | 0.17655% | 169.22% | 958.5× | 12% | 67.97× | Pass |
| 2 | 3 | Scoring nodes | 0.17653% | 157.01% | 889.4× | 13.109% | 74.26× | Pass |
| 3 | 0 | Scoring nodes | 0.21662% | 161.53% | 745.7× | 11.738% | 54.19× | Pass |

</details>

<details>
<summary>Navier–Stokes 3D · B · all cases and controls · 0 failed checks</summary>

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Scoring nodes | 0.24835% | 133.54% | 537.7× | 74.138% | 298.5× | Pass |
| 1 | 2 | Scoring nodes | 0.19891% | 139.41% | 700.9× | 74.022% | 372.1× | Pass |
| 2 | 3 | Scoring nodes | 0.13447% | 138.81% | 1,032.3× | 63.867% | 475.0× | Pass |
| 3 | 0 | Scoring nodes | 0.16353% | 130.76% | 799.6× | 59.677% | 364.9× | Pass |

</details>

<details>
<summary>Landau · all cases and controls · 0 failed checks</summary>

Sampled means $16^4$ at $t=8,16$. Full means $64^4$ at $t=4,8,12,16$. The extra cases were re-scored on both lattices. Only the original timing cases enter the sampled headline.

**Timing** · 64 steps · tolerance $10^{-10}$

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 5.6467% | 46.075% | 8.16× | 138.85% | 24.59× | Pass |
| 0 | 1 | Sampled | 4.647% | 44.838% | 9.65× | 155.34% | 33.43× | Pass |
| 1 | 2 | Full | 6.0577% | 24.042% | 3.97× | 138.95% | 22.94× | Pass |
| 1 | 2 | Sampled | 5.4715% | 22.706% | 4.15× | 155.02% | 28.33× | Pass |
| 2 | 3 | Full | 5.8939% | 40.167% | 6.82× | 138.84% | 23.56× | Pass |
| 2 | 3 | Sampled | 5.1372% | 36.546% | 7.11× | 155.49% | 30.27× | Pass |
| 3 | 0 | Full | 5.6196% | 21.616% | 3.85× | 138.88% | 24.71× | Pass |
| 3 | 0 | Sampled | 4.5937% | 21.453% | 4.67× | 155.26% | 33.80× | Pass |
| 4 | 5 | Full | 5.604% | 42.772% | 7.63× | 138.89% | 24.78× | Pass |
| 4 | 5 | Sampled | 4.569% | 43.005% | 9.41× | 155.21% | 33.97× | Pass |
| 5 | 0 | Full | 5.8556% | 37.196% | 6.35× | 138.83% | 23.71× | Pass |
| 5 | 0 | Sampled | 5.0567% | 35.092% | 6.94× | 155.54% | 30.76× | Pass |

**More steps** · 2,048 steps · tolerance $10^{-10}$

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 0.23585% | 50.63% | 214.7× | 138.4% | 586.8× | Pass |
| 0 | 1 | Sampled | 0.19127% | 48.249% | 252.3× | 154.95% | 810.1× | Pass |
| 1 | 2 | Full | 0.23546% | 19.303% | 81.98× | 138.69% | 589.0× | Pass |
| 1 | 2 | Sampled | 0.19478% | 18.691% | 95.96× | 154.71% | 794.3× | Pass |
| 2 | 3 | Full | 0.23599% | 35.921% | 152.2× | 138.53% | 587.0× | Pass |
| 2 | 3 | Sampled | 0.19695% | 33.613% | 170.7× | 155.14% | 787.7× | Pass |
| 3 | 0 | Full | 0.23287% | 21.666% | 93.04× | 138.4% | 594.3× | Pass |
| 3 | 0 | Sampled | 0.18868% | 21.512% | 114.0× | 154.86% | 820.8× | Pass |
| 4 | 5 | Full | 0.23458% | 46.469% | 198.1× | 138.41% | 590.0× | Pass |
| 4 | 5 | Sampled | 0.19009% | 44.967% | 236.6× | 154.81% | 814.4× | Pass |
| 5 | 0 | Full | 0.23545% | 34.714% | 147.4× | 138.49% | 588.2× | Pass |
| 5 | 0 | Sampled | 0.19674% | 33.841% | 172.0× | 155.18% | 788.8× | Pass |

**Tighter tolerance** · 2,048 steps · tolerance $10^{-13}$

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 0.23585% | 50.63% | 214.7× | 138.4% | 586.8× | Pass |
| 0 | 1 | Sampled | 0.19127% | 48.249% | 252.3× | 154.95% | 810.1× | Pass |
| 1 | 2 | Full | 0.23546% | 19.303% | 81.98× | 138.69% | 589.0× | Pass |
| 1 | 2 | Sampled | 0.19478% | 18.691% | 95.96× | 154.71% | 794.3× | Pass |
| 2 | 3 | Full | 0.23599% | 35.921% | 152.2× | 138.53% | 587.0× | Pass |
| 2 | 3 | Sampled | 0.19695% | 33.613% | 170.7× | 155.14% | 787.7× | Pass |
| 3 | 0 | Full | 0.23287% | 21.666% | 93.04× | 138.4% | 594.3× | Pass |
| 3 | 0 | Sampled | 0.18868% | 21.512% | 114.0× | 154.86% | 820.8× | Pass |
| 4 | 5 | Full | 0.23458% | 46.469% | 198.1× | 138.41% | 590.0× | Pass |
| 4 | 5 | Sampled | 0.19009% | 44.967% | 236.6× | 154.81% | 814.4× | Pass |
| 5 | 0 | Full | 0.23545% | 34.714% | 147.4× | 138.49% | 588.2× | Pass |
| 5 | 0 | Sampled | 0.19674% | 33.841% | 172.0× | 155.18% | 788.8× | Pass |

**Checkpoint replay** · 2,048 steps · tolerance $10^{-13}$

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 0.23585% | 50.63% | 214.7× | 138.4% | 586.8× | Pass |
| 0 | 1 | Sampled | 0.19127% | 48.249% | 252.3× | 154.95% | 810.1× | Pass |
| 1 | 2 | Full | 0.23546% | 19.303% | 81.98× | 138.69% | 589.0× | Pass |
| 1 | 2 | Sampled | 0.19478% | 18.691% | 95.96× | 154.71% | 794.3× | Pass |
| 2 | 3 | Full | 0.23599% | 35.921% | 152.2× | 138.53% | 587.0× | Pass |
| 2 | 3 | Sampled | 0.19695% | 33.613% | 170.7× | 155.14% | 787.7× | Pass |
| 3 | 0 | Full | 0.23287% | 21.666% | 93.04× | 138.4% | 594.3× | Pass |
| 3 | 0 | Sampled | 0.18868% | 21.512% | 114.0× | 154.86% | 820.8× | Pass |
| 4 | 5 | Full | 0.23458% | 46.469% | 198.1× | 138.41% | 590.0× | Pass |
| 4 | 5 | Sampled | 0.19009% | 44.967% | 236.6× | 154.81% | 814.4× | Pass |
| 5 | 0 | Full | 0.23545% | 34.714% | 147.4× | 138.49% | 588.2× | Pass |
| 5 | 0 | Sampled | 0.19674% | 33.841% | 172.0× | 155.18% | 788.8× | Pass |

</details>

<details>
<summary>Two-stream · all cases and controls · 2 failed checks</summary>

Sampled means $16^4$ at $t=8,16$. Full means $64^4$ at $t=4,8,12,16$. The extra cases were re-scored on both lattices. Only the original timing cases enter the sampled headline.

**Timing** · 64 steps · tolerance $10^{-10}$

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 4.672% | 41.346% | 8.85× | 2469.8% | 528.6× | Pass |
| 0 | 1 | Sampled | 2.9581% | 41.447% | 14.01× | 1060.3% | 358.4× | Pass |
| 1 | 2 | Full | 5.1544% | 13.471% | 2.61× | 2482.4% | 481.6× | Pass |
| 1 | 2 | Sampled | 3.5935% | 11.45% | 3.19× | 1045.6% | 291.0× | Pass |
| 2 | 3 | Full | 5.0594% | 32.02% | 6.33× | 2483.1% | 490.8× | Pass |
| 2 | 3 | Sampled | 3.4651% | 29.689% | 8.57× | 1050.4% | 303.1× | Pass |
| 3 | 0 | Full | 4.8541% | 26.369% | 5.43× | 2479.3% | 510.8× | Pass |
| 3 | 0 | Sampled | 3.1904% | 24.389% | 7.64× | 1057.5% | 331.5× | Pass |
| 4 | 5 | Full | 4.4923% | 4.5261% | 1.01× | 2455.5% | 546.6× | **FAIL** |
| 4 | 5 | Sampled | 2.7492% | 4.0802% | 1.48× | 1059.9% | 385.5× | **FAIL** |
| 5 | 0 | Full | 4.7066% | 51.966% | 11.04× | 2472.4% | 525.3× | Pass |
| 5 | 0 | Sampled | 3.0012% | 50.484% | 16.82× | 1060.1% | 353.2× | Pass |

**More steps** · 2,048 steps · tolerance $10^{-10}$

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 0.15553% | 42.586% | 273.8× | 2455% | 15,784.5× | Pass |
| 0 | 1 | Sampled | 0.15463% | 41.761% | 270.1× | 1053.2% | 6,811.2× | Pass |
| 1 | 2 | Full | 0.14304% | 9.9259% | 69.39× | 2470.1% | 17,268.7× | Pass |
| 1 | 2 | Sampled | 0.14188% | 9.8529% | 69.45× | 1039.8% | 7,329.2× | Pass |
| 2 | 3 | Full | 0.14472% | 28.633% | 197.9× | 2470.1% | 17,068.9× | Pass |
| 2 | 3 | Sampled | 0.14344% | 28.268% | 197.1× | 1044.3% | 7,280.2× | Pass |
| 3 | 0 | Full | 0.1494% | 23.012% | 154.0× | 2465.1% | 16,500.5× | Pass |
| 3 | 0 | Sampled | 0.14814% | 22.499% | 151.9× | 1050.9% | 7,093.4× | Pass |
| 4 | 5 | Full | 0.14935% | 4.7921% | 32.09× | 2440.3% | 16,340.2× | Pass |
| 4 | 5 | Sampled | 0.14759% | 4.781% | 32.39× | 1052.7% | 7,132.3× | Pass |
| 5 | 0 | Full | 0.14821% | 48.821% | 329.4× | 2457.6% | 16,582.0× | Pass |
| 5 | 0 | Sampled | 0.14667% | 48.826% | 332.9× | 1053.1% | 7,180.3× | Pass |

**Tighter tolerance** · 2,048 steps · tolerance $10^{-13}$

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 0.15553% | 42.586% | 273.8× | 2455% | 15,784.5× | Pass |
| 0 | 1 | Sampled | 0.15463% | 41.761% | 270.1× | 1053.2% | 6,811.2× | Pass |
| 1 | 2 | Full | 0.14304% | 9.9259% | 69.39× | 2470.1% | 17,268.7× | Pass |
| 1 | 2 | Sampled | 0.14188% | 9.8529% | 69.45× | 1039.8% | 7,329.2× | Pass |
| 2 | 3 | Full | 0.14472% | 28.633% | 197.9× | 2470.1% | 17,068.9× | Pass |
| 2 | 3 | Sampled | 0.14344% | 28.268% | 197.1× | 1044.3% | 7,280.2× | Pass |
| 3 | 0 | Full | 0.1494% | 23.012% | 154.0× | 2465.1% | 16,500.5× | Pass |
| 3 | 0 | Sampled | 0.14814% | 22.499% | 151.9× | 1050.9% | 7,093.5× | Pass |
| 4 | 5 | Full | 0.14935% | 4.7921% | 32.09× | 2440.3% | 16,340.2× | Pass |
| 4 | 5 | Sampled | 0.14759% | 4.781% | 32.39× | 1052.7% | 7,132.3× | Pass |
| 5 | 0 | Full | 0.14821% | 48.821% | 329.4× | 2457.6% | 16,582.0× | Pass |
| 5 | 0 | Sampled | 0.14667% | 48.826% | 332.9× | 1053.1% | 7,180.4× | Pass |

**Checkpoint replay** · 2,048 steps · tolerance $10^{-13}$

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 0.15553% | 42.586% | 273.8× | 2455% | 15,784.5× | Pass |
| 0 | 1 | Sampled | 0.15463% | 41.761% | 270.1× | 1053.2% | 6,811.2× | Pass |
| 1 | 2 | Full | 0.14304% | 9.9259% | 69.39× | 2470.1% | 17,268.7× | Pass |
| 1 | 2 | Sampled | 0.14188% | 9.8529% | 69.45× | 1039.8% | 7,329.2× | Pass |
| 2 | 3 | Full | 0.14472% | 28.633% | 197.9× | 2470.1% | 17,068.9× | Pass |
| 2 | 3 | Sampled | 0.14344% | 28.268% | 197.1× | 1044.3% | 7,280.2× | Pass |
| 3 | 0 | Full | 0.1494% | 23.012% | 154.0× | 2465.1% | 16,500.5× | Pass |
| 3 | 0 | Sampled | 0.14814% | 22.499% | 151.9× | 1050.9% | 7,093.5× | Pass |
| 4 | 5 | Full | 0.14935% | 4.7921% | 32.09× | 2440.3% | 16,340.2× | Pass |
| 4 | 5 | Sampled | 0.14759% | 4.781% | 32.39× | 1052.7% | 7,132.3× | Pass |
| 5 | 0 | Full | 0.14821% | 48.821% | 329.4× | 2457.6% | 16,582.0× | Pass |
| 5 | 0 | Sampled | 0.14667% | 48.826% | 332.9× | 1053.1% | 7,180.4× | Pass |

</details>

<details>
<summary>Cold beams · all cases and controls · 0 failed checks</summary>

| Case | Other ID | Grid | True peak | Swapped peak | Swap ratio | Shifted peak | Shift ratio | Control gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | Full | 0.2186% | 1.7101% | 7.82× | 266.37% | 1,218.5× | Pass |
| 1 | 2 | Full | 0.22637% | 4.5302% | 20.01× | 267.06% | 1,179.8× | Pass |
| 2 | 3 | Full | 0.20608% | 4.0044% | 19.43× | 261.41% | 1,268.4× | Pass |
| 3 | 4 | Full | 0.22347% | 1.7768% | 7.95× | 263.8% | 1,180.5× | Pass |
| 4 | 5 | Full | 0.21583% | 3.6635% | 16.97× | 260.33% | 1,206.2× | Pass |
| 5 | 0 | Full | 0.23245% | 4.1335% | 17.78× | 262.82% | 1,130.6× | Pass |

</details>

<details>
<summary>Attempts, code and data</summary>

| Attempt | Job | Status | GPU-seconds |
| --- | --- | --- | --- |
| pg_b2_1 | 8490418 | FAILED | 67 |
| pg_b2_2 | 8490438 | COMPLETED | 64 |
| pg_b3_1 | 8490415 | FAILED | 84 |
| pg_b3_2 | 8490435 | COMPLETED | 124 |
| pg_beam_1 | 8490434 | COMPLETED | 377 |
| pg_easy_1 | 8490417 | FAILED | 21 |
| pg_easy_2 | 8490437 | COMPLETED | 23 |
| pg_hard_1 | 8490414 | FAILED | 60 |
| pg_hard_2 | 8490433 | COMPLETED | 109 |
| pg_landau_1 | 8490439 | COMPLETED | 116 |
| pg_shear_1 | 8490416 | FAILED | 37 |
| pg_shear_2 | 8490436 | COMPLETED | 30 |
| pg_stream_1 | 8490440 | COMPLETED | 116 |

[Plan and checksums of the input scores](plan.json) · [independent score and rate data](checks/audit.json) · [source comparison](checks/context.json) · [collection script](cluster/collect.sh) · [reproduction instructions](README.md)

Each result JSON gives full precision settings, parameters, case IDs, job, device, code commit, grid, width, time steps, quadrature and source history. Input manifests identify the exact archived files. The B job verifies its external bank and head against the source hashes. No model was trained. The [cost-split report](../cost-split/REPORT.md) and its primary jobs supply all historical ladder entries. Historical comparisons are distinct from the plotted replays.

</details>

## One-page summary

**All same-setting error scores reproduced.** Columns headed “printed” and “replay” use the same cases and score. The separate accuracy column uses each study’s own metric. All percentages are provisional against finite references. No cross-family ranking or matched-time claim follows.

| Family | Width | Steps | Printed | Replay | Worst | Accuracy study | Why the columns differ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers 2D | 128 | 50 | 0.4356% | 0.43562% | 2.7488% | 0.414% | Different solver, truth and cohort |
| Burgers 3D | 256 | 25 | 0.3666% | 0.366562% | 1.9337% | 0.566% | Different solver, truth and cohort |
| Vortex pair | 64 | 40 | 0.01167% | 0.0116719% | 0.016597% | 0.01308% | Fewer steps and cases |
| Double shear | 64 | 80 | 0.1765% | 0.17654% | 0.21662% | 0.1773% | Fewer outputs and steps |
| Navier–Stokes 3D · B | 96 | 20 | 0.1812% | 0.181218% | 0.24835% | 0.17% | Same head, different reference and cases |
| Landau | 40 | 64 | 4.892% | 4.89207% | 5.4715% | 0.23546% | Shorter march and sampled score |
| Two-stream | 40 | 64 | 3.328% | 3.32775% | 3.5935% | 0.14878% | Shorter march and sampled score |
| Cold beams | 16 | 48 | 0.22103% | 0.221034% | 0.23245% | 0.22103% | Separate nonlinear study |

At 64 steps, Landau measured **4.89% sampled / 5.75% full** and two-stream **3.33% sampled / 4.78% full**. Sampled covers the four timed cases at two outputs. Full covers six cases at four outputs.

**The full 4D reference fields are not archived.** The full-grid Landau and two-stream errors come from block sums computed in jobs 8490439 and 8490440, respectively. We independently decoded the saved coefficients and re-scored the $16^4$ samples against upstream [r2l](../vlasov4d/runs/r2l/output/) (job 8411694) and [r2t](../vlasov4d/runs/r2t/output/) (job 8411695). The largest absolute difference in a sampled frame score was 1.28e-14. This checks the sampled step comparison only. A fresh full-grid check would require regenerating the reference fields.

**The case swap fails to discriminate for two-stream case 4 at 64 steps.** On the full grid the swapped peak is 4.526% against 4.492% for the correct case, only 1.01×. The sampled ratio is 1.48×. This case is outside the original timing cohort. With 2,048 steps and the same tolerance, the full-grid swap ratio rises to 32.09×.

The weak-wave accuracy replays gave 0.235458% on Landau and 0.148777% on two-stream. The original timing curves cannot be described as time to reach one percent. All primary timed families used different error levels on the two sides. The beam row comes from the large-grid study.

## Glossary

- **Case, seed, ID and cohort.** A case is one initial field and parameter set. A seed regenerates a table of inputs. The ID is its zero-based row. A cohort is a group of rows. Held-out means excluded from training.
- **Side, grid, mesh and score nodes.** Side counts samples per axis, or intervals between walls for Burgers. A grid or mesh is the whole array. Score nodes are the common locations used to compare answers. A strip is one repeated part of a periodic square.
- **Rank and parameters.** Easy and worst mean the smallest and largest archived peaks. Middle denotes the lower middle rank. In the input tables, $c$ is a center, $w$ a width, $d$ a separation, $\nu$ a viscosity and $\gamma$ a relative vortex strength. Each blob is one Gaussian bump with weight $\rho$. The symbols $a$ and $b$ specify amplitudes. A wave number $k$ sets spatial frequency.
- **Step, frame, output and peak.** A step advances the state once. A frame is a saved state. Outputs are requested frames. Peak is the largest error over included times. Worst is the largest peak over cases. Median is the middle of the sorted peaks. An outlier exceeds three times that median.
- **Printed, archived and replayed.** Printed is the rounded source median. Archived is the score from a particular saved run. Replay is a new calculation with that run’s settings. A dash indicates an absent or unrepeated comparison. Provisional refers to uncertainty in the numerical reference.
- **Bank, span, coefficients, width and head.** A bank stores reusable shapes. Their weighted sums form a span. Coefficients are the weights. Width counts shapes used. A head turns a shorter list of latent variables into coefficients. POD finds shapes by decomposing training snapshots into orthogonal directions. A checkpoint is the stored trained model.
- **Projection, tests, residual and quadrature.** Projection fits a field in a smaller space. A residual measures the equation left unsatisfied. Tests average that residual against smooth patterns. Quadrature approximates integrals by weighted samples. Off-grid samples are independent of the requested display grid. A tensor stores interactions among shapes. QR makes directions orthogonal and isolates a triangular solve.
- **Galerkin and LSPG.** Galerkin enforces the projected equation in the trial directions. Least-squares Petrov–Galerkin minimizes squared tested residuals for a discrete time step. The model columns describe this small solve. Encoding and decoding convert between fields and coefficients.
- **CC, UB, CN, AB2, BDF2 and Strang.** CC uses centered differences and Crank–Nicolson time averaging with damped startup. UB takes the upstream difference with backward Euler. AB2 extrapolates from two advective terms. BDF2 is an implicit two-step backward difference. Strang splits transport into two half drifts around a full electric kick. Centered Strang uses the finite-difference transport symbol.
- **FD, FFT, spectral and Nyquist.** Finite differences combine neighboring values. The fast Fourier transform changes between samples and periodic waves. Spectral methods differentiate waves by frequency. Nyquist is the highest resolvable frequency. Dealiasing removes high modes before they fold into lower ones. CNAB2 combines CN and AB2. Strip is the repeating-domain spectral solve.
- **Newton, Gauss–Newton and LM.** Newton solves a linear approximation at each iteration. Gauss–Newton uses a least-squares approximation. Levenberg–Marquardt adds damping. Stationarity measures the remaining slope. A fixed point repeats an update until its residual is small. A tolerance is a stopping threshold.
- **BiCGStab, CG, MGPCG and FD-FFT.** These are ways to solve linear equations. BiCGStab handles nonsymmetric systems. Conjugate gradients (CG) uses symmetry. MGPCG uses coarser grids to improve CG. A preconditioner makes the linear solve easier. FD-FFT inverts the discrete equations using Fourier modes.
- **Vorticity, density and rate.** Vorticity measures local rotation. A streamfunction generates divergence-free velocity. The plasma ripple is departure from the background distribution. A negative amplitude rate means damping and a positive rate means growth. A logarithmic axis gives equal space to equal ratios.
- **Linear rate and fitted rate.** Linear theory predicts growth or decay of a tiny wave in isolation. A fit estimates that rate from a finite time series. The timed and accuracy fits use the settings of the respective historical studies. In the cumulative comparison, each row keeps the preceding changes. Full scores include every grid point and every accuracy output. Timing scores use the smaller historical sample.
- **Reference, E0 and Richardson extrapolation.** A reference is a separate numerical approximation. E0 identifies the earlier refined Burgers reference. Richardson extrapolation estimates remaining error from changes as the grid and step shrink.
- **Job, GPU, commit and gates.** A job is a scheduler allocation on one graphics processor. GPU-seconds measure allocated time. A commit pins code. Replay max is the largest normalized reconstruction or score disagreement. Swap and shift minima are the smallest ratios of a deliberately wrong peak to its correct peak. The other ID identifies the substituted reference or model. A failed ratio means the wrong pairing changes the peak too little to identify the mistake reliably. Archive gap is the largest absolute change from source frame errors. A checksum detects altered files.
