# Incompressible evolution with trained scalar quadtree leaves

This describes the implementation measured in this folder. Results and their qualification status are generated separately in SUMMARY.md from retained run files.

The periodic incompressible equations use vorticity and streamfunction:

$$
\partial_t\omega+u\partial_x\omega+v\partial_y\omega=\nu\Delta\omega,
\qquad -\Delta\psi=\omega,\qquad (u,v)=(\partial_y\psi,-\partial_x\psi).
$$

A nonoverlapping quadtree carries polynomial, trained nonlinear, or linear POD leaves. On each nonlinear leaf, the shared network produces tensor Legendre coefficients. A constant coefficient is an independent physical coordinate. The standard architecture also has an independent amplitude. The homogeneous architecture replaces that scale/shape factorization by

$$
D(z,c)=Bz+\lVert z\rVert\,f_\theta(z/\lVert z\rVert,c),
$$

with its constant coefficient set to zero. Here both the skip basis and angular network are learned; the conditioning scalar combines the known leaf level and viscosity. A small radius regularizer defines the map at zero. Training uses independently generated flows, exact square symmetries, reconstruction loss, and optionally the directional derivative of the autoencoder along the physical vorticity rate. The development references never enter training. The POD control uses the same samples and rate weighting, with a separate linear basis at each level and the same total independent coordinates per reduced leaf.

The trained-complement variant makes a tensor polynomial of degree one or two independent of the decoder. Those coefficients are removed before normalizing the training shapes and rates, and the learned map is identically zero in those coefficient slots. Thus the latent space is trained for the remaining shape, rather than removing low modes from a previously trained map. Its POD control receives exactly the same independent polynomial coefficients and uses a learned linear basis for the remaining coordinates. Discrete moment correction accounts for the grid quadrature's coupling between low and high Legendre modes.

At every RK4 stage, the current leaf field is reconstructed on a periodic uniform grid. FFTs solve the streamfunction equation and apply a symmetrically filtered, skew-symmetric advection action plus spectral diffusion. The rate is first integrated against the full tensor Legendre test basis, whose dimension exceeds the nonlinear leaf's coordinate count. The resulting weak coefficient load is then projected onto the decoder tangent using the matching discrete mass matrix. If $J$ is the sampled representation tangent and $W$ the grid quadrature, the nonlinear coordinate rate solves

$$
(J^T WJ+\Lambda)\dot z=J^T W\mathcal R(\omega).
$$

The diagonal regularizer $\Lambda$ is scaled by the tangent mass diagonal. Constant coefficients are explicit, and projection preserves each leaf's discrete integral. In the homogeneous limit with both radius and tangent-mass regularization removed, the field lies in its tangent span, so the tangent projection inherits the skew action's discrete energy property. The numerical fixtures check the actual regularized implementation and its conservation residuals; the limiting identity is not an exact conservation claim for every implemented trajectory.

The FFT grid is **auxiliary storage and computation**, fully included in solve time; it is never independently advanced in the reduced solver. This is a global Fourier coupling for a periodic benchmark, not a local DG flux or a general tree Poisson solver. Polynomial and POD controls use this same coupling and quadrature. A separately labeled direct-grid diagnostic tests the action and the complete polynomial-space limit.

```mermaid
flowchart TD
    weights[Fixed trained decoder or POD weights]:::trained
    subgraph timed[Timed solve]
        state[Adaptive leaf coordinates]:::evolved
        reconstruct[Leaf reconstruction]:::scratch
        fft[Auxiliary grid: FFT Poisson and weak action]:::scratch
        tangent[Leaf mass solve and RK4 update]:::scratch
        adapt[Predictor, tree selection and fitting]:::scratch
        state --> reconstruct --> fft --> tangent --> state
        fft --> adapt --> state
        state --> saved[Retained output leaf states]:::evolved
    end
    weights --> reconstruct
    weights --> tangent
    weights --> adapt
    saved --> score[Velocity error scoring outside timer]
    reference[Development spectral reference] --> score
    classDef trained fill:#d9ead3,stroke:#38761d,color:#111;
    classDef evolved fill:#fce5cd,stroke:#b45f06,color:#111;
    classDef scratch fill:#d9eaf7,stroke:#16537e,color:#111;
```

At fixed physical intervals, the solver forms a short rate predictor, then builds a top-down tree from its own state. The indicator is leaf width squared times the local vorticity RMS fitting error. An alternative tangent predictor is retained as an experimental arm. The economical policy chooses a reduced leaf when it passes and uses fewer coordinates than the polynomial alternative. Coarsening uses a stricter threshold; existing latent coordinates are considered as fitting initial guesses. Polynomial fallback remains available. Reference solutions are used only after the solve for scoring.

Final benchmark timing starts before analytic initial-field evaluation and initial tree fitting, and includes adaptation, fitting, Poisson work, integration, and retention of output leaf states. Earlier pilots evaluated the analytic field before timing and are labeled in SUMMARY.md. Reference scoring is outside that timer. Cold compilation and every warm repetition are retained. Means of evolved coordinate counts are weighted by physical time. Fixed network weights, tree bookkeeping, and FFT scratch are additional storage, not evolved unknowns; the released solver's count likewise refers to its evolved coefficients.

Early state-only pilot models used float32 sample storage despite double-precision computation. These are retained as exploratory history. The rate and homogeneous training suites regenerate coefficients and rates in float64, and the final selected model must come from those suites. State, mass solves, trained weights, scoring and matrix multiplication precision are checked for the final comparison.

## Glossary

- **Vorticity:** the local rotation of the velocity field, represented by one scalar here.
- **Streamfunction:** a scalar whose derivatives give divergence-free velocity.
- **Poisson solve:** the global equation used to obtain that streamfunction.
- **FFT:** fast Fourier transform, used for periodic differentiation and the Poisson inverse.
- **Quadtree / leaf / level:** recursively subdivided squares, their active cells, and subdivision depth.
- **Legendre coefficients:** weights of orthogonal polynomial shapes inside a leaf.
- **POD:** a linear basis learned from snapshot covariance.
- **Decoder / latent coordinates:** the shared trained field map and each leaf's small evolving input vector.
- **Tangent / mass matrix:** derivatives of that map and their quadrature inner products.
- **RK4:** classical four-stage Runge–Kutta integration.
- **Skew action:** an advection discretization whose self-inner-product vanishes.
- **DG:** discontinuous Galerkin, the released solver's local flux formulation.
- **RMS:** root mean square.
- **Hysteresis:** stricter merging than retention, to reduce representation switching.
- **Cold / warm:** first compiled execution / execution using cached kernels.
- **Evolved unknowns:** independent coordinates advanced by the time integrator.

## Round 2: local tree coupling and matched controls

The first-round speedup over the released solver is a formulation result. A
learned-leaf claim now requires lower evolved coordinate count and lower warm
cost than both the polynomial and equal-size POD controls in the same
incompressible formulation on each development case. The final repeated job
must also include classical uniform pseudo-spectral resolution/step sweeps.
The original reports are preserved as `R1-REPORT.md` and `R1-SUMMARY.md`.

The native solver stores only a balanced quadtree. Streamfunction coefficients
on that tree solve a periodic symmetric interior penalty (SIP) weak Poisson
system. For scalar trial and test functions $\psi$ and $v$, its bilinear form is

$$
a(\psi,v)=\sum_K\int_K\nabla\psi\cdot\nabla v
-\sum_F\int_F\{\partial_n\psi\}[v]
-\sum_F\int_F\{\partial_n v\}[\psi]
+\sum_F\int_F\frac{4(p_\psi+1)^2}{h_F}[\psi][v].
$$

Face integrals use the fine subface on nonconforming interfaces. The constant
nullspace is removed, and the computed streamfunction is given zero mean.
GPU conjugate gradients (CG) solve the symmetric stiffness system, warm-started
from the preceding Runge–Kutta stage. Every invocation reports the actual
relative residual, iteration count and tolerance. Initial pilots used local
block inverses plus a continuous bilinear coarse correction. The stronger
implementation uses a symmetric two-level cycle with damped block-Jacobi
pre/post-smoothing and exact Galerkin correction in the fixed level-two DG
space. Its prolongation/restriction is block-sparse. The coarse inverse has
size $16(p_\psi+1)^2$, additional fixed workspace; it is built and charged when
the mesh changes. There is no FFT or uniform-grid field in native online work.

Velocity inside a leaf is the rotated polynomial gradient of the solved
streamfunction. The vorticity action uses conservative volume terms and a
local Lax–Friedrichs flux with averaged normal velocity. Diffusion uses the
released alternating LDG gradient/flux construction. All rate loads are
integrated against polynomial test modes before projection onto a trained
leaf's tangent; no pointwise residual is minimized. The SIP streamfunction
is discontinuous, so global normal-velocity continuity is an approximation
that improves with refinement, rather than an exact discrete claim.

The compact native arm uses cubic output and optional richer streamfunctions.
The higher-order arm uses trained order-eight output, cubic polynomial fallback,
and streamfunction orders four, six or eight. Its reduced leaf can replace
several cubic leaves. All arms have equally sized POD controls learned from
the same independent data. At output order $q$, $2q$ Gauss points per axis give
four times as many quadrature points as test modes. Polynomial and reduced
leaves in an arm share its quadrature, Poisson space, fluxes and time-step
checks. Elliptic coefficients are reported as auxiliary unknowns alongside
the evolved coordinate count; they are not independently time-integrated.

The stronger classical comparison also measures a natural cubic vorticity
action with the same richer streamfunction space, and a full degree-seven
polynomial action. The former uses eight Gauss points per axis; the latter
and the order-eight trained/POD arms use sixteen. Each control receives its
own measured stable time-step multipliers. Earlier pilots embedding cubic
vorticity in the higher-order lifting action remain labeled as provisional;
they cannot establish a learned-leaf advantage over the natural cubic action.

Regridding uses the current local field and a short local DG rate predictor.
Restriction/prolongation of polynomial moments across the dyadic hierarchy
is exact. Neural coordinates are fitted to those moments. No uniform-grid
render is used for native fitting or adaptation. Streamfunction warm starts
are transferred by the same local moment operations. Balancing-induced
children are checked again and refined if needed. Scoring differentiates
the saved tree streamfunction on the common scoring points outside the solve
timer; it does not substitute an FFT velocity for the native method.

The FFT arm retains its original action but now batches trained leaves across
levels, fuses decoder values and tangents, reuses unchanged coordinates when
transferred coefficients agree to roundoff, and uses a small fused SPD solve
for each regularized tangent Gram system. Constant POD mass inverses are
precomputed. Larger time steps, fewer fitting iterations, longer adaptation
intervals and a state-only indicator are measured ablations, not presumed
improvements. Failures and underrefinement remain in the complete sweeps.

The uniform classical baseline directly advances periodic Fourier vorticity
with two-thirds dealiasing, an exact viscous integrating factor and RK4. Its
initial evaluation, transforms, integration and retained outputs are timed.
Resolution and time-step factors are swept, and velocity errors use the same
reference, scoring grid and output times as both tree versions.
The original nodal-initialization baseline is retained, and a stronger compact
Fourier Galerkin version is added. For FFT width $N$, it stores only modes
$-K,\ldots,K$, with $K=\lfloor(N-1)/3\rfloor$ and real dimension $(2K+1)^2$.
Products use zero-padded FFT scratch with $N^2$ values. Its analytic initial
field is evaluated on width $\max(1024,4N)$ and Fourier-projected inside the
timer, avoiding coarse-grid initial aliasing. The active Fourier dimension
and scratch grid width are both reported. No interpolation of error or cost
between measured settings is used for the equal-error comparison.

```mermaid
flowchart TD
    trained[Fixed trained decoder or POD weights]:::weights
    state[Balanced tree: evolving vorticity coordinates]:::state
    decode[Local coefficient reconstruction]:::work
    poisson[Tree SIP Poisson: warm CG and geometric coarse cycle]:::work
    velocity[Rotated streamfunction gradient on each leaf]:::work
    action[Local weak volumes, face fluxes and diffusion]:::work
    tangent[Leaf tangent projection and RK4]:::work
    adapt[Local predictor and exact moment transfers]:::work
    state --> decode --> poisson --> velocity --> action --> tangent --> state
    trained --> decode
    trained --> tangent
    action --> adapt --> state
    classDef weights fill:#d9ead3,stroke:#38761d,color:#111;
    classDef state fill:#fce5cd,stroke:#b45f06,color:#111;
    classDef work fill:#d9eaf7,stroke:#16537e,color:#111;
```

Additional glossary: **SIP** is symmetric interior penalty, a weak elliptic
method joining neighboring cells; **LDG** is local discontinuous Galerkin
for diffusion; **CG** is conjugate gradients; **Galerkin coarse correction**
solves the same operator in a smaller nested space; **Jacobi smoothing** uses
local diagonal-block inverses; **nullspace/gauge** is the arbitrary constant
in streamfunction and the zero-mean convention that fixes it; **auxiliary
elliptic unknowns** are streamfunction coefficients solved each stage;
**normal continuity** means matching velocity across a shared face;
**integrating factor** treats linear viscous decay exactly within each step.

### Degree-aware native correction

`treehp6` keeps the same trained output, POD, streamfunction and face coupling,
but its LDG auxiliary gradient lives in each cell's actual polynomial space.
Cubic fallback cells retain only cubic gradient modes before the divergence;
trained/POD and full degree-seven cells retain the complete order-eight space.
The common face flux is conservative across both degree and mesh changes.
Uniform and mixed-tree fixtures match the natural cubic and full degree-seven
actions at matched quadrature to roundoff, and check mixed-degree circulation
conservation and viscous energy dissipation. The natural eight-point cubic
control differs through quadrature of the nonlinear LF speed (pointwise maximum
and absolute velocity); its constant-velocity limit also matches to roundoff.

Its candidate step bound uses the released method's measured eigenvalue rule
at each actual cell degree and width:

$$
\Lambda=\max_K\left(1.2q_K^2\frac{U_*}{h_K}
 +4.2\nu q_K^4\frac{1}{h_K^2}\right),\qquad
\Delta t_{\max}=s\,\frac{0.7\times2.78}{\Lambda},\qquad U_*=1.5.
$$

Here $q_K$ is four on cubic cells and eight on trained/POD or full seventh-degree
cells; $s$ is the measured step multiplier. This is a candidate estimate, not a
rigorous nonlinear stability guarantee; every selected row still needs the
independent field half-step check. Pure cubic controls use their natural
lower-order action with this same estimate. Earlier embedded-cubic and global
high-order step-bound pilots remain visible and cannot establish a final
learned-leaf win.

The measured `enrich` leaf policy first tests the cubic indicator and tries a
trained/POD leaf only where cubic would refine. It thus spends higher-order
work on avoiding refinement; passing smooth cubic cells skip both fitting and
higher-order lifting. The `economical` policy tries the reduced representation
also when cubic passes, minimizing per-cell evolving coordinates. Both policies
are recorded explicitly and offered to the identical POD control. This policy
ablation changes neither the trained weights nor the underlying hp operator.

The native polynomial controls include `polyhp`: an all-cubic run through the
same higher-order action, quadrature, adaptive indicator and degree-aware
lifting used by the reduced leaves. The natural lower-quadrature cubic solver
and full degree-seven solver are retained as additional stronger alternatives.
A learned-leaf claim must beat the qualified polynomial frontier and matched
POD control, and must actually evolve nonzero trained-leaf coordinates.

Final elliptic qualification compares a complete independent trajectory at
$\min(\epsilon/10,10^{-7})$ with the candidate residual target $\epsilon$.
Both trajectories must meet the reference error ceiling and their output-field
gap must meet the same declared gate. Actual residuals are reported, and all
validation compute is included in GPU accounting.

### Exact reuse in untimed output rendering

The final measurement driver repeats every complete solve, initial condition, adaptation and saved output. To reduce validation overhead within the GPU allocation, it can memoize only the untimed conversion of an output state to scoring-grid velocity. A cache is local to one fixed configuration and accepts only plain complete numerical states. Reuse requires equality of their full serialized bytes, verified after a SHA256 lookup; unsupported objects are rejected. Per-output digests and reuse flags are retained. Relative errors are calculated afresh against the current output-time reference. Counts and costs always come from the current invocation. Half-step and tighter-Poisson trajectories are independently solved and freshly rendered. No solver state, trajectory, timing or approximate field is reused.

The CPU-only fixture checks independent identical copies, mutations in all four state formats, read-only cached field arrays and rejection of unsupported objects. SHA256 means a content fingerprint; byte-identical means every stored state value and its numerical representation agree exactly.

### Compiled-code reuse and independent runs

Within one case and leaf family, the driver keeps compiled operators across the threshold/step sweep. Each solve reconstructs the initial field, tree and coordinates, resets the iterative streamfunction guess, and recomputes geometry. Only compiled functions and immutable algebra tables persist. The first preparatory solve at a setting may thus inherit code compiled by an earlier setting or validation. Five subsequent fresh solves define its warm repetition array; every online operation, including any new-shape compilation, is timed and retained. Kernel-cache growth is a diagnostic, never a reason to remove or select a timing. A reset fixture compares a reused solver with a freshly constructed solver after changing the threshold.

For trained polynomial complements and aggressive FFT steps, the legacy `quarter_check` field stores a fresh reference trajectory at multiplier $\min(s/4,0.25)$ relative to the nominal step. Qualification uses its actual multiplier, error and field gap, in addition to the independent half-step trajectory. This reaches the resolved range that invalidated an earlier complement result, even when the proposed main step is much larger. All validation work is charged to allocation hours but lies outside the main solve timer.
