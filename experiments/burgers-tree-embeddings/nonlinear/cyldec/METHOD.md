# Incompressible velocity projection on the cylinder tree

Implementation note for the incompressible polynomial, trained nonlinear and POD leaf solvers. Developed-force qualification, independent training and measured comparisons are recorded in the generated report.

Velocity uses tensor Legendre polynomials of degree $p$ on each leaf. Pressure tests use degree $p-1$. Let $M$ be the diagonal velocity mass matrix and $D$ the integrated weak divergence. Interior faces use the average normal velocity, integrated on the finer subface. Inflow and wall normal velocities are prescribed; the outlet uses the interior trace. Thus the discrete constraint is

$$D u+b=0,$$

where $b$ is the time-independent inflow load. The momentum rate $r(u)$ includes conservative velocity fluxes, local discontinuous Galerkin diffusion, the Brinkman force $-\chi u/\eta$, and a mild outlet relaxation toward the parabolic channel profile. Pressure and the corrected rate satisfy

$$
A p=-D r(u),\qquad A=D M^{-1}D^T,\qquad
\dot u=r(u)+M^{-1}D^T p.
$$

The physical gradient has the opposite sign to this mass adjoint. A linear pressure fixture checks the sign and boundary terms. The outlet sets the natural zero-pressure convention; inflow and walls impose pressure's corresponding natural derivative through the projected velocity equations. The instantaneous projection after initial fitting or regridding uses the same matrix. The constraint is discrete: lower-degree pressure tests do not imply pointwise zero divergence.

The symmetric positive pressure system uses warm-started conjugate gradients and a geometric multilevel cycle. Each level coarsens complete sibling groups; prolongation exactly restricts parent polynomial shapes to children. Coarse operators are Galerkin products, local block Jacobi smoothing is symmetric, and only the root pressure system is densely inverted. Fine operators remain sparse on the tree. Every setup and solve is charged online.

The pilot advances the projected rate with two-stage SSP Runge–Kutta. Viscosity and Brinkman damping are currently explicit. This differs from the initial implementation plan's implicit damping: the explicit pilot makes the projection operator constant between regrids, providing a simpler first verification. Its potentially restrictive step bound will be measured before considering an implicit variant. At each regrid, velocity is transferred by exact polynomial child restriction or parent $L^2$ projection, then reprojected to the new discrete divergence constraint.

The cylinder mask and force integral are imported conceptually from the released solver: a smoothed indicator inset into the body, with the surface leaves forced to the deepest level. Drag and lift are the integrated penalization force; pressure is evaluated at the benchmark's front and back probes. Initial projection, pressure residual and force transients must all be assessed before those statistics support a physical claim.

## Glossary

Velocity coefficients: independent time-evolved Legendre weights. Pressure tests: polynomial functions used to measure divergence. Mass matrix: cell-area weights in the velocity inner product. Mass adjoint: transpose with those weights accounted for. SSP Runge–Kutta: a two-stage explicit time integrator. Brinkman force: damping that approximates the immersed stationary cylinder. Galerkin product: the fine pressure operator restricted to a smaller nested space. Block Jacobi: independent local approximate solves used for smoothing. Warm start: the previous pressure supplied as an iterative initial guess. Discrete constraint: divergence tested only against the declared pressure space.

## Implicit polynomial variant

The second polynomial variant uses the identical LDG diffusion operator assembled as a sparse symmetric positive stiffness matrix $K$. A direct fixture checks its complete affine action, including inflow, walls, immersed damping and outlet sponge, against the explicit kernel. With variable step ratio $r=\Delta t_n/\Delta t_{n-1}$, define $\alpha=(1+2r)/(1+r)$. A velocity solve treats viscosity and damping implicitly and extrapolates the conservative transport rate. The subsequent incremental pressure projection is

$$
A\phi=-\frac{\alpha}{\Delta t_n}(D v+b),\qquad
u^{n+1}=v+\frac{\Delta t_n}{\alpha}M^{-1}D^T\phi,\qquad
p^{n+1}=p^n+\phi.
$$

Here $v$ is the tentative velocity, $u^{n+1}$ is the final velocity and $\nu$ denotes viscosity. The first step and each mesh-change restart use backward Euler. The previous pressure is transferred on mesh changes. Velocity conjugate gradients use cell-block preconditioning; pressure retains the geometric multilevel cycle. Both actual residuals and iteration counts are retained. Force is reported from the final velocity; the difference from the implicitly damped tentative velocity is retained as a splitting diagnostic. Time-step checks must resolve this discrepancy before forces qualify.

## Prospective trained complement

The candidate architecture augments independent low polynomial velocity coefficients with a trained nonlinear map into an orthonormal divergence-free complement. This complement consists of curls of polynomial streamfunctions that vanish on the leaf faces, with all components overlapping the low velocity space removed. Consequently the added velocity has zero normal trace and is orthogonal to the low space. The pressure constraint and its adjoint then act on the low coordinates, while the trained complement carries interior structure. The polynomial constraints are fixed physical structure, not training; learned nonlinear and POD maps must be fitted on the same independent flow snapshots. The current complement fixture establishes only those invariants, not representational usefulness or a learned-leaf result.

## Mixed implicit/explicit prototype

The implemented mixed prototype writes velocity coefficients as

$$a=I_B b+E D_\theta(z,c),$$

where $b$ are independent low polynomial coefficients, $E$ is the orthonormal constrained polynomial complement, and $D_\theta$ is a trained nonlinear map with the known physical leaf size encoded in $c$. For POD, the same term is a fitted linear map with the same coordinate count. The low and complement spaces are orthogonal; the complement is divergence-free with zero normal trace, so the tree divergence constraint acts only on $b$. The shared decoder uses a fitted linear skip and a homogeneous learned angular correction, with a small radial regularizer. A fitted one-pass encoder initializes new leaf coordinates.

Let $R(a)$ be the complete degree-aware weak momentum rate. Its complement projection advances the nonlinear coordinates through

$$\dot z=(J^TJ+\Lambda)^{-1}J^T E^TR(a),\qquad J=\partial_z D_\theta.$$

The low implicit block $K_{BB}$ is assembled from the same LDG auxiliary-gradient spaces as the full weak action: low-order gradients on polynomial leaves and richer gradients on reduced leaves. Its equality to the low rows of the full action is tested. Define

$$F_B(a)=R_B(a)+M_B^{-1}K_{BB}b.$$

Variable-step BDF2 advances the low velocity with $K_{BB}$ implicit and $F_B$ extrapolated. Variable-step Adams–Bashforth advances the complement explicitly:

$$
z^{n+1}=z^n+\Delta t_n\left[(1+r/2)\dot z^n-(r/2)\dot z^{n-1}\right].
$$

The usual low-space pressure correction follows the implicit low solve. Body leaves remain polynomial, so body damping is implicit everywhere it acts. The complement retains an explicit high-order viscosity limit; each measured step bound uses the actual leaf width and type. The first step after initialization or a mesh/type change restarts at first order. Sensitivity checks, rather than a presumed order claim, must qualify the complete adaptive trajectory.

A top-down selector forms exact parent moments from the current state and a short weak-rate predictor. Smooth candidates keep the low polynomial. A reduced leaf may avoid refinement only if its fitted current and predicted fields meet the threshold, including the high-order output tail. Geometry forces surface refinement. Stricter coarsening, separate reduced entry/exit thresholds and exact reuse of unchanged latent coordinates provide hysteresis. Balancing closes the tree, with newly required children rechecked. These operations use the solver's own fields; scored references are excluded.

Neural/POD evaluation gathers only the active reduced leaves into padded batches and scatters their reconstructed coefficients and coordinate rates back. Its value and tangent projections match the original full padded evaluation exactly in the arithmetic fixture. Full weak quadrature remains auxiliary computation and is charged; this is not a claim of per-leaf hyper-reduction.

Additional glossary: $I_B$ embeds low velocity coefficients; $E$ spans the admissible higher polynomial corrections; $J$ is the decoder tangent; $\Lambda$ regularizes its small mass solve; $K_{BB}$ is the low velocity block of implicit viscosity/damping; Adams–Bashforth is an explicit history-based time step; hysteresis uses different thresholds to enter and leave a representation; output tail is the highest-order coefficient shell used to detect unresolved shape. These are implementation descriptions, not trained-flow performance results.

## Force sampling

The new assessment fits parabolic extrema directly to three neighboring native time samples and keeps well-separated positive lift maxima. Complete cycles provide period and amplitude spreads. The benchmark pressure probe uses the half-period phase; drag extrema are refined on the same native samples. The older released resampling estimator is retained beside the new statistics for traceability. An exactly periodic analytic fixture demonstrates that refining extrema after piecewise-linear resampling introduces spurious period variation; fitting the native samples removes that artifact without changing admission thresholds. This correction was fixed before either full polynomial force history completed.

## Optional tree pressure factorization

A second backend factors the same sparse compatible pressure matrix with SuperLU on the host and reuses its factors until the topology changes. A synchronous callback includes host solves and GPU transfers in the online path; regridding includes factorization. The actual pressure residual is evaluated on the GPU. The cache holds at most four recent factors, and each result records the active factor nonzeros and construction time. This remains a tree operator without uniform-grid rendering. No iterative tolerance is meaningful for this backend: qualification compares its backward residual and complete flow against the tight iterative solver. The local algebra and trajectory equivalence fixture establishes correctness only; runtime must be measured in a common allocation.

Additional glossary: sparse LU is a factorization that solves a sparse linear system directly; a backward residual measures how closely the computed pressure satisfies that system; a callback transfers control and data between the GPU program and the host CPU.

## Polynomial-complement control

The stronger polynomial control evolves every coordinate of the same constrained complement. Its map is $D(z)=z$, so its tangent mass is the identity and no shape is fitted from data. It shares the richer quadrature, gradient space, top-down acceptance test and switching hysteresis with trained/POD leaves. This controls for the benefit of the representation format and its refinement test. The low polynomial and natural polynomial implementations remain additional controls. All independent bulk and enrichment coordinates are counted; the fixed complement, pressure and reconstructed quadrature fields are auxiliary storage.

## Evolved state count

Count convention: every active time-updated bulk velocity coefficient and active enrichment coordinate is charged. The incompressibility relations are not used to discount the bulk count. For low polynomial degree $p$, the stored evolving coefficient count is

$$N_{\mathrm{evolved}}=2(p+1)^2N_{\mathrm{leaf}}+kN_{\mathrm{enriched}}.$$

Pressure, reconstructed fields, padding and time-integrator history/work arrays are auxiliary storage, with their computation included in elapsed time. This is a computational state-count convention, not the dimension of a smallest parametrization of the global divergence-free constraint set.

## Glossary for the learned comparison

Bulk coordinates: the low polynomial velocity coefficients updated by the integrator. Enrichment: extra local velocity structure beyond that low space. Constrained complement: higher polynomial velocity fields that preserve the declared divergence and normal-trace conditions. Full polynomial complement: all of those coefficients evolved directly, without training. Tangent mass: the small matrix converting a weak momentum load into coordinate rates. Additivity defect: a check that decoding the sum of two coordinate vectors differs from adding their decoded fields; a linear map has zero defect. Representation floor: field error that even the entire constrained complement cannot remove. Direct pressure: a sparse factorization of the actual tree pressure matrix. Tight CG: an independent iterative pressure solve used to check direct pressure.
