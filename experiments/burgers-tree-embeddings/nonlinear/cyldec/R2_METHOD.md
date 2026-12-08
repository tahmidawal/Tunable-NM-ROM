# Replacement trained leaves for the incompressible channel

This describes the round-two implementation. Model choice, measured dimensions and force/timing admission come from the retained artifacts and generated report; this method description makes no performance claim.

## Field and constraints

Native leaves evolve tensor-polynomial velocity coefficients. A replacement leaf evolves a small fixed vector $a_\ell$ and trained coordinates $z_\ell$. Its complete velocity coefficient vector is

$$
u_\ell=F_{s_\ell}a_\ell+E P_{s_\ell}d_\theta(z_\ell,c_\ell),
\qquad P_s=I-G_sG_s^T.
$$

The shared nonlinear decoder $d_\theta$ and its one-pass encoder are fitted only to independent donor flows. The decoder combines a stored linear skip with a nonlinear residual branch. Target-state audits report their field norms after the actual interface projection; the components can overlap and their energies cannot be apportioned by adding squared norm ratios. Conditioning $c_\ell$ encodes physical leaf size through tree level; aspect ratio is fixed by the rectangular root grid. The orthonormal matrices $E$, $F_s$ and $G_s$ impose linear conservation and pressure constraints. Their entries are auxiliary constants, not trained shapes. The full untrained control evolves every admissible high-field coordinate. The equal-size POD control uses the leading donor covariance modes after the same constraint projection, fitted separately for every level and finer-face pattern.

The base fixed space includes velocity means, the pressure-visible solenoidal normal-flux directions and the Riesz representative of the mean-divergence functional. That representative need not have pointwise constant divergence. It is necessary to remove pressure null modes; the failed incomplete space remains retained. Whole-face constraints alone do not remove pressure coupling on half faces. Each actual finer face therefore adds the minimum independent subface-moment directions to $F_s$ and removes those directions from the learned field through $P_s$. Every extra fixed coordinate counts. Patterns where the learned dimension is not strictly larger than the actual fixed dimension use polynomial leaves or refinement.

The basis construction checks orthogonality and subface traces. Every mesh assembly independently checks the actual matrix identity

$$
D_\ell E P_{s_\ell}=0.
$$

Here $D$ is the implemented channel weak-divergence operator, including the actual coarse/fine face restrictions. This identity permits learned traces and interior fields while keeping the pressure equation linear. The discarded no-finer-neighbor guard is not used in the completed implementation.

## Weak evolution and pressure

The released tree provides geometry, restriction/prolongation and weak DG transport/LDG diffusion. Channel walls and inflow prescribe velocity; the outlet uses the compatible pressure convention and a velocity sponge. The immersed cylinder uses Brinkman damping with the recorded inset/smoothing prescription. Native polynomial leaves cover the immersed surface, walls and sponge. There is no artificial density or acoustic wave state.

Let $R(u)$ denote the complete weak momentum rate, evaluated using the reconstructed field and tree-native face fluxes. The fixed rate is its projection into $F_s$. For the learned part, with $J_\ell=P_s\,\partial_z d_\theta$, the coordinate rate is

$$
\dot z_\ell=(J_\ell^T J_\ell+\Lambda_\ell)^{-1}
J_\ell^T E^T R_\ell(u).
$$

The local cell volume cancels from this local mass projection. The small diagonal regularization $\Lambda_\ell$ and exact derivative are recorded in source. This minimizes the weak projected rate discrepancy; no pointwise residual or off-grid strong collocation is used.

Viscosity and Brinkman damping restricted to fixed/native coordinates use the verified assembled weak operator $K$. Variable-step BDF supplies their implicit update; the remaining fixed forcing is extrapolated. Learned coordinates use an explicit variable-step Adams–Bashforth update. Histories restart on a changed mesh or leaf type. Every nonlinear evaluation reconstructs the full field: the current implementation is not hyper-reduced. The common replacement engine uses tensor Gauss quadrature with $2q$ nodes per axis for output modal count $q$, including its native polynomial leaves. Native auxiliary diffusion gradients are projected back to their native basis. The optimized natural-polynomial solver uses quadrature based on native order. Thus common-engine and natural rows differ in quadrature as well as implementation; their force and count observations do not isolate kernel cost at fixed quadrature.

With fixed/native coefficient mass $M$, pressure corrects only that space:

$$
A=D M^{-1}D^T,
\qquad A\phi=-\frac{\alpha}{\Delta t}(D c^{*}+b),
\qquad c^{n+1}=c^{*}+\frac{\Delta t}{\alpha}M^{-1}D^T\phi.
$$

The boundary load $b$ includes prescribed channel inflow. Learned coordinates stay unchanged during this correction because their actual pressure kernel was verified. Sparse direct factors or the preconditioned tree CG solve operate on this same non-periodic tree matrix; there is no FFT or uniform-grid pressure replacement. Host assembly, factors, solves and transfers are charged. Direct pressure has no iterative tolerance, so selected full trajectories require a tight-CG cross-check as well as a halved-step check.

## Adaptive policy and counting

Try the learned/POD gate throughout the eligible wake, including parents that a polynomial leaf would refine. Gates use the current reconstructed field, its own weak predictor and a highest-output-mode check. Entry/exit hysteresis and preservation of unchanged coordinates reduce refitting. Balance and interface constraints close through a monotone set of forced internal cells; the finite tree, rather than its depth, bounds the number of closure passes. Identical fits within one selection call are cached. The untrained control receives the cheaper native polynomial option whenever that option passes.

The source uses a common tangent-frame and regularized Gram path for trained, POD and full untrained leaves. POD and untrained frames are linear; no explicit constant-frame cache is implemented. The compiler may move constant work outside the step loop; this has not been profiled, so the source pattern does not establish executed overhead or explain any timing gap. Times describe the complete measured implementation. The optimized natural-polynomial solver remains a stronger independent implementation control.

Every active fixed and latent coefficient is time updated and counted, without subtracting incompressibility constraints. Unused fixed/latent padding must remain exactly zero. The physical-time integral of leaf-change events independently checks reported mean counts. Pressure, reconstructed fields, model weights, sparse factors, padding and time-history arrays are additional storage. Learned fractions are reported for the full evolved state, the wake state and wake leaf/area coverage; these denominators are distinct. The exact interior wake bounds are stated in REPORT from each accepted row’s `wake_region_definition`. The wake denominator includes native leaves at every level inside that window. Body, wall and outlet strips remain in the full-state denominator.

## Verification limits

Algebra, coarse/fine operator and Poiseuille fixtures verify implementation identities. Donor snapshot reconstruction and startup pilots do not qualify developed forces. Benchmark comparisons require both stationary-cycle and literal-period errors, adequate cycles, stationarity, complete time/pressure checks and same-allocation repeated timings. Full finest-surface and immersed-mask convergence remains unresolved; no continuum physical-accuracy certificate is inferred from benchmark agreement.

## Glossary

Leaf: one active rectangle of the quadtree. Native: the ordinary polynomial leaf. Decoder: a trained map from evolving coordinates to a velocity field. Encoder: a trained map used for one-pass initialization/refitting. POD: optimal linear modes from the same fitting snapshots. Fixed coordinates: evolved pressure-compatible directions imposed analytically. Pattern: which faces meet finer neighbors. Subface: one part of a nonconforming interface. Solenoidal: divergence free inside a leaf. Kernel: fields annihilated by a specified discrete operator. Riesz/completion direction: a field representing a pressure-visible divergence functional. Quadrature: weighted point values approximating an integral. Frame: field-change directions associated with current coordinates. Gram matrix: inner products between those directions. Weak form: equations integrated against test functions. DG: discontinuous Galerkin face coupling. LDG: weak diffusion using local auxiliary gradients. Tangent: field derivative with respect to coordinates. Mass: the coefficient inner product weighted by cell volume. BDF/Adams–Bashforth: implicit/explicit multistep time formulas. Brinkman damping: friction representing the immersed solid. CG: conjugate gradients. FFT: a periodic spectral transform. Gate: a representation acceptance test. Hysteresis: different entry and exit rules. Hyper-reduction: evaluating an equation using only a reduced set of field samples. Evolved count: all active time-updated coefficients. Auxiliary storage: additional arrays that are not the evolved physical state. Qualification: the declared force, stationarity and numerical-sensitivity requirements. Donor: an independent training/validation flow. Literal period: the last complete developed shedding interval. Continuum convergence: agreement after independent spatial and geometry refinement.
