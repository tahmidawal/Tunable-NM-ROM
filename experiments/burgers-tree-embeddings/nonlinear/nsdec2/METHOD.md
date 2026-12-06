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
