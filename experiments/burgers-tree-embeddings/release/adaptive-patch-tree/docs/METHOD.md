# The method

## In one paragraph

The domain is covered by the leaves of a quadtree (2D) or octree (3D). Every leaf carries one small
polynomial patch: the solution on that leaf is a polynomial of degree `p` per axis, described by
`(p+1)^d` numbers. The same polynomial shapes are used on every leaf at every level; only the numbers
differ. The patches do not overlap. Neighbouring leaves exchange information through fluxes on their
shared faces. Time stepping is explicit, so there is no linear system to solve and a step costs a
fixed amount of work per leaf. Every few steps the tree is updated from the solution itself: leaves
where the polynomial is struggling are split, and groups of leaves where it is overly fine are merged.

## The field

On a leaf `K` with corner `x_K` and width `h`:

    u(x) = sum_a  c[K, a] * phi_a((x - x_K) / h)

- `phi_a` is a product of Legendre polynomials, one per axis, scaled so they are orthonormal on the
  unit cell: the integral of `phi_a * phi_b` over the cell is 1 if `a = b` and 0 otherwise.
- `c[K, a]` are the unknowns ("patch coefficients").
- The field may jump across faces between leaves. The jumps are small where the solution is resolved
  and they are what the face fluxes act on.

Because the shapes are orthonormal, the mass matrix (the matrix that multiplies `dc/dt`) is the
identity times `h^d`. Nothing has to be inverted.

## The equations

Everything in this repository is written as a system of conservation laws with diffusion:

    dU/dt + sum_k d F_k(U) / dx_k = nu * Laplacian(U)

- **Burgers** (2D and 3D): one field `u`, `F_k = u^2 / 2` for every axis `k`.
  This is `u_t + u (u_x + u_y [+ u_z]) = nu Lap u`.
- **Navier-Stokes** (2D here): three fields `[r, m_x, m_y]` in the weakly compressible form

      r_t + div(m) = nu Lap r
      m_t + div(m m / r) + c^2 grad r = nu Lap m          velocity = m / r

  `r` is a density-like variable that stays within about `Mach^2` of 1, and `c` is an artificial sound
  speed (`Mach = U / c`). As `c` grows the velocity tends to the incompressible solution with an error
  of order `Mach^2`, and the time step shrinks like `1/c`. This form needs no global pressure solve,
  which is what keeps every step local. The incompressible initial pressure sets the initial `r`.

## One right-hand side (file `atree/dg.py`)

Multiply the equation by a patch shape `phi_a`, integrate over the leaf, and integrate by parts:

    h^d dc[K,a]/dt =   integral over K of      F_k(U) * d phi_a / dx_k            (volume term)
                     - integral over faces of  F_hat . n * phi_a                  (face term)
                     + the same two terms for the diffusive flux nu * grad U

- **Volume term.** `U` is evaluated at Gauss points inside the leaf, the flux is formed there, and it is
  integrated against the derivative of each shape. All of this factorizes axis by axis, so the cost per
  leaf is small and fixed.
- **Face term, advection.** On a face the two leaves disagree. The flux used by both is the local
  Lax-Friedrichs flux: the average of the two fluxes minus half the fastest wave speed times the jump.
- **Face term, diffusion.** The gradient is computed as its own patch field `q = grad U` (again by
  integrating by parts), using the value from the low side of each face; the diffusive flux then uses
  `q` from the high side plus a small penalty on the jump. This is the "local discontinuous Galerkin"
  scheme. Walls impose `U = 0`.
- **Faces between leaves of different size.** The tree is kept 2:1 balanced, so a face is either shared
  by two equal leaves or is one of the `2^(d-1)` pieces of a coarse leaf's face. Fluxes are always
  integrated on the small piece; the coarse leaf's polynomial is evaluated on that piece through a
  precomputed 1D table (whole face, low half, high half).

## Time stepping

Classical fourth-order Runge-Kutta. The time step is set from the largest eigenvalues of the two
operators, measured numerically on non-uniform trees (`tests/test_dg.py`):

    advection :  about 1.2 (p+1)^2 * (sum of wave speeds) / h_min
    diffusion :  about 2.1 nu d (p+1)^4 / h_min^2
    dt = 0.7 * 2.78 / (their sum)

## Moving the tree (files `atree/tree.py`, `atree/solver.py`)

Every `regrid_every` steps (default 16):

1. **Sensor.** On each leaf, take the patch coefficients of the highest degree. Their size says how
   much the polynomial is straining to represent the field there. It is divided by the largest value
   of the field and weighted by the leaf width (so the sensor estimates each leaf's share of the L2
   error rather than its pointwise error).
2. **Split** a leaf if its sensor is above the tolerance and it is not at the deepest allowed level.
   Also split the leaves next to it (a buffer), so a moving front finds resolution waiting for it.
3. **Merge** `2^d` sibling leaves if all of their sensors are far below the tolerance.
4. **Balance.** Split further until neighbouring leaves (corners included) differ by at most one level.
5. **Transfer.** A split leaf hands its polynomial to its children exactly, so splitting never changes
   the field. A merged parent gets the L2 projection of its children, which keeps the integral.

No reference solution and no training data enter the solve. The only inputs are the initial field,
the polynomial degree, the tolerance and the deepest level.

## What is and is not new here

The spatial discretization is a standard adaptive discontinuous Galerkin method; adaptive
multiresolution versions of it exist in the classical literature. What this repository contributes is
a compact, GPU-ready implementation whose cost is tied to the number of leaves, and measured
comparisons, on one frozen benchmark, against reduced-order models (POD, autoencoder and CROM-style
solvers), a classical adaptive-mesh code (Basilisk) and uniform spectral solvers. The patches use
fixed polynomial shapes. Replacing them by learned local shapes is possible within the same code (any
orthonormal local basis keeps the mass matrix trivial) and has not been done.
