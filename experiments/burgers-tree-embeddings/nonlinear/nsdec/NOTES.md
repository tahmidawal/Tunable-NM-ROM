# Navier-Stokes decoder leaves: design notes (written before the stage-0 numbers existed)

Question: do trained-decoder leaves help the adaptive tree on the 2D double-shear-layer benchmark (weakly compressible solver, velocity error
against the incompressible spectral reference)?

## A measurement made before any training (local, CPU)

Degree-3 polynomial leaves on the development velocity fields, uniform tilings, error by level 2..6:
nsA about 3.9 / 0.9 / 0.12 / 0.01 / 0.001 %; nsB about 12 / 5 / 1.5 / 0.2 / 0.02 %.
The velocity is one integral of the vorticity, so it is much smoother than a Burgers front: polynomials converge at close to full order once a leaf
is not much wider than a layer. For the 2x rule the decoder therefore has to work on leaves of 1/4 to 1/16 of the domain. Trained levels: 2, 3, 4, 5.

## How each known difficulty is handled

1. **Three coupled fields.** One vector-valued decoder for the velocity pair: `(u, v) = (a_u, a_v) + s * g(z, xi; c)`, one shared latent `z`
   (k numbers), one scale, one offset per component: k + 3 numbers per leaf against 32 for two degree-3 polynomials. Reasons: u and v on a leaf
   are tied by incompressibility (one stream function), so a shared latent is the economical choice; one scale keeps the leaf's loss equal to the
   scoring norm (L2 of the velocity vector) and makes the square's symmetries (which mix u and v) exact symmetries of the representation.
   `r` stays a degree-3 polynomial on every leaf: r - 1 = p/c^2 + acoustic part is small, smooth (the pressure is about one derivative smoother
   than the velocity) and Mach dependent. In the solver the momentum m = r * velocity would carry the decoder (m = velocity within Mach^2).
   Stage 0 reports how well degree-3 leaves hold the pressure at each level, since a coarse decoder leaf also coarsens r.
2. **Burgers decoder not expected to transfer.** Tested once, zero-shot: `nonlinear/out/model_k8.pkl` fitted to u and to v separately
   (20 numbers per leaf), levels 3-6, with its own leaf-size input for that level. Reported whatever it gives.
3. **Leaf-size input.** `c = log2( sqrt(nu L / U) / h )` with L = U = 1: the viscous length of the flow over the leaf width. A solver knows nu and
   h; it does not know the initial thickness 1/rho (a property of one initial condition, and irrelevant once the layer has rolled up, when
   filament thickness is set by strain against diffusion, ~ sqrt(nu / strain)). sqrt(nu t) would vanish at t = 0 and would break time-translation
   invariance. The thickness actually present in a leaf is carried by the latent, not by c. Training viscosities are continuous, so c is
   continuous in training; both development cases lie inside the trained range at levels 2-5.
4. **Periodic boundaries.** Nothing to learn: leaves do not know where they are. The training solver is periodic; stage C would wrap the neighbour
   lookup (the release tree already does).
5. **Acoustic waves.** The decoder is trained on the INCOMPRESSIBLE reference velocity: it is accurate to 1e-8, has no acoustic part and does not
   depend on the Mach number, so one decoder serves every Mach number. Polynomial-tree solutions of the weakly compressible system would add
   their own Mach^2 and discretisation errors (0.1-1 %) to the training target, the same size as the errors being measured. Consequence to check
   in stage C: a decoder leaf cannot carry the O(Mach^2) acoustic velocity; r (polynomial) still can.

## Training data (step A)

`nsgen.py`: seeded family (seed 20261204, cases 0..255 training, 1000..1015 validation); two layers with independent thickness and position,
one or two perturbation modes of wavenumber 1-3 with random amplitude and phase, viscosity log-uniform in [5e-5, 1e-3]. The development cases are
members of the same family (one mode, equal layers) but none of the training cases equals them: "held-out" means unseen flows of this family.
Solver: the scheme of `bench/ns_spectral.py` at 1024^2 (`nsspec.py`, checked against the release solver and the stored reference), 13 times per
flow (every 0.1 up to 1.2). Accuracy stated from 1024-vs-2048 comparisons on the hardest flows (`out/data.json`).
Leaves: levels 2-5, stored at 64/64/64/32 samples per axis (levels 2 and 3 are exact point samples at every 4th/2nd point).

## Stage 0 protocol (step B)

`job_eval0.py` then `report0.py`. Development cases only, times 0.3-1.2 (worst). Per-leaf residuals on the 1024^2 scoring grid for degree-3
polynomials (levels 2-7), the fitted decoder (levels 2-5), a linear POD basis with the same number of unknowns (control), the Burgers decoder.
Best tiling per target error by a Lagrangian tree search. Stop rule: the largest smallest-leaf with which a target is reachable must be at least
2x the polynomial one. Nothing is tuned on anything but the development cases; the only choices made after seeing development numbers are listed
in SUMMARY.md.
