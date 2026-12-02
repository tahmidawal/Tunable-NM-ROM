# B15: flow past a cylinder (DFG 2D-2, Reynolds 100) on the patch tree

Registered 2026-12-02. User request: "Can we try that [the cylinder Navier-Stokes case of the Tunable NM-ROM study] on our Quadtree architecture".

- Geometry: channel 2.2 x 0.41 covered by 16 x 3 root cells; the cylinder is an immersed solid (penalization, relaxation time 5e-5),
  with the leaves on its surface held at the deepest level. No body-fitted mesh.
- Equations: weakly compressible Navier-Stokes (B14), parabolic inflow, wall boundaries, far-field outflow, and a sponge over the last 0.4
  of the channel that absorbs the artificial sound waves.
- Scored on the benchmark's quantities at Reynolds 100 (maximum drag and lift coefficients, Strouhal number, pressure difference) against the
  FeatFlow reference values that the study's finite-element reference reproduced to four digits (`reports/2026-11-06-cylinder-unsteady`).
- Runs: deepest level 4, 5, 6 at Mach 0.1; level 5 at Mach 0.05.
- Budget: the user's standing instruction of 2026-12-01 ("use more gpu h if needed") is used to raise the cumulative ceiling by 14400
  allocated GPU-seconds to 167868.
