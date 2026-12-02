## Flow past a cylinder (DFG 2D-2 benchmark, Reynolds 100)

Vortex shedding behind a cylinder in a channel. Ours covers the channel with a quadtree and treats the cylinder as an immersed solid, with the leaves on its surface kept at the deepest level; no body-fitted mesh. Each row gives the difference from the benchmark reference values (maximum drag 3.2274, maximum lift 0.9866, Strouhal number 0.30184, pressure difference 2.4832) over one shedding period of the developed flow. Ours runs 5 time units and Basilisk 8 from an impulsive start; the finite-element time is for its 1.7-unit recorded window. Times are whole-run wall times (ours includes compilation); the last column divides by the simulated time.

| Solver | Setting | Finest cell / diameter | Max. drag | Max. lift | Strouhal | Pressure diff. | Unknowns or cells | Solve time | Seconds per simulated time unit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive patch tree, one GPU | degree 3, Mach 0.05, mask inset 2 widths of 0.15 leaf | 1/12 | +1.64% | +4.75% | -0.40% | -0.09% | 44,059 | 544 s | 109 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 2 widths of 0.15 leaf | 1/12 | +1.91% | +4.96% | -0.54% | +0.03% | 45,705 | 372 s | 74 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 2 widths of 0.15 leaf | 1/23 | -0.23% | -0.57% | +0.03% | -0.39% | 61,278 | 778 s | 156 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 2 widths of 0.15 leaf | 1/47 | -0.47% | -1.56% | +0.13% | -0.37% | 93,817 | 2489 s | 498 |
| Adaptive patch tree, one GPU | degree 2, Mach 0.1, mask inset 3 widths of 0.25 leaf | 1/23 | -1.68% | -2.62% | +0.84% | -0.93% | 70,209 | 663 s | 133 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 3 widths of 0.25 leaf | 1/12 | +1.23% | +5.59% | +0.17% | -0.44% | 45,528 | 373 s | 75 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 3 widths of 0.25 leaf | 1/23 | -1.94% | -2.64% | +0.94% | -1.45% | 60,825 | 777 s | 155 |
| Adaptive patch tree, one GPU | degree 3, Mach 0.1, mask inset 3 widths of 0.25 leaf | 1/47 | -1.85% | -3.66% | +0.79% | -1.23% | 93,394 | 2324 s | 465 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/12 | -2.16% | -15.39% | +2.16% | -8.00% | 11,624 | 28.3 s | 4 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/12 | -2.20% | -15.32% | +1.98% | -8.00% | 12,680 | 27.9 s | 3 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/23 | +5.35% | +23.83% | -0.77% | -14.03% | 21,674 | 215 s | 27 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/23 | +7.07% | +21.08% | -0.69% | -12.89% | 40,851 | 274 s | 34 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/47 | +1.08% | +5.10% | -0.23% | -0.72% | 31,419 | 1097 s | 137 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.003 | 1/47 | +0.74% | +4.00% | +0.07% | -0.21% | 78,213 | 2336 s | 292 |
| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance 0.01 | 1/93 | +0.92% | +2.65% | -0.41% | -0.67% | 40,372 | 3191 s | 399 |
| Finite elements, body-fitted (earlier study), CPU | curved P4/P3 Taylor-Hood | | +0.01% | +0.04% | +0.00% | +0.01% | | 647 s | 381 |

**Reduced models from the earlier study, for context.** They were trained on finite-element runs at Reynolds 90, 100 and 110 and scored at Reynolds 95 against the finite-element solution over 1.7 time units, so their errors are relative to that solver, not to the benchmark, and their times are rollout times after training. They are not directly comparable with the solver rows above.

| Reduced model (earlier study) | Unknowns | Strouhal error | Max. drag error | Max. lift error (absolute) | Largest velocity error | Rollout time |
|---|---:|---:|---:|---:|---:|---:|
| POD-Galerkin, rank 8 | 24 | 0.66% | 1.11% | 0.084 | 4.46% | 0.15 s |
| POD-Galerkin, rank 16 | 48 | 0.06% | 0.02% | 0.007 | 1.19% | 0.28 s |
| POD-Galerkin, rank 24 | 72 | 0.15% | 0.00% | 0.012 | 0.96% | 0.54 s |
| Neural bank from the steady campaign (4 modes) | 12 | 55.60% | 27.81% | 0.893 | 29.2% | 0.08 s |
| Neural bank retrained on shedding data (16 modes) | 48 | 0.20% | 1.02% | 0.001 | 2.12% | 0.28 s |

![Forces](2026-12-02-adaptive-patch-tree-3d-and-navier-stokes-assets/cylinder_forces.png)

![Vorticity and tree](2026-12-02-adaptive-patch-tree-3d-and-navier-stokes-assets/cylinder_field.png)

The immersed cylinder is first-order accurate at its surface. Where exactly the solid indicator sits relative to the true surface (the "mask inset") moves the drag by about 2%, so differences below that level between our rows are not resolved. The weakly compressible form adds an error of order Mach squared.

## What the adaptivity buys
