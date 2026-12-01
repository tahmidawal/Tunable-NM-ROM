# Adaptive tree study: plan and decisions

Written 2026-11-30 after the B8 closeout and the B9 regime sweep. This governs the work that follows them in the lane `exp/2026-11-18-burgers-tree-embeddings`. The older `TREE-EMBEDDING-PLAN.md` remains the record of B0–B9.

## What we are trying to show

For problems with small, moving, sharp features, learned local patches on an adaptive tree reach 1% error at lower total cost than a uniform solve and a classical adaptive-mesh solve.

## Decisions (user, 2026-11-30)

| Question | Decision | Reason |
|---|---|---|
| Stacked patches or replace-the-cell | **Stacked**: split squares keep their own correction; children are added at zero | Already verified (field preserved to 4e-16); refining mid-solve needs no transfer operator |
| Patch model | Free weights on a small set of learned local shapes; no head network | The head only removed freedom (0.34% without, 2.18% with) |
| Root | A small global linear basis, not a neural parent | Patches should add detail, not repair a 6.8–21% parent |
| Refinement | Driven by equation error, every few steps, with removal | The fixed, size-based layout was not refinement |
| 3D target | **3D Burgers** | Verified 3D spectral code exists in the lane; same equation as the 2D record |
| Adaptive-mesh baseline | **Basilisk** (quadtree/octree) | Same tree type; one code for 2D and 3D |

## The five proofs, in gate order

1. **The problem is real:** on the chosen problem a uniform solve is expensive and the hard part is small.
2. **A learned patch beats grid cells:** fewer unknowns than an adaptive mesh at 1% error on held-out cases.
3. **Refinement during the solve works:** 1% held through a solve with patches added and removed, no true solution used.
4. **It is cheaper in total:** lower time-to-1% than uniform spectral, uniform finite differences and an adaptive mesh.
5. **It generalizes:** unseen cases, a second problem, a sealed test set.

Each is a gate. A failed gate narrows or stops the work before the next is built.

## Benchmark v1 (frozen)

- Definitions: `bench_cases.py` in the lane. Never edited after release; changes become v2.
- 2D development cases: the four named definitions at viscosity 0.001 (main tier) and 0.00025 (hard tier).
- 2D training cohort: 24 seeded random pulse/ridge/two-pulse cases at 0.001, for learned patches only.
- 2D test cohort: 12 seeded random cases at 0.001. **Sealed:** references are generated, no method is scored on them until the method is frozen.
- 3D development cases: four separable definitions (smooth, pulse, thin sheet, two pulses) at viscosity 0.005, 0.002, 0.001.
- References: spectral sine/ETDRK4 ladders with a recorded allowance; admitted when the allowance is at most 0.1%.
- One scoring script, one error definition: relative L2 at the five evolved output times against the reference at the same time, plus allowance.
- Headline metric: unknowns and total time to reach 1%.

## This pass (batch B10)

Covers proof 1 in 3D, the benchmark, the classical baselines (uniform spectral, uniform finite differences, Basilisk), and proof 2 as an offline fit (no time stepping). The time-stepping adaptive solver (proof 3) is built only if proof 2 passes.

Compute: 8 additional GPU-hours registered as B10 (cumulative ceiling 95053 allocated GPU-seconds), at most two concurrent jobs. Basilisk runs on the local CPU; its timings are reported with that hardware difference stated.
