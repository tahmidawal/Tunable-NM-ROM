# Cylinder leaf comparison protocol

Prospective development protocol. Numerical choices may be amended with dated reasons before the affected runs; failed and superseded settings remain retained.

## Scope and admission

DFG channel and cylinder geometry and force definitions are imported from the released cylinder case. Reynolds 100 is the primary scored flow, Reynolds 95 the held-out generalization flow. Neither enters training or training-validation losses. Training begins with independently generated polynomial trajectories at Reynolds 90 and 110, with Reynolds 80 reserved for validation. Reynolds 60, 120 and 150 are prospective augmentation if donor-validation evidence warrants the cost before scored reduced runs. Seed and full provenance are retained. Initial polynomial qualification uses Reynolds 100; this is numerical method development, not a held-out claim.

First require discrete adjointness, projection residual, nonconforming-face conservation, Poiseuille equilibrium, and spatial/time convergence fixtures. Then require developed periodic cylinder histories. The final force target is 2% relative error in each of maximum drag, maximum lift, Strouhal number and the half-period pressure difference. A stricter 1% tier is also reported. Cycle extrema use quadratic fits to the native time samples. The released resampling estimator is retained alongside them; an analytic periodic-signal fixture exposed its artificial period spread before the first developed-flow result completed. Missing or unstable cycles fail admission. Period spread and cycle-to-cycle amplitude drift must each be below 0.5%; extend settling when needed.

The requested final table also reports the literal last complete developed period: drag and lift maxima on that interval, its own period for Strouhal, and its own half-period pressure probe. This offline diagnostic was added before selected follow-up runs and any reduced Re95 score. Preserve the original stationary-cycle estimator and gates; require the literal-period errors to pass too. This can only reject an otherwise admitted row. The Re95 numerical reference retains both definitions, with separate half-step/order changes for the literal-period values. No online equation, trained weight or original threshold changes.

Before selected-check analysis or any reduced Re95 score, also require the literal-period statistic changes to pass the same numerical-sensitivity threshold as the stationary estimates. Reference qualification already uses both. This is a stricter offline check, with both sets of differences retained; original scaffold certificates remain explicitly tied to their original estimator. No failed case may be promoted by dropping either definition.

Final thresholds are a full committed geometric ladder, not only successful points. Each selected candidate must pass an independent half-step trajectory and a pressure-accuracy check. For iterative pressure this is a tenfold-tighter tolerance; for direct pressure it is an independent tight-CG trajectory plus the measured backward residual (a direct solve has no iterative tolerance). In either comparison: all four statistic changes below 0.3% of their reference magnitudes, both trajectories meeting the force tier. Mesh and mask refinement are separately disclosed. Reynolds 95 settings are frozen before scoring and compared against a separately converged polynomial trajectory at that Reynolds number; Re100 benchmark numbers are not a Re95 reference.

## Learned leaves and controls

One trained nonlinear decoder is shared across leaves and levels and conditioned on physical width. Linear POD receives the same training samples, conditioning and number of evolved coordinates. Polynomial, POD and trained leaves use the same incompressible equations, boundary conditions, immersed geometry and coupling. Both a matched implementation and the natural polynomial implementation are eligible controls. Reference fields may only score outputs and never select the online mesh. Hand-designed functions may support conservation or form controls, but do not count as trained shapes.

## Measurement

Every cost/accuracy/count record comes from one complete solver invocation, including analytic initialization, fitting, geometry, regridding, time integration and output retention. Report first-call time and at least three fresh warm repetitions per final setting, with GPU burn-in before each timed block. Retain every timing, median, range and outlier count. Whole-run time includes the startup transient; also record developed-window seconds per simulated time unit. Count evolved independent coordinates with physical-time weights; pressure, solver workspaces and trained weights are additional storage disclosed separately.

Compare runtimes only within one uncontended A100 allocation. Released solver reruns are preferred; retained results, Basilisk, FE and earlier global ROMs are separate cited context with their hardware/protocol differences visible. A learned-leaf win requires lower evolved count and time than both qualified polynomial and equal-size POD controls in the same solver. A tree-over-classical claim requires equal force accuracy and distinguishes different hardware from algorithmic speedup.

## Retention and limits

All state and scoring use float64 and highest matmul precision. Cluster code is committed and mirrored before lane-tool submission; GPU backend, device UUID, seeds, commit/content hashes, configuration, job and training lineage are recorded. Owned jobs have unique `cy` directories. Preserve failure logs, raw histories and JSON; collect with checksum verification and remove only fully retained owned remote job directories. No sealed files, large data or checkpoints in git. Generate report tables from JSON. Budget: 50 GPU-hours; at most three concurrent owned jobs and one short local GPU fixture.

## Glossary

Leaf: one active rectangle of the quadtree. DG: discontinuous Galerkin coupling through face integrals. Projection: correction enforcing the discrete incompressibility constraint. Poisson: pressure equation for that correction. Brinkman damping: velocity relaxation inside the immersed solid. POD: linear modes fitted to snapshots. Decoder: trained nonlinear map from evolving coordinates to a leaf field. Admission: numerical checks required before a result supports a comparison. Cold/warm: first call including compilation/subsequent independent complete solves. Threshold ladder: all tested refinement tolerances, including failures.
