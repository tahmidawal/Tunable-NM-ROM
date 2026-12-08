# Cylinder replacement leaves

Provisional: replacement leaves and independent donor validation are implemented; final qualification and repeated comparison remain pending.

No learned-leaf win is established.

Charged compute: 48.4914 GPU-hours of 70, including conservative local fixtures.

The cited Basilisk and FE rows use other hardware/protocols and do not establish an equal-accuracy speedup. Full immersed-geometry convergence remains unestablished.

See [REPORT.md](REPORT.md), [R2_METHOD.md](R2_METHOD.md), [R2_PROTOCOL.md](R2_PROTOCOL.md), and [NOTES.md](NOTES.md).

## Glossary

Re: Reynolds number, the inertia-to-viscosity ratio. Leaf: an active quadtree rectangle. Trained decoder: a fitted map from coordinates to the leaf velocity field. POD: fitted linear modes. Bubble: full untrained field control. Poly/natural: polynomial leaves in the replacement engine/optimized polynomial solver. A setting p:t:L gives native degree, threshold and maximum tree level. Threshold: representation acceptance tolerance. Step factor: multiplier on the stability bound.

Errors: relative percentages in the listed drag/lift/frequency/pressure order. Mean evolved: time-averaged active velocity coordinates; pressure and frozen weights are auxiliary. Whole/developed: complete startup run/final analysis window. Cold/warm: first compiled solve/fresh full repetition after compilation. Median: middle sorted timing. Allocation: one reserved cluster GPU job. GPU-hour: one accelerator allocated for one hour. Qualified: force, cycle stability, numerical and complete-repeat gates; trained also needs wake majority. Learned fraction: trained coordinates divided by all active coordinates in the specified region.

Donor/held out: fitting flow/frozen generalization flow. FE: finite elements. Basilisk: the cited adaptive finite-volume solver. Geometry convergence: checking that finer solid-boundary resolution no longer changes the result. Ratios below one favor trained leaves.
