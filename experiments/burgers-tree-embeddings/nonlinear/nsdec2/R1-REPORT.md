# Trained leaves on development Navier–Stokes

The development-tuned trained method beats the released polynomial tree on both cases at the same error caps. These are final repeated measurements for this benchmark.

It evolves vorticity on an adaptive quadtree using a shared, rate-trained homogeneous decoder (`h9q8r25w128`) with 10 coordinates per learned leaf, including an independent mean. A 256×256 auxiliary FFT grid supplies the incompressible Poisson solve and weak action; its full cost is timed. Polynomial and POD controls use the same formulation. The FFT grid and fixed weights are additional storage, not evolved unknowns.

All rows below come from one uncontended A100 job, `ns2final` (7919940), in float64 with highest matrix precision. Times are medians of 5 warm solves. Each row is the fewest-unknown qualified setting meeting its case’s released error cap; full threshold sweeps, exclusions, raw repetitions and outlier counts are in SUMMARY.md.

| Case | Method | Worst error | Mean unknowns | Warm seconds (outliers) |
|---|---|---:|---:|---:|
| nsA_thick | Released polynomial | 0.4057% | 16,473 | 15.270 (0) |
| nsA_thick | Trained nonlinear | 0.3317% | 1,755 | 3.735 (0) |
| nsA_thick | Incompressible polynomial | 0.3584% | 2,792 | 1.475 (0) |
| nsA_thick | Equal-size POD | 0.2872% | 2,057 | 2.442 (0) |
| nsB_thin | Released polynomial | 2.4749% | 35,148 | 43.242 (0) |
| nsB_thin | Trained nonlinear | 2.1862% | 10,179 | 3.976 (0) |
| nsB_thin | Incompressible polynomial | 2.2553% | 9,452 | 1.730 (0) |
| nsB_thin | Equal-size POD | 2.1968% | 9,019 | 2.620 (0) |

Against the released solver, nsA_thick: 89.3% fewer unknowns and 4.09× faster; nsB_thin: 71.0% fewer unknowns and 10.88× faster.

The formulation accounts for much of the speed gain; both same-formulation controls are faster. The learned contribution is nsA_thick: 37.1% fewer unknowns than incompressible polynomial, 14.6% fewer than POD; nsB_thin: 7.7% more unknowns than incompressible polynomial, 12.9% more than POD. Trained leaves carry 92.7% / 10.6% of evolved coordinates (A/B).

Nonlinear step-halving field gaps are 1.296e-06% / 0.2143% (A/B); both controls are also checked. GPU use: 10.610 hours of 40, including 10.520 A100 allocation hours and 0.091 local smoke-test hours. Source `214dcc90e`; training `8d81748d2`.

Unresolved: general tree Poisson solvers and sealed-case generalization are untested. Split-acoustic and acoustic-trajectory training were unnecessary after the incompressible win. Sealed data remained unopened.

Glossary: vorticity = local rotation; quadtree = recursively divided squares; decoder = learned field map; homogeneous = scales with amplitude; rate-trained = learns states and derivatives; Poisson solve = global velocity recovery; weak action = projection onto test modes; worst error = maximum relative velocity error over output times; mean unknowns = time-weighted evolved coordinates; POD = learned linear basis; warm = compiled kernels cached; outlier = retained time above 1.5× median; FFT = fast Fourier transform.
