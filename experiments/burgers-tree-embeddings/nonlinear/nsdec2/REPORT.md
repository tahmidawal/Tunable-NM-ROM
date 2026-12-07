# Trained vorticity leaves: final Round 2 verdict

The strict learned-leaf goal is not met.

Periodic double-shear Navier–Stokes results. Every row shares one uncontended A100 allocation; each setting has one preparatory and five warm solves. Each error/count/time triple belongs to the median-time invocation.

FFT and native versions evolve vorticity. Native uses local DG fluxes and warm-started, two-level-preconditioned tree Poisson solves. Released polynomial retains weak compressibility. Decoders and equal-size POD bases use independent training flows.

| Case/coupling/job | Trained | Polynomial | POD | Uniform spectral | Released |
|---|---:|---:|---:|---:|---:|
| nsA_thick fft (7942828) | 0.25013/1751.75/1.1991 | P3: 0.36988/2784/0.45706 | 0.29953/2268.5/0.56212 | 0.33411/2304/0.033565 | 0.40572/16472.63/15.15 |
| nsA_thick tree (7942828) | 0.33144/2596.667/11.806 | P3: 0.3851/2696/2.2674 | 0.33036/4176/24.059 | 0.33411/2304/0.033565 | 0.40572/16472.63/15.15 |
| nsB_thin fft (7942828) | 0.16834/19466.5/1.964 | P3: 2.4161/9744/0.84158 | 2.2616/10880/0.98002 | 2.3482/5041/0.10152 | 2.4749/35147.7/42.644 |
| nsB_thin tree (7942828) | 1.6175/11420.67/53.84 | P7: 2.066/11520/17.145 | unqualified | 2.3482/5041/0.10152 | 2.4749/35147.7/42.644 |
| nsB_thin tree check (7946088) | 1.6175/11420.67/54.607 | P7: 2.1003/11520/32.649 | 2.2082/12843.33/83.722 | 2.3482/5041/0.11229 | 2.4749/35147.7/44.223 |

Cells contain error (%), unknowns, seconds. Frozen ceilings: 0.405722%, 2.47492% (A/B). New-method rows pass half-step field checks; native rows pass tight Poisson checks; polynomial corrections pass resolved small-step references. Full sweeps, failures, repeats, auxiliary storage and models appear in SUMMARY.md.

Fastest qualified sweep points are shown; smallest spectral states are 1089, 5041 (A/B).
The separate thin native check repeats preselected comparators and tightens POD Poisson precision; no wall-time comparisons cross allocations.
Ratios below use smallest qualified control states and fastest qualified control times within each panel:
nsA_thick fft: 0.629× unknowns / 2.62× time versus polynomial; 0.79× unknowns / 2.13× time versus POD.
nsA_thick tree: 0.963× unknowns / 5.21× time versus polynomial; 0.622× unknowns / 0.491× time versus POD.
nsB_thin fft: 2.06× unknowns / 2.33× time versus polynomial; 2.34× unknowns / 2× time versus POD.
nsB_thin tree: 0.991× unknowns / 3.14× time versus polynomial; no qualified POD.
nsB_thin tree check: 0.991× unknowns / 1.67× time versus polynomial; 0.889× unknowns / 0.652× time versus POD.
Original coarse-ceiling sweeps: no shared-decoder win.

Tree versus spectral, within native panels:
nsA_thick: fastest native costs 67.6× spectral time; smallest native uses 2.38× smallest spectral state.
nsB_thin: fastest native costs 169× spectral time; smallest native uses 2.27× smallest spectral state.
nsB_thin check: fastest native costs 291× spectral time; smallest native uses 2.27× smallest spectral state.

GPU use: 28.8869 additional / 39.4974 total hours, including training/failures/local checks. Sources `faf2fd899` / `d0c16ee8d`; training `8d81748d2`, `ae5607e89`, `b8695588a`, `d9584953e`. Sealed cases and nonperiodic generalization remain untested.

Glossary: a leaf is an active square cell; vorticity measures rotation; streamfunction derivatives give velocity. Decoder is a trained nonlinear map; POD is a linear fitted basis. DG joins cells through face fluxes; Poisson recovers streamfunction; preconditioning accelerates its iterative solve. FFT transforms Fourier modes; spectral evolves them directly. P3/P7 mean cubic/seventh-degree polynomials. Weak compressibility allows density changes. Error is maximum relative output velocity error. Unknowns are time-weighted evolving coordinates, excluding weights and auxiliary work arrays. Warm time includes all online work.
