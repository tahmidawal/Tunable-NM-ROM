# Cylinder replacement leaves

Final retained results.

No learned-leaf win is established under the declared qualification and comparison criteria. Re100: bubble lacks numerical checks; poly lacks numerical checks. Re100 trained/pod evolved count 0.995719, warm whole-run time 0.706911; matched qualification True. Re100 trained/bubble evolved count 0.973074, warm whole-run time 0.803371; matched qualification False. Re100 trained/natural evolved count 1.10859, warm whole-run time 1.84602; matched qualification True. Re95: trained lacks numerical checks; pod lacks numerical checks; bubble lacks numerical checks; poly lacks joint force screens, numerical checks; natural lacks joint force screens, numerical checks. Re95 trained/pod evolved count 0.992674, warm whole-run time 0.874191; matched qualification False. Re95 trained/bubble evolved count 0.968527, warm whole-run time 0.974299; matched qualification False. Re95 trained/natural evolved count 1.09521, warm whole-run time 2.75059; matched qualification False.

**Budget exceeded by 214 seconds:** 70.0594 conservative GPU-hours against 70. I missed Slurm's configured overtime grace in the reservation guard. All jobs are terminal; no further GPU work will run.

The rows below are actual median-warm invocations, each starting from the full initial condition. Forces, counts and costs on each line come from that one invocation. REPORT retains cold rows, every repetition, full sweeps and failed attempts.

Re100, same allocation `cyr2rep10034`.

| Method / threshold / step factor | Drag / lift / frequency / pressure errors | Mean evolved whole / developed | Whole / developed seconds per unit | Fully qualified |
|---|---|---|---|---|
| trained / 2:0.01:5 / 3.2 | 0.30294% / 0.25758% / 0.25414% / 0.86378% | 31407.4 / 32754.8 | 163.452 / 169.174 | True |
| pod / 2:0.01:5 / 1.6 | 0.30266% / 0.28811% / 0.30669% / 0.86065% | 31542.5 / 32977.6 | 231.219 / 245.348 | True |
| bubble / 2:0.01:5 / 1.6 | 0.29793% / 0.089517% / 0.10434% / 0.82442% | 32276.5 / 33704.6 | 203.457 / 209.901 | False |
| poly / 2:0.01:5 / 1.6 | 0.35038% / 0.6263% / 0.21396% / 0.90382% | 45580.4 / 47584.8 | 214.825 / 222.482 | False |
| natural / 2:0.04:5 / 1.6 | 0.34469% / 0.41106% / 0.17582% / 0.99514% | 28331.1 / 29511 | 88.5426 / 91.0407 | True |

Trained coordinate fraction: full state 20.435%, wake 61.525%; wake area 99.008%.

Re95, same allocation `cyr2rep9535`. Errors are conditional on the numerical reference and its separately reported order sensitivity.

| Method / threshold / step factor | Drag / lift / frequency / pressure errors | Mean evolved whole / developed | Whole / developed seconds per unit | Fully qualified |
|---|---|---|---|---|
| trained / 2:0.01:5 / 3.2 | 0.058202% / 0.72257% / 0.021591% / 0.10237% | 30624.2 / 31769.9 | 205.32 / 206.923 | False |
| pod / 2:0.01:5 / 1.6 | 0.063254% / 0.80533% / 0.0040917% / 0.10318% | 30850.2 / 32174.9 | 234.869 / 251.3 | False |
| bubble / 2:0.01:5 / 1.6 | 0.040137% / 0.40425% / 0.05142% / 0.083834% | 31619.3 / 32892.2 | 210.736 / 217.558 | False |
| poly / 2:0.01:5 / 1.6 | 0.097574% / 1.0365% / 0.013782% / 0.14265% | 44699.8 / 46581.7 | 211.238 / 220.246 | False |
| natural / 2:0.04:5 / 1.6 | 0.12765% / 1.0601% / 0.020631% / 0.43699% | 27961.9 / 29123.5 | 74.6459 / 70.4458 | False |

Trained coordinate fraction: full state 19.914%, wake 61.42%; wake area 99.031%.

Charged compute: 70.0594 GPU-hours of 70, including conservative local fixtures.

The cited Basilisk and FE rows use other hardware/protocols and do not establish an equal-accuracy speedup. Full immersed-geometry convergence remains unestablished.

See [REPORT.md](REPORT.md), [R2_METHOD.md](R2_METHOD.md), [R2_PROTOCOL.md](R2_PROTOCOL.md), and [NOTES.md](NOTES.md).

## Glossary

Re: Reynolds number, the inertia-to-viscosity ratio. Leaf: an active quadtree rectangle. Trained decoder: a fitted map from coordinates to the leaf velocity field. POD: fitted linear modes. Bubble: full untrained field control. Poly/natural: polynomial leaves in the replacement engine/optimized polynomial solver. A setting p:t:L gives native degree, threshold and maximum tree level. Threshold: representation acceptance tolerance. Step factor: multiplier on the stability bound.

Errors: relative percentages in the listed drag/lift/frequency/pressure order. Mean evolved: time-averaged active velocity coordinates; pressure and frozen weights are auxiliary. Whole/developed: complete startup run/final analysis window. Cold/warm: first compiled solve/fresh full repetition after compilation. Median: middle sorted timing. Allocation: one reserved cluster GPU job. GPU-hour: one accelerator allocated for one hour. Qualified: force, cycle stability, numerical and complete-repeat gates; trained also needs wake majority. Learned fraction: trained coordinates divided by all active coordinates in the specified region.

Donor/held out: fitting flow/frozen generalization flow. FE: finite elements. Basilisk: the cited adaptive finite-volume solver. Geometry convergence: checking that finer solid-boundary resolution no longer changes the result. Ratios below one favor trained leaves.
