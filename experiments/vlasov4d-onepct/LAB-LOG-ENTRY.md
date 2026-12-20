# Vlasov–Poisson lane

12 held-out cases, each on 9 output grids, passed the 1% perturbation target. The largest errors over the full ladder were 0.2755% for Landau, 0.16071% for Two-stream, 0.35212% for Cold beams.

The 64-step march alone explains the meeting scores of 4.8921% and 3.3278%. The sampled metric used 2 selected times and 16 nodes per axis, all on the training lattice. Interpolation leaves those scores unchanged. At 512 steps the off-lattice reconstruction matters on the full grid. Interpolation reduces Landau’s median from 0.81276% to 0.26562%. With interpolation, quadrature sides 64, 96 and 128 give 0.56564%, 0.26562% and 0.16995% respectively. The old timings at different errors cannot establish a speedup at a common target.

| Family | Side | Median | Worst | Full | Field | Misses | Slow | Encode ms | Solve ms | Decode ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Landau | 160 | 0.27208% | 0.27494% | 0.00041936% | 0.02911% | 0 | 0 | 0.137 | 44.482 | 24.173 | 68.789 |
| Two-stream | 160 | 0.15921% | 0.16071% | 0.0048652% | 0.38421% | 0 | 0 | 0.15584 | 49.089 | 24.221 | 73.484 |
| Cold beams | 160 | 0.22761% | 0.23937% | 0.037901% | 0.0034609% | 0 | 0 | 0.12127 | 7.1558 | 60.916 | 68.235 |


### Landau matched comparison


| Side | Bank worst | Bank ms | Fastest eligible | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|
| 160 | 0.27494% | 68.73 | Lin2_0_160_88 | 0.43663% | 26.11 | 0.38× [0.375, 0.384] |


### Two-stream matched comparison


| Side | Bank worst | Bank ms | Fastest eligible | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|
| 160 | 0.16071% | 73.89 | FD8_10_32_88 | 0.92258% | 38.87 | 0.526× [0.52, 0.536] |


### Cold beams matched comparison


| Side | Bank worst | Bank ms | Fastest eligible | Its worst | Its ms | Ratio and interval |
|---|---|---|---|---|---|---|
| 160 | 0.23937% | 67.73 | Delta_56_112_8 | 0.88338% | 159.9 | 2.36× [2.34, 2.37] |


| Side | Bank errors | Bank times | 1% solver | Errors | Times | Ratio and interval | Strict solver | Errors | Times | Ratio and interval |
|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 0.22761% / 0.23937% | 0.1003 / 7.055 / 60.58 / 67.73 | Delta_56_112_8 | 0.84429% / 0.88338% | 2.45 / 46.15 / 111 / 159.9 | 2.36× [2.34, 2.37] | FFT_80_128_8 | 0.10639% / 0.11175% | 6.218 / 129.2 / 133.7 / 269.1 | 3.97× [3.95, 3.99] |

The earlier [large-grid study](../vlasov4d-large/REPORT.md) reported 7.38× at 112 position and 128 velocity points per axis. It required the solver to match the bank’s 0.22103% median and 0.23245% worst error. Here the original equal-side menu at 112 gave 8.26× [8.22, 8.26] under that stricter rule. The output shapes, cohorts and candidate lists differ. Much of the gap at small sides disappears as the cost of writing the fields grows. The old threshold winner sat at the cheap edge of the search.

## Dimensions

The fastest eligible solver divided by bank time does not increase consistently with dimension. The point estimates do not support a general growing advantage.
The dimension advantage here belongs to separability. A single marginal is reused at every dimension. Comparing it with full grids cannot test sample growth for coupled problems. The linearized solver already exploits this structure and wins throughout.

| Dimensions | Largest side | Worst error | Total ms | Winner | Ratio and interval |
|---|---|---|---|---|---|
| 2 | 24 | 0.11404% | 40.45 | Lin2_0_48_64 | 0.0512× [0.0409, 0.0515] |
| 4 | 24 | 0.12259% | 40.35 | Lin2_0_48_64 | 0.0505× [0.0433, 0.0507] |
| 6 | 24 | 0.13469% | 44.96 | Lin2_0_48_64 | 0.147× [0.14, 0.148] |


## What happens over a longer cold-beam transient?

The extended bank met the 1% full-distribution target through $T=0.9$. The worst full-distribution errors were 0.71914% with the original bank and 0.34569% after retraining. The latter corresponds to 1.135% of the perturbation at its worst. The harder perturbation criterion would fail. Even fitting every answer separately gives 1.1306% worst error relative to the perturbation. Increasing only the number of time steps cannot fix that representation limit.

All 4,438 swapped-case checks and 4,438 shifted-time checks rejected the corrupted data. Largest accepted scaled replay gap was 1.13e-12.

Rejected cold-beam comparison 8490482 (1843 seconds) after GPU allocation failures. Its clocks and errors are excluded. The replacement keeps the reference on the host and adds the background during the last drift. See the memory amendment in the design.
Open questions include generalization beyond symmetric waves, late-time nonlinear saturation and the cost of training. Threshold matches depend on the finite solver menu.

Tufts gpu partition, vlasov4d-onepct namespace. 13 jobs used 3.5508 GPU-hours. Every accepted job used double precision and highest matmul precision.

Jobs 8490452, 8490454, 8490453, 8490480, 8490544, 8490481, 8491124, 8490412, 8490413, 8491252, 8491255, 8490479.
Verified checksums and reconstruction using archived reference projections. The jobs listed above were accepted. Results are in experiments/vlasov4d-onepct on exp/2026-12-19-vlasov4d-onepct.
