# Vlasov–Poisson lane

All 108 held-out case and grid combinations passed the 1% perturbation target. The largest errors over the full ladder were 0.2755% for Landau, 0.16071% for Two-stream, 0.35212% for Cold beams.

The 64-step march was the main source of the reported 4.8921% and 3.3278% errors. The archived scores used only the last 2 selected times on a common grid with 16 points per axis. Those points coincide with training nodes, so they hide errors between nodes. Taking 512 steps with the same width and rule removed most of the error. Interpolating the trained values additionally improved the full-grid result. The old timing comparison at different errors cannot establish a speedup at a common target.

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


Rejected cold-beam comparison 8490482 (1843 seconds) after GPU allocation failures. Its clocks and errors are excluded. The replacement keeps the reference on the host and adds the background during the last drift. See the memory amendment in the design.

Tufts gpu partition, vlasov4d-onepct namespace. 10 jobs used 3.2506 GPU-hours. Every accepted job used double precision and highest matmul precision.

Jobs 8490452, 8490454, 8490453, 8490480, 8490544, 8490481, 8490412, 8490413, 8490479.
Checksums, independent replay, swapped cases and shifted times passed. Results are in experiments/vlasov4d-onepct on exp/2026-12-19-vlasov4d-onepct.
