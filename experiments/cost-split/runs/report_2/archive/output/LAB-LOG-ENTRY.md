## 2026-12-18

### Cost split at fixed reduced resolution

8 Tufts simulation jobs used 2.4261 allocated GPU-hours in `cost-split`. Failed attempts total 0. Excluded method and mesh combinations total 2.

| Attempt | Job | State | GPU | Seconds | Commit |
|---|---|---|---|---|---|
| b2_1 | 8471517 | COMPLETED | NVIDIA A100 80GB PCIe | 488 | db156e2f0e34 |
| b3_1 | 8471514 | COMPLETED | NVIDIA H200 | 742 | db156e2f0e34 |
| easy_1 | 8471515 | COMPLETED | NVIDIA A100-PCIE-40GB | 2759 | db156e2f0e34 |
| fine_1 | 8471683 | COMPLETED | NVIDIA H200 | 771 | e9cfd8e48875 |
| hard_1 | 8471513 | COMPLETED | NVIDIA H200 | 673 | db156e2f0e34 |
| landau_1 | 8471518 | COMPLETED | NVIDIA A100 80GB PCIe | 703 | db156e2f0e34 |
| shear_1 | 8471516 | COMPLETED | NVIDIA A100 80GB PCIe | 1912 | db156e2f0e34 |
| stream_1 | 8471519 | COMPLETED | NVIDIA A100 80GB PCIe | 686 | db156e2f0e34 |

The registered interval supports a flat reduced march in 5 of 7 panels. Combined encoding and decoding satisfy both the slope and endpoint criteria in 2. An unresolved test has insufficient qualified evidence. At the largest grids the I/O cost ranges from 0.2024% to 1.689% of the fastest eligible classical cost. In planar Burgers and both phase-space families, I/O grows more slowly than the similarity criterion allows. The vortex-pair window is too short and the original three-dimensional NS spectral curve is incomplete.

| Family | Max $L$ | March $\alpha$ [CI] | Flat? | Iterations/step | Total ms | Fastest full ladder | I/O ratio | Similar and cheaper? |
|---|---|---|---|---|---|---|---|---|
| Burgers 2D | 5120 | 0.003 [0.001, 0.004] | yes | 1.02–1.02 | 50.65 | CC | 0.004267 | no |
| Burgers 3D | 384 | 0.001 [-0.00021, 0.001] | yes | 2.06–2.06 | 71.53 | CC | 0.004149 | yes |
| NS 2D · vortex pair | 5120 | 0.001 [-0.003, 0.028] descriptive | unresolved | 4.238–4.238 | 113.3 | Spectral | 0.003171 | unresolved |
| NS 2D · double shear | 5120 | 0.001 [0.001, 0.002] | yes | 2–3.006 | 53.97 | Spectral strip | 0.00501 | yes |
| NS 3D · family B | 320 | 0.001 [-0.001, 0.018] descriptive | unresolved | 3–3 fixed | 53.01 | FD-FFT | 0.01689 | unresolved |
| Vlasov–Poisson · Landau | 144 | 0.006 [0.002, 0.011] | yes | 3–3 | 25.74 | Centered Strang | 0.002051 | no |
| Vlasov–Poisson · two-stream | 144 | 0.006 [0.001, 0.009] | yes | 3.297–3.297 | 25.26 | Spectral Strang | 0.002024 | no |

**Post-data sensitivity** (excluded from the primary totals)

| Family | Max $L$ | March $\alpha$ [CI] | Flat? | Iterations/step | Total ms | Fastest full ladder | I/O ratio | Similar and cheaper? |
|---|---|---|---|---|---|---|---|---|
| NS 3D · family B (post-data sensitivity) | 320 | -0.001 [-0.001, -0.00025] post-data | yes | 3–3 fixed | 52.9 | FD-FFT | 0.01684 | no |

For vortex-pair pressure solves from $L=256$ to $L=1024$, median CG iterations per step rise from 210.1 to 856.3. Multigrid-preconditioned CG uses 5.005 to 5.855 cycles over the same endpoints. The reduced model uses 4.238 nonlinear iterations per step. These counts describe different units of work. Timings measure their costs.

Excluded from cost claims — NS 3D · family B Spectral at $L=256$ (nonfinite cases 0, 1), NS 3D · family B Spectral at $L=320$ (nonfinite cases 0, 1). Amendment A2 tests 640 spectral steps after the 160-step failures. The new spectral curve passes at 7 of 7 sizes. The original exclusions stand. No prior result was retracted.

**Post-data double-shear sensitivity A5.** Keeping only sizes in the original fit that resolve every bank frequency ($L=1024, 1536, 2048, 3072, 4096, 5120$), the march slope is 0.001 [0.001, 0.002], the I/O slope is 0.900 [0.898, 0.903] and the spectral strip slope is 0.971 [0.971, 0.972]. The absolute I/O slope gap is 0.07143, within the 0.15 limit. The model iteration range is 2–2 per step. The registered fit remains unchanged.

Across 204 accepted cells, the largest replay discrepancy is 1.102e-14. The smallest changes from swapping cases and shifting times are 0.01819 and 0.07352. A second check on the pulled samples and references reproduced scores within 2.645e-14 and repeated both controls. The largest accepted stage-sum discrepancy is 3.768%.

All accepted timing calls passed the independent score check. Wrong-case and shifted-time controls failed as required. Excluded cells and failed attempts are listed in the report. No historical result is superseded by an equal-accuracy claim. The fixed head count and finite reference grids limit interpretation. Accuracy matching and asymptotic guarantees remain open.

Branch `exp/2026-12-18-cost-split`, directory `experiments/cost-split/`. See `DESIGN.md`, `REPORT.md` and `checks/summary.json`.
