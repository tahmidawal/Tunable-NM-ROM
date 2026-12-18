**The harder-family study is complete.** The model wins at the paper’s output times, but its advantage disappears in several dense-output comparisons.

### Accuracy-matched speedups

Classical runtime divided by model runtime, including decoding and mesh transfers. Values above 1 favour the model.

| Output frequency | Median-matched | Worst-case-matched |
|---|---:|---:|
| Every 0.04 | 1.492–4.741× | 2.567–10.701× |
| Every 0.01 | 0.376–1.586× | 0.866–3.710× |

At \(128^3\), every 0.01, the classical solver was faster for **all eight median-matched settings**. The accurate width-128 model achieved 0.468× [0.292, 0.584] under median matching and 0.866× [0.866, 1.198] under worst-case matching.

All 96 published E1 seed-zero comparisons reproduced arithmetically. The numerical replay agreed within \(2.99\times10^{-15}\).

### Q1–Q6

| Question | Estimate [95% bootstrap interval] |
|---|---|
| Q1 · CN/AB2 time order | 2.012 [2.011, 2.027]¹ |
| Q1 · FD-CG spatial order | 1.992 [1.721, 2.050] |
| Q2 · Output-mesh slope | −0.0472 [−0.0485, −0.0400], flat |
| Q3 · Width-128 model time order | 1.885 [1.815, 1.886]¹ |
| Q4 · Width-floor slope | −0.632 [−0.709, −0.609]¹ |
| Q5 · Model cost exponent | 0.542 [0.536, 0.545] |
| Q5 · Classical cost exponent | 0.834 [0.821, 0.838]¹ |
| Q6 · Quadrature slope | −2.736 [−3.089, −2.251]¹ |

¹ Post-data sensitivities. The report retains the original failed or provisional analyses alongside them.

### Execution and verification

- **7 H200 jobs, 13.5569 GPU-hours** of the additional 40-hour budget. Jobs 8424523, 8432768, 8432769, 8432770, 8432778, 8436002 and 8436009.
- Independently reconstructed 8,392 trajectories within \(2.98\times10^{-14}\). All 244 pairs of negative controls failed as required.
- The original \(256^3\) spectral-tail test missed its threshold. The subsequent \(384^3\) verification passed at every matched output resolution. Primary ratios remain labelled provisional.
- All cluster directories were removed after checksum verification. Both studies regenerate byte-identically, and the accepted v1 documents are preserved.

The remaining limitations are solver stagnation in some tight development runs, unstable coarse classical configurations, and unmatched bootstrap draws for two width-192 comparisons.

### Deliverables

- [DESIGN-v2.md](experiments/conv-ns3d/DESIGN-v2.md)
- [REPORT.md](experiments/conv-ns3d/REPORT.md)
- [Complete matched-speedup tables](experiments/conv-ns3d/v2/MATCHES.md)
- [E1 reproduction controls](experiments/conv-ns3d/v2/CONTROL.md)
- [LAB-LOG-ENTRY.md](experiments/conv-ns3d/LAB-LOG-ENTRY.md)
- [Preserved v1 report](experiments/conv-ns3d/REPORT-v1.md)

Committed through `4b316bde6c` and mirrored at `afb7f68cf`. The worktree is clean.