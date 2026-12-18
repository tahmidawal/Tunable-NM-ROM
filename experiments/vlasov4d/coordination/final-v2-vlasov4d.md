**V2 is complete, committed and synced.** The trained coordinate-network bank meets the accuracy target on both families. **No statistically supported accuracy-matched speedup survived the expanded classical comparison.**

### Results

At \(T=16\), width 40 and 2,048 tight steps, errors relative to the perturbation were:

| Metric | Landau | Two-stream |
|---|---:|---:|
| Median peak error | 0.23546% | 0.14878% |
| Worst peak error | 0.23599% | 0.15553% |
| Model time order | 1.9952 | 1.9873 |
| Output-grid slope | −0.1366 | −0.0080 |

The registered two-stream comparison showed a **1.583×** speedup at width 16. A separately registered post-data comparison with smaller spatial grids and intermediate step counts reduced it to **1.049× [0.987, 1.064]**.

The H100 sweep reached \(128^4\). Evolution remained near 8 ms. The fitted saturated cost exponents were 0.9840 for spectral, 0.9843 for centred and 0.8686 for decoding. The complete model had no qualifying saturation plateau.

### Execution and verification

- **12 Tufts jobs, 0.7611 GPU-hours**, including one failed attempt.
- 40,100 independent numerical checks, maximum scaled discrepancy \(1.31\times10^{-13}\).
- All paired bootstrap selections and intervals independently reproduced.
- `finalize.sh --check` passed. Cluster job directories were removed.
- Final commit `cb29d03692`, with an identical GitHub mirror tree. Working tree clean.

The smallest Landau quadrature diverged on all six cases. The report preserves that failure, the pilot results and the documented omission of one fixed-feature comparator from the expanded menu. Every trained-width winner was included.

### Deliverables

- [DESIGN-v2.md](experiments/vlasov4d/DESIGN-v2.md)
- [REPORT.md](experiments/vlasov4d/REPORT.md)
- [SETUP-FOR-HARI.md](experiments/vlasov4d/SETUP-FOR-HARI.md)
- [LAB-LOG-ENTRY.md](experiments/vlasov4d/LAB-LOG-ENTRY.md)

The remaining scientific questions are broader parameter families, specialized low-rank comparators, quadrature accuracy and offline cost recovery. The setup note is ready for the coordinating session to forward.