## 2026-12-17

### Vlasov–Poisson v2 · long-horizon trained coordinate bank

[Registration and amendments](DESIGN-v2.md) · [Generated report](REPORT.md) · [Setup for Hari](SETUP-FOR-HARI.md) · [Pilot lab entry](pilot/LAB-LOG-ENTRY.md)

Branch `exp/2026-12-17-vlasov4d`, lane `experiments/vlasov4d/`, Tufts `gpu` in `/cluster/tufts/paralab/tawal01/vlasov4d/`. The long-horizon study used 12 jobs including the failed attempt, 2,740 allocated GPU-seconds or 0.7611 of 40 GPU-hours. Jobs were r2l 8411694, r2t 8411695, n2lb 8411792, n2t 8411735, m2l 8411789, m2t 8411790, s2l 8411791, x2l 8411821, x2t 8411822, c2l 8411944, c2t 8411945, n2l 8411734.

At $T=16$, the width-40 trained bank at 2048 steps with the tight solver tolerance met the 1% perturbation target. Median peak error was **0.23546%** on Landau and **0.14878%** on two-stream. The worst cases were 0.23599% and 0.15553%, respectively. Median final electric energy relative to its initial value was 0.0044072 on Landau and 79.645 on two-stream. Mesh slopes were -0.1366 [-0.1454, -0.1296] and -0.0080 [-0.0085, -0.0051]. Widest time orders were 1.9952 [1.9949, 1.9953] and 1.9873 [1.9870, 1.9878]. The registered width test left too few Landau widths for a rate. All widths passed with the post-data fine steps. The error dependence on width was nonmonotone.

**No accuracy-matched speedup survived the expanded solver comparison.** Landau showed no speedup in either menu. The registered two-stream menu gave wins at widths 16, 24, 32, 40. Adding smaller spatial grids and intermediate step counts in the post-data challenge removed those wins. A win requires the entire interval for classical time divided by model time to exceed unity. For two-stream at $R'=16$ and 256 steps, the registered joint ratio was **1.583× [1.528, 1.614]**. In the post-data comparison it was **1.049× [0.987, 1.064]**. In that check the model took 29.9 ms with 0.096813% median and 0.11086% worst error. The cheapest joint match (fft 6×40 / 240) took 31.3 ms with 0.094523% median and 0.098354% worst error. That median error difference is smaller than the 0.0054023% maximum estimated reference time error. Close matches depend on the chosen reference. On Landau at this width, the post-data joint match took 9.22 ms versus 26.3 ms for the model, a ratio of 0.351× [0.330, 0.370].

**A3 erratum.** The enumerated menu omitted the registered fixed-feature two-stream winner (fft 16×16 / 32) in the post-data challenge. All trained-width winners were included.

From $32^4$ to $128^4$, model evolution went from 7.94 to 7.92 ms, and decoding from 0.526 to 4.3 ms. On the throughput plateaus, exponents against total points were 0.9840 for spectral, 0.9843 for centred and 0.8686 for decoding. The complete model had no qualifying plateau.

The [v1 pilot](pilot/REPORT.md) used fixed Fourier–Hermite features at $T=3.2$. Its 31.0× same-grid ratio compared unequal accuracies. The interpolated coarse solver took 5.3 ms versus 8.14 ms for the model, with distribution errors 0.30624% and 0.067118%. That ratio provides no evidence of an accuracy-matched speedup. The pilot data remain available.

The first Landau training job failed to serialize divergent rollouts at $b=24$. Its scores were excluded. The repeat independently reproduced all 6 failures. The all-rule Landau slope is unavailable. The registered two-stream slope was -2.1326 [-2.1544, -2.1299]. Across 40,100 checks, the largest scaled difference was 1.31e-13. Corruption checks flagged 32,874 of 32,880 comparisons. Archives were hash-checked and Tufts job directories removed.

Open questions include larger and less symmetric populations, timing a low-rank comparator, reducing lattice error and recovering offline costs. The post-data challenge does not establish a global classical optimum.
