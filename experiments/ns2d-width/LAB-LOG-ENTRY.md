## 2026-12-18

### Double shear width study on exp/2026-12-18-ns2d-width

Results under `experiments/ns2d-width/` from the Tufts `ns2d-width` namespace. Tufts jobs 8471807, 8471806, 8471524, 8471585, 8471525, 8471586 used 0.5353 GPU-hours with 13 hours reserved. Independent reconstruction checked 100,464 scores. Swapped cases and shifted times each exceeded 1e-06 discrepancy. Logs confirm `jax_backend=gpu`, double precision and highest matmul precision.

Development selected the refit bank and active tests. GAL passed the registered repair criterion. At widths 32, 64, 96, 128 its medians were 0.020704%, 0.0113%, 0.011416%, 0.011741% and the width slope was -0.4200 [-0.6932, -0.3069]. LSPG passed the registered repair criterion. At widths 32, 64, 96, 128 its medians were 0.020691%, 0.011299%, 0.011415%, 0.011739% and the width slope was -0.4196 [-0.6925, -0.3065].

GAL had its lowest median at width 64 (0.0113%). Median error rose from 64 to 96 by 1.0259%, then from 96 to 128 by 2.852%. At width 128 the v3 median was 24.42 times the new median. LSPG had its lowest median at width 64 (0.011299%). Median error rose from 64 to 96 by 1.0208%, then from 96 to 128 by 2.8377%. At width 128 the v3 median was 24.38 times the new median.

On development, increasing width from 32 to 128 reduced the original bank’s best aligned error from 0.12231% to 0.12162%. Yet GAL rollout error rose from 0.1319% to 0.298%. Median peak drift from the projected coefficients grew from 0.046115% to 0.27388%. At the largest width the extra columns carried a median 70.188% of squared drift at its peak. The refit used the same rule for choosing tests and brought the widest GAL error to 0.0093398%.

The classical strip solver was faster in all 24 new matches. At width 64 the model took 140.26 ms, including a median 92.34 ms to decode and return the fields. The dense joint match strip/1024/160 took 112.26 ms with median error 0.0056618% and maximum 0.011221%. The model’s corresponding errors were 0.011442% and 0.022623%. With both median and worst error matched, the dense-window classical-to-model time ratios were 0.7734×, 0.7256×, 0.6421×, 0.5820× in v3 and 0.7805×, 0.8003×, 0.7133×, 0.6474× with the selected method. On the sparse window they were 0.7734×, 0.7256×, 0.6421×, 0.5793× and 0.7805×, 0.8003×, 0.7133×, 0.6474×, respectively. A ratio above unity favors the model.

**Retraction A1.** Jobs 8471524, 8471525 integrated a whole horizon on every restart. We withdrew all 128 restart trajectories from those jobs. Reconstruction verified the saved states but could not check their physical times. In the repeats the largest first-endpoint difference from continuous integration was 0. Across 800 other trajectories, the largest change in a frame score was 1.06e-15. The selection was unchanged. Only the corrected restarts appear in the analysis.

The experiment cannot isolate a single training loss term. It does not establish stability on longer horizons, other training seeds or flows without strip symmetry.
