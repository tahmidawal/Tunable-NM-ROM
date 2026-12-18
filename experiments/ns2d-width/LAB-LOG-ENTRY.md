## 2026-12-18

### Double shear width study on exp/2026-12-18-ns2d-width

Results under `experiments/ns2d-width/` from the Tufts `ns2d-width` namespace. Tufts jobs 8471807, 8471806, 8471524, 8471585, 8471525, 8471586 used 0.5353 GPU-hours with 13 hours reserved. Independent reconstruction checked 100,464 scores. Swapped cases and shifted times each exceeded 1e-06 discrepancy. Logs confirm `jax_backend=gpu`, double precision and highest matmul precision.

**The gain comes from changing the trial space.** The replacement is a training-data POD bank (via the refit network). At width 128 the held-out median peak projection floor fell from 0.1274% to 0.0108%, a factor of 11.81×. We found no fix for the original learned bank. Even with full tests its development GAL error rose from 0.133% at width 32 to 0.272% at width 128.

The refit network takes the v3 training POD modes as input features. The frozen layers use slightly perturbed pairs of opposite weights. The identity $\mathrm{SiLU}(x)-\mathrm{SiLU}(-x)=x$ lets ideal pairs pass these features through. Fitting the output by singular value decomposition (SVD) gives the leading proper orthogonal decomposition (POD) modes of the training snapshots projected into the frozen feature span.

At widths 32 and 64 the mean principal cosines differ from unity by 6.68e-12 and 9.8e-11. At width 128 the smallest cosine is 0.955415. The v3 pool itself comes from a randomized SVD. These comparisons measure agreement with that approximation, without assuming exact equality to the full training POD space.

Development selected the training POD bank and active tests. GAL with the training POD bank passed the registered width criterion. At widths 32, 64, 96, 128 its medians were 0.020704%, 0.0113%, 0.011416%, 0.011741% and the width slope was -0.4200 [-0.6932, -0.3069]. LSPG with the training POD bank passed the registered width criterion. At widths 32, 64, 96, 128 its medians were 0.020691%, 0.011299%, 0.011415%, 0.011739% and the width slope was -0.4196 [-0.6925, -0.3065].

GAL had its lowest median at width 64 (0.0113%). Median error rose from 64 to 96 by 1.0259%, then from 96 to 128 by 2.852%. At width 128 the v3 median was 24.42 times the training POD median. LSPG had its lowest median at width 64 (0.011299%). Median error rose from 64 to 96 by 1.0208%, then from 96 to 128 by 2.8377%. At width 128 the v3 median was 24.38 times the training POD median.

On development, increasing width from 32 to 128 reduced the original bank’s best aligned error from 0.12231% to 0.12162%. Yet GAL rollout error rose from 0.1319% to 0.298%. Accumulating coefficient drift explains the v3 rise. Median peak drift from the projected coefficients grew from 0.046115% to 0.27388%. At the largest width the extra columns carried a median 70.188% of squared drift at its peak. The training POD bank used the same rule for choosing tests and brought the widest GAL error to 0.0093398%.

The learned bank’s Gram condition number was 1, so we did not try QR reorthogonalization or pivoted truncation. The largest reduced Jacobian condition number was 1.12, so we did not try solver regularization. We used denser quadrature as a check only. The existing rule integrates the retained products exactly and the largest relative tensor discrepancy was 8.53e-16, so we did not try a replacement quadrature rule. We kept the v3 test coverage rule for comparability and checked full testing. We did not test the separate span energy rule. Its effect remains open.

The classical strip solver was faster in all 24 new matches. At width 64 the model took 140.26 ms, including a median 92.34 ms to decode and return the fields. The dense joint match strip/1024/160 took 112.26 ms with median error 0.0056618% and maximum 0.011221%. The model’s corresponding errors were 0.011442% and 0.022623%. With both median and worst error matched, the dense-window classical-to-model time ratios were 0.7734×, 0.7256×, 0.6421×, 0.5820× in v3 and 0.7805×, 0.8003×, 0.7133×, 0.6474× with the training POD bank. On the sparse window they were 0.7734×, 0.7256×, 0.6421×, 0.5793× and 0.7805×, 0.8003×, 0.7133×, 0.6474×, respectively. A ratio above unity favors the model.

**Retraction A1.** Jobs 8471524, 8471525 integrated a whole horizon on every restart. We withdrew all 128 restart trajectories from those jobs. Reconstruction verified the saved states but could not check their physical times. In the repeats the largest first-endpoint difference from continuous integration was 0. Across 800 other trajectories, the largest change in a frame score was 1.06e-15. The selection was unchanged. Only the corrected restarts appear in the analysis.

The experiment cannot isolate a single training loss term. It does not establish stability on longer horizons, other training seeds or flows without strip symmetry.
