# How the span width affects double shear rollouts

These [registered comparisons](DESIGN.md) use 12 previously published evaluation cases. Results are final for this training set, Fourier band, horizon and timing menu.

**The gain comes from changing the trial space.** The replacement is a training-data POD bank (via the refit network). At width 128 the held-out median peak projection floor fell from 0.1274% to 0.0108%, a factor of 11.81×. We found no fix for the original learned bank. Even with full tests its development GAL error rose from 0.133% at width 32 to 0.272% at width 128.

GAL with the training POD bank passed the registered width criterion. At widths 32, 64, 96, 128 its medians were 0.020704%, 0.0113%, 0.011416%, 0.011741% and the width slope was -0.4200 [-0.6932, -0.3069]. LSPG with the training POD bank passed the registered width criterion. At widths 32, 64, 96, 128 its medians were 0.020691%, 0.011299%, 0.011415%, 0.011739% and the width slope was -0.4196 [-0.6925, -0.3065].

GAL had its lowest median at width 64 (0.0113%). Median error rose from 64 to 96 by 1.0259%, then from 96 to 128 by 2.852%. At width 128 the v3 median was 24.42 times the training POD median. LSPG had its lowest median at width 64 (0.011299%). Median error rose from 64 to 96 by 1.0208%, then from 96 to 128 by 2.8377%. At width 128 the v3 median was 24.38 times the training POD median.

On development, increasing width from 32 to 128 reduced the original bank’s best aligned error from 0.12231% to 0.12162%. Yet GAL rollout error rose from 0.1319% to 0.298%. Accumulating coefficient drift explains the v3 rise. Median peak drift from the projected coefficients grew from 0.046115% to 0.27388%. At the largest width the extra columns carried a median 70.188% of squared drift at its peak. The training POD bank used the same rule for choosing tests and brought the widest GAL error to 0.0093398%.

The classical strip solver was faster in all 24 new matches. At width 64 the model took 140.26 ms, including a median 92.34 ms to decode and return the fields. The dense joint match strip/1024/160 took 112.26 ms with median error 0.0056618% and maximum 0.011221%. The model’s corresponding errors were 0.011442% and 0.022623%. With both median and worst error matched, the dense-window classical-to-model time ratios were 0.7734×, 0.7256×, 0.6421×, 0.5820× in v3 and 0.7805×, 0.8003×, 0.7133×, 0.6474× with the training POD bank. On the sparse window they were 0.7734×, 0.7256×, 0.6421×, 0.5793× and 0.7805×, 0.8003×, 0.7133×, 0.6474×, respectively. A ratio above unity favors the model.

![Held-out rollout error and best projection for the v3 learned and training POD banks](widths.svg)

Development chose the training POD bank and active tests. The absolute target was 0.1%. At the widest setting GAL reached 0.011741% and LSPG reached 0.011739%.

## How the training POD bank changes the trial space

The refit network takes the v3 training POD modes as input features. The frozen layers use slightly perturbed pairs of opposite weights. The identity $\mathrm{SiLU}(x)-\mathrm{SiLU}(-x)=x$ lets ideal pairs pass these features through. Fitting the output by singular value decomposition (SVD) gives the leading proper orthogonal decomposition (POD) modes of the training snapshots projected into the frozen feature span.

**Post-data check of the saved banks.** At each width $r$ the principal cosines are the singular values of $P_r^\top G_r$. The columns of $P_r$ are the first $r$ saved v3 training POD modes and $G_r$ contains the corresponding replacement bank in the same velocity coordinates.

| Width | Smallest principal cosine | Gap of mean cosine from unity |
| --- | --- | --- |
| 32 | 0.999999999857 | 6.68e-12 |
| 64 | 0.999999995094 | 9.8e-11 |
| 96 | 0.999991196694 | 1.43e-07 |
| 128 | 0.955415008070 | 0.000645 |

At widths 32 and 64 the mean principal cosines differ from unity by 6.68e-12 and 9.8e-11. At width 128 the smallest cosine is 0.955415. The v3 pool itself comes from a randomized SVD. These comparisons measure agreement with that approximation, without assuming exact equality to the full training POD space.

## What changes with width on development cases

Training used seed 2026121901 and network seed 2026121902. Selection used 8 separate cases from seed 2026121905. Lists follow widths 32, 64, 96, 128. Each score is the largest velocity distance across 20 evolved frames through $T=0.04$, divided by the initial reference norm.

At each frame the squared error splits into the squared best projection error and the squared drift from those coefficients, all at the recovered translation. The two components can peak at different times.

| Bank | Best projection | Leading column omitted |
| --- | --- | --- |
| v3 learned | 0.12231%, 0.12165%, 0.12162%, 0.12162% | 99.923%, 99.923%, 99.923%, 99.923% |
| Training POD | 0.014601%, 0.0093427%, 0.0093398%, 0.0093396% | 99.924%, 99.924%, 99.924%, 99.924% |

The original learned bank uses the v3 training objective. The training POD bank uses the same 512 training trajectories and a newly initialized, frozen SiLU network. Only the output weights are fitted, with the high-frequency penalty removed. Active tests cover at least 98% of each column. Full tests include the entire retained band.

The training POD calculation retained 512 feature directions. The energy threshold was fixed, so the actual number of tests changed with the bank. The table gives nominal real test counts, compressed LSPG row counts, and the relative discrepancy between the training POD interaction tensor and its denser check.

| Width | v3 learned tests | Training POD tests | Compressed rows | Tensor discrepancy |
| --- | --- | --- | --- | --- |
| 32 | 13348 | 14776 | 320 | 8.19e-16 |
| 64 | 13852 | 15560 | 384 | 8.37e-16 |
| 96 | 14168 | 15784 | 448 | 8.51e-16 |
| 128 | 14348 | 15908 | 512 | 8.56e-16 |

Production uses 80 steps at tolerance 1e-07. Both tight development panels use 640 steps at 1e-09. The registered held-out floor checks use their own step ladders below.

| Bank | Tests | GAL production | LSPG production | GAL tight | LSPG tight | Preferred | Geometric mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3 learned | active | 0.13192%, 0.18141%, 0.2257%, 0.29781% | 0.13137%, 0.17481%, 0.2081%, 0.28146% | 0.1319%, 0.18139%, 0.22551%, 0.298% | 0.13181%, 0.18043%, 0.22288%, 0.29565% | False | 0.19771% |
| v3 learned | full | 0.13245%, 0.15983%, 0.20772%, 0.27187% | 0.1317%, 0.15509%, 0.19152%, 0.25191% | 0.13258%, 0.1598%, 0.20766%, 0.27206% | 0.13247%, 0.15896%, 0.20526%, 0.26916% | False | 0.18341% |
| Training POD | active | 0.018364%, 0.009343%, 0.00934%, 0.0093398% | 0.017833%, 0.009343%, 0.00934%, 0.0093398% | 0.018164%, 0.0093429%, 0.0093399%, 0.0093398% | 0.018094%, 0.0093429%, 0.0093399%, 0.0093398% | True | 0.011023% |
| Training POD | full | 0.0184%, 0.0093429%, 0.0093399%, 0.0093399% | 0.01786%, 0.0093429%, 0.0093399%, 0.0093399% | 0.018206%, 0.0093428%, 0.0093398%, 0.0093398% | 0.018134%, 0.0093428%, 0.0093398%, 0.0093398% | True | 0.011028% |

Preference required stable adjacent medians and improvement at the widest setting in all panels. The geometric mean breaks ties within the best available group. The [frozen decision](checks/decision.json) includes the complete development record.

### Accumulation and testing

**Retraction A1.** Jobs 8471524, 8471525 integrated a whole horizon on every restart. We withdrew all 128 restart trajectories from those jobs. Reconstruction verified the saved states but could not check their physical times. In the repeats the largest first-endpoint difference from continuous integration was 0. Across 800 other trajectories, the largest change in a frame score was 1.06e-15. The selection was unchanged. Only the corrected restarts appear in the analysis.

| Bank | Tests | Width | First drift | Peak drift | Tail share | Restart drift | Power |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3 learned | active | 32 | 0.0027186% | 0.046115% | 0% | 0.0041442% | 3.2e-06 |
| v3 learned | active | 64 | 0.005896% | 0.13949% | 51.369% | 0.0070014% | 3.4e-06 |
| v3 learned | active | 96 | 0.0095703% | 0.19065% | 63.033% | 0.011571% | 3.49e-06 |
| v3 learned | active | 128 | 0.014401% | 0.27388% | 70.188% | 0.016707% | 3.69e-06 |
| v3 learned | full | 32 | 0.0025084% | 0.04891% | 0% | 0.004035% | 3.26e-16 |
| v3 learned | full | 64 | 0.005903% | 0.11239% | 46.885% | 0.0069184% | 4.65e-16 |
| v3 learned | full | 96 | 0.0088563% | 0.17147% | 59.035% | 0.011339% | 7.56e-16 |
| v3 learned | full | 128 | 0.014113% | 0.24541% | 70.317% | 0.016337% | 6.45e-16 |
| Training POD | active | 32 | 0.00024087% | 0.011173% | 0% | 0.0018017% | 1.96e-06 |
| Training POD | active | 64 | 5.5102e-05% | 0.0020156% | 48.469% | 0.00055764% | 9.23e-07 |
| Training POD | active | 96 | 4.4749e-05% | 0.0021525% | 71.347% | 0.00042883% | 4.94e-07 |
| Training POD | active | 128 | 5.2745e-05% | 0.0022595% | 86.774% | 0.00063557% | 2.12e-07 |
| Training POD | full | 32 | 0.00023695% | 0.011056% | 0% | 0.0018089% | 5.76e-16 |
| Training POD | full | 64 | 5.1278e-05% | 0.0025341% | 51.196% | 0.00060631% | 7.77e-16 |
| Training POD | full | 96 | 3.2218e-05% | 0.002077% | 77.274% | 0.00051273% | 7.98e-16 |
| Training POD | full | 128 | 5.491e-05% | 0.0025556% | 86.586% | 0.00066726% | 5.62e-16 |

At width 128, restarting the original GAL from each projected frame changed median peak coefficient drift from 0.27388% to 0.016707%, a ratio of 16.4. The tail above width 32 held 70.188% of its error energy at peak drift. Restarting requires reference information and serves only as a control.

### Numerical alternatives

| Width | Gram | Mass | Jacobian | Rescaled mass | Dense residual | Dense Jacobian | Coarse residual | Coarse Jacobian |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 1 | 1.0321 | 1.0463 | 1.011e+08 | 1.03e-15 | 5.14e-17 | 0.123 | 0.0221 |
| 64 | 1 | 1.0495 | 1.0706 | 1.0135e+08 | 1.03e-15 | 4.87e-17 | 0.187 | 0.0331 |
| 96 | 1 | 1.0608 | 1.0884 | 1.0108e+08 | 1.06e-15 | 5.11e-17 | 0.242 | 0.0422 |
| 128 | 1 | 1.086 | 1.1168 | 1.0156e+08 | 9.38e-16 | 5.59e-17 | 0.304 | 0.0494 |

Condition numbers and relative quadrature discrepancies are maxima over projected states and cases. The deliberately rescaled mass column shows the smallest condition number across cases. The dense rule checks the original product rule. Coarse integration is an aliasing control.

| Width | Time | Coarse time | Solver | Loose solver | Test change |
| --- | --- | --- | --- | --- | --- |
| 32 | 7.5394e-05% | 0.025547% | 3.0868e-10% | 9.3511e-06% | 0.012498% |
| 64 | 7.9524e-05% | 0.026934% | 4.1002e-10% | 1.5662e-05% | 0.044487% |
| 96 | 8.4628e-05% | 0.028682% | 4.5897e-10% | 2.218e-05% | 0.072514% |
| 128 | 8.6995e-05% | 0.029286% | 4.9218e-10% | 2.4398e-05% | 0.077052% |

Entries are medians of maximum trajectory distances for original GAL. Time compares 320 against 640 tight steps. Coarse time starts at 20. Solver tightens the final solve from 1e-09 to 1e-11. Loose solver compares 0.01 against 1e-09 at 80 steps. Test change switches to full tests at the fine step.

The original bank is orthonormal. Tested mass and step Jacobian condition numbers peaked at 1.086 and 1.117. Dense quadrature changed the residual and Jacobian by at most 1.06e-15 in relative norm. The largest median time and solver changes were 8.6995e-05% and 4.9218e-10%. The coarse and loose controls made both effects larger at every width. These numerical effects are too small to explain the rise.

Restoring all tests brought the largest absolute nonlinear power down from 3.69e-06 to 7.56e-16. The widest error fell to 0.27206%, but the upward trend persisted. Switching to LSPG also preserved the rise. The comparisons point to how the learned span evolves, with a smaller contribution from test truncation. They do not identify a single loss term or prove dynamical instability.

The learned bank’s Gram condition number was 1, so we did not try QR reorthogonalization or pivoted truncation. The largest reduced Jacobian condition number was 1.12, so we did not try solver regularization. We used denser quadrature as a check only. The existing rule integrates the retained products exactly and the largest relative tensor discrepancy was 8.53e-16, so we did not try a replacement quadrature rule. We kept the v3 test coverage rule for comparability and checked full testing. We did not test the separate span energy rule. Its effect remains open.

**Post-data diagnostic A2.** The median peak reference norm outside the bank’s allowed Fourier band was 0.0091865% [0.0086833%, 0.0098987%]. Even exact coefficients cannot recover these modes. The training POD projection at width 128 reached 0.0093396%, close to that bound. Independent sums over velocity and vorticity agreed to 1.36e-20. The following paired ratios compare width 128 to 32 on development only.

| Bank | Tests | GAL median error ratio [interval] | GAL median drift ratio [interval] |
| --- | --- | --- | --- |
| v3 learned | active | 2.2593 [1.7832, 2.6437] | 5.9391 [4.3243, 6.8947] |
| v3 learned | full | 2.0520 [1.6971, 2.3993] | 5.0176 [3.9811, 5.8822] |
| Training POD | active | 0.5142 [0.3561, 0.6278] | 0.2022 [0.1216, 0.4665] |
| Training POD | full | 0.5130 [0.3578, 0.6375] | 0.2312 [0.1222, 0.4768] |

## Width floors on the sealed cohort

The registered width criterion allows at most a 10% rise between adjacent medians. It requires a time-converged slope with upper interval endpoint below 0.1 and a lower error than v3 at the widest setting. The largest final time-refinement distance was 0.98082% of the median error against the 1% cutoff. A negative overall slope can coexist with local increases.

Evaluation used seed 2026121903, output side 1024, reference side 2048 and 1600 reference steps. Intervals at 95% confidence use paired case resampling with 2000 draws and seed 20261211. Width slopes regress log medians on log width.

| Method | Published v3 medians | Published v3 slope | Training POD medians | Training POD slope |
| --- | --- | --- | --- | --- |
| GAL | 0.13502%, 0.17747%, 0.23988%, 0.28672% | 0.5467 [0.4951, 0.6168] | 0.020704%, 0.0113%, 0.011416%, 0.011741% | -0.4200 [-0.6932, -0.3069] |
| LSPG | 0.13501%, 0.17727%, 0.23924%, 0.28624% | 0.5452 [0.4929, 0.6151] | 0.020691%, 0.011299%, 0.011415%, 0.011739% | -0.4196 [-0.6925, -0.3065] |

The published LSPG baseline uses the post-data refinement in [v3](../conv-ns2d/REPORT.md). Original median projections were 0.12814%, 0.12741%, 0.1274%, 0.1274%.

| Method | Steps | Width | Cases | Projection | Median [interval] | Maximum | Outliers | Change | Distance | Solver | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GAL | 640 | 32 | 12 | 0.017262% | 0.020704% [0.019111%, 0.030255%] | 0.038414% | 0 | 0.056355% | 0.4925% | 2.486e-06% | resolved |
| GAL | 640 | 64 | 12 | 0.011004% | 0.0113% [0.0093081%, 0.016129%] | 0.022667% | 0 | 0.0079634% | 0.96908% | 6.5337e-06% | resolved |
| GAL | 640 | 96 | 12 | 0.010812% | 0.011416% [0.0093046%, 0.016262%] | 0.022937% | 0 | 0.025224% | 0.98082% | 7.0524e-06% | resolved |
| GAL | 640 | 128 | 12 | 0.010787% | 0.011741% [0.0093044%, 0.016625%] | 0.023557% | 0 | 0.010244% | 0.951% | 7.0451e-06% | resolved |
| LSPG | 2560 | 32 | 12 | 0.017262% | 0.020691% [0.019089%, 0.030219%] | 0.038357% | 0 | 0.043514% | 0.20401% | 2.5215e-07% | resolved |
| LSPG | 2560 | 64 | 12 | 0.011004% | 0.011299% [0.0093081%, 0.016128%] | 0.022667% | 0 | 0.0085888% | 0.083558% | 8.5353e-08% | resolved |
| LSPG | 2560 | 96 | 12 | 0.010812% | 0.011415% [0.0093046%, 0.016261%] | 0.022935% | 0 | 0.020063% | 0.1106% | 8.4174e-08% | resolved |
| LSPG | 2560 | 128 | 12 | 0.010787% | 0.011739% [0.0093044%, 0.016623%] | 0.023553% | 0 | 0.020482% | 0.11261% | 1.0561e-07% | resolved |

Time resolution requires the median error change, median state distance on halving the step, and median audit distance each below 1% of the fine median. Outliers above 3 times the median stay in the comparison.

## Accuracy-matched queries

Published ratios use job 8424829. The training POD model and all its comparators ran together in job 8471806.

Each GPU job measures the complete host query with 3 repetitions per case. The model takes 80 steps. Classical steps 80, 160, 320, 640 cross strip PS sides 128, 256, 384, 512, 640, 768, 896, 1024, square PS sides 256, 512, 768, 1024 and strip FD sides 128, 256, 512, 768, 1024. Each timed output supplies its own score. Only within-job ratios are meaningful. Intervals are conditional on finding a match and exclude retiming or retraining uncertainty. Each resample holds stability fixed and selects the fastest eligible median time again.

The largest change in a frame score across repetitions was 0 in v3 and 0 in the repeat. Both menus used the same random order from seed 2026121904. The training POD model’s stage times are medians over repetitions and then cases. Separate medians need not sum to the total.

| Width | Total ms | Project ms | Evolve ms | Decode ms | Time outliers |
| --- | --- | --- | --- | --- | --- |
| 32 | 131.41 | 3.37 | 36.18 | 91.90 | 0 |
| 64 | 140.26 | 3.42 | 44.17 | 92.34 | 0 |
| 96 | 157.38 | 3.38 | 61.90 | 92.05 | 0 |
| 128 | 173.39 | 3.43 | 77.56 | 92.47 | 0 |

### Maximum over 20 evolved times

v3 learned excluded PS/1024/80.

Training POD excluded PS/1024/80.

| Bank | Width | Median | Maximum | Outliers | Model ms | Match | Winner | Winner ms | Ratio [interval] | Unmatched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3 learned | 32 | 0.13493% | 0.14981% | 0 | 129.90 | median | strip/768/80 | 100.47 | 0.7734 [0.7717, 0.7751] | 0 |
| v3 learned | 32 | 0.13493% | 0.14981% | 0 | 129.90 | worst | strip/768/80 | 100.47 | 0.7734 [0.7717, 0.7751] | 0 |
| v3 learned | 32 | 0.13493% | 0.14981% | 0 | 129.90 | joint | strip/768/80 | 100.47 | 0.7734 [0.7717, 0.7751] | 0 |
| v3 learned | 64 | 0.17268% | 0.21216% | 0 | 138.46 | median | strip/768/80 | 100.47 | 0.7256 [0.7240, 0.7274] | 0 |
| v3 learned | 64 | 0.17268% | 0.21216% | 0 | 138.46 | worst | strip/768/80 | 100.47 | 0.7256 [0.7240, 0.7274] | 0 |
| v3 learned | 64 | 0.17268% | 0.21216% | 0 | 138.46 | joint | strip/768/80 | 100.47 | 0.7256 [0.7240, 0.7274] | 0 |
| v3 learned | 96 | 0.22227% | 0.26568% | 0 | 156.46 | median | strip/768/80 | 100.47 | 0.6421 [0.6395, 0.6439] | 0 |
| v3 learned | 96 | 0.22227% | 0.26568% | 0 | 156.46 | worst | strip/768/80 | 100.47 | 0.6421 [0.6395, 0.6439] | 0 |
| v3 learned | 96 | 0.22227% | 0.26568% | 0 | 156.46 | joint | strip/768/80 | 100.47 | 0.6421 [0.6395, 0.6439] | 0 |
| v3 learned | 128 | 0.27417% | 0.38086% | 0 | 172.63 | median | strip/768/80 | 100.47 | 0.5820 [0.5773, 0.5849] | 0 |
| v3 learned | 128 | 0.27417% | 0.38086% | 0 | 172.63 | worst | strip/512/80 | 100.01 | 0.5793 [0.5763, 0.5840] | 0 |
| v3 learned | 128 | 0.27417% | 0.38086% | 0 | 172.63 | joint | strip/768/80 | 100.47 | 0.5820 [0.5773, 0.5849] | 0 |
| Training POD | 32 | 0.020743% | 0.037047% | 0 | 131.41 | median | strip/896/80 | 102.57 | 0.7805 [0.7767, 0.8359] | 0 |
| Training POD | 32 | 0.020743% | 0.037047% | 0 | 131.41 | worst | strip/896/80 | 102.57 | 0.7805 [0.7766, 0.7830] | 0 |
| Training POD | 32 | 0.020743% | 0.037047% | 0 | 131.41 | joint | strip/896/80 | 102.57 | 0.7805 [0.7767, 0.8359] | 0 |
| Training POD | 64 | 0.011442% | 0.022623% | 0 | 140.26 | median | strip/1024/160 | 112.26 | 0.8003 [0.7846, 0.8082] | 0 |
| Training POD | 64 | 0.011442% | 0.022623% | 0 | 140.26 | worst | strip/1024/160 | 112.26 | 0.8003 [0.7829, 0.8082] | 0 |
| Training POD | 64 | 0.011442% | 0.022623% | 0 | 140.26 | joint | strip/1024/160 | 112.26 | 0.8003 [0.7964, 0.8082] | 0 |
| Training POD | 96 | 0.011501% | 0.022917% | 0 | 157.38 | median | strip/1024/160 | 112.26 | 0.7133 [0.6984, 0.7205] | 0 |
| Training POD | 96 | 0.011501% | 0.022917% | 0 | 157.38 | worst | strip/1024/160 | 112.26 | 0.7133 [0.6983, 0.7204] | 0 |
| Training POD | 96 | 0.011501% | 0.022917% | 0 | 157.38 | joint | strip/1024/160 | 112.26 | 0.7133 [0.7107, 0.7205] | 0 |
| Training POD | 128 | 0.011889% | 0.02356% | 0 | 173.39 | median | strip/1024/160 | 112.26 | 0.6474 [0.6351, 0.6533] | 0 |
| Training POD | 128 | 0.011889% | 0.02356% | 0 | 173.39 | worst | strip/1024/160 | 112.26 | 0.6474 [0.6335, 0.6532] | 0 |
| Training POD | 128 | 0.011889% | 0.02356% | 0 | 173.39 | joint | strip/1024/160 | 112.26 | 0.6474 [0.6455, 0.6533] | 0 |

### Maximum over 5 evolved times

v3 learned excluded PS/1024/80.

Training POD excluded PS/1024/80.

| Bank | Width | Median | Maximum | Outliers | Model ms | Match | Winner | Winner ms | Ratio [interval] | Unmatched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3 learned | 32 | 0.13493% | 0.14981% | 0 | 129.90 | median | strip/768/80 | 100.47 | 0.7734 [0.7717, 0.7751] | 0 |
| v3 learned | 32 | 0.13493% | 0.14981% | 0 | 129.90 | worst | strip/768/80 | 100.47 | 0.7734 [0.7717, 0.7751] | 0 |
| v3 learned | 32 | 0.13493% | 0.14981% | 0 | 129.90 | joint | strip/768/80 | 100.47 | 0.7734 [0.7717, 0.7751] | 0 |
| v3 learned | 64 | 0.17268% | 0.21216% | 0 | 138.46 | median | strip/768/80 | 100.47 | 0.7256 [0.7240, 0.7274] | 0 |
| v3 learned | 64 | 0.17268% | 0.21216% | 0 | 138.46 | worst | strip/768/80 | 100.47 | 0.7256 [0.7240, 0.7274] | 0 |
| v3 learned | 64 | 0.17268% | 0.21216% | 0 | 138.46 | joint | strip/768/80 | 100.47 | 0.7256 [0.7240, 0.7274] | 0 |
| v3 learned | 96 | 0.22227% | 0.26568% | 0 | 156.46 | median | strip/768/80 | 100.47 | 0.6421 [0.6395, 0.6439] | 0 |
| v3 learned | 96 | 0.22227% | 0.26568% | 0 | 156.46 | worst | strip/768/80 | 100.47 | 0.6421 [0.6395, 0.6439] | 0 |
| v3 learned | 96 | 0.22227% | 0.26568% | 0 | 156.46 | joint | strip/768/80 | 100.47 | 0.6421 [0.6395, 0.6439] | 0 |
| v3 learned | 128 | 0.27417% | 0.38086% | 0 | 172.63 | median | strip/512/80 | 100.01 | 0.5793 [0.5764, 0.5839] | 0 |
| v3 learned | 128 | 0.27417% | 0.38086% | 0 | 172.63 | worst | strip/512/80 | 100.01 | 0.5793 [0.5763, 0.5840] | 0 |
| v3 learned | 128 | 0.27417% | 0.38086% | 0 | 172.63 | joint | strip/512/80 | 100.01 | 0.5793 [0.5764, 0.5842] | 0 |
| Training POD | 32 | 0.020743% | 0.037047% | 0 | 131.41 | median | strip/896/80 | 102.57 | 0.7805 [0.7767, 0.8359] | 0 |
| Training POD | 32 | 0.020743% | 0.037047% | 0 | 131.41 | worst | strip/896/80 | 102.57 | 0.7805 [0.7766, 0.7830] | 0 |
| Training POD | 32 | 0.020743% | 0.037047% | 0 | 131.41 | joint | strip/896/80 | 102.57 | 0.7805 [0.7767, 0.8359] | 0 |
| Training POD | 64 | 0.011442% | 0.022623% | 0 | 140.26 | median | strip/1024/160 | 112.26 | 0.8003 [0.7825, 0.8082] | 0 |
| Training POD | 64 | 0.011442% | 0.022623% | 0 | 140.26 | worst | strip/1024/160 | 112.26 | 0.8003 [0.7829, 0.8082] | 0 |
| Training POD | 64 | 0.011442% | 0.022623% | 0 | 140.26 | joint | strip/1024/160 | 112.26 | 0.8003 [0.7961, 0.8082] | 0 |
| Training POD | 96 | 0.011501% | 0.022917% | 0 | 157.38 | median | strip/1024/160 | 112.26 | 0.7133 [0.6973, 0.7205] | 0 |
| Training POD | 96 | 0.011501% | 0.022917% | 0 | 157.38 | worst | strip/1024/160 | 112.26 | 0.7133 [0.6983, 0.7204] | 0 |
| Training POD | 96 | 0.011501% | 0.022917% | 0 | 157.38 | joint | strip/1024/160 | 112.26 | 0.7133 [0.7103, 0.7205] | 0 |
| Training POD | 128 | 0.011889% | 0.02356% | 0 | 173.39 | median | strip/1024/160 | 112.26 | 0.6474 [0.6330, 0.6533] | 0 |
| Training POD | 128 | 0.011889% | 0.02356% | 0 | 173.39 | worst | strip/1024/160 | 112.26 | 0.6474 [0.6335, 0.6532] | 0 |
| Training POD | 128 | 0.011889% | 0.02356% | 0 | 173.39 | joint | strip/1024/160 | 112.26 | 0.6474 [0.6445, 0.6533] | 0 |

## Verification and limits

| Attempt | Job | GPU | Seconds | Commit | Scores | Worst gap | Swap | Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| floor | 8471807 | NVIDIA A100 80GB PCIe | 409 | 9aed8e950962 | 7056 | 1.61e-17 | 1.65 | 0.011 |
| match | 8471806 | NVIDIA A100 80GB PCIe | 647 | 9aed8e950962 | 54432 | 1.78e-15 | 1.64 | 0.00722 |
| original | 8471524 | NVIDIA A100 80GB PCIe | 224 | 950635df0e48 | 11424 | 5.55e-16 | 0.00463 | 3.97e-05 |
| originalx2 | 8471585 | NVIDIA A100 80GB PCIe | 205 | 0fea2b4c1d8c | 11424 | 5.55e-16 | 0.00463 | 3.97e-05 |
| refit | 8471525 | NVIDIA A100 80GB PCIe | 224 | 32317258484c | 8064 | 5.55e-16 | 0.00463 | 3.97e-05 |
| refitx2 | 8471586 | NVIDIA A100 80GB PCIe | 218 | 0fea2b4c1d8c | 8064 | 4.44e-16 | 0.00463 | 3.97e-05 |

The largest independent score discrepancy was 1.78e-15. Swapping cases changed a score by at least 0.00463 in every control, and shifting the trajectory by a frame changed one by at least 3.97e-05. The largest squared-error decomposition gap was 5.11e-15. Reference and classical audit archives regenerated byte for byte against v3. All 2,448 timed classical trajectories reproduced their original frame scores. The published slopes, both matching searches and bootstrap winner counts were independently recomputed.

Tufts jobs 8471807, 8471806, 8471524, 8471585, 8471525, 8471586 used 0.5353 GPU-hours with 13 hours reserved. Independent reconstruction checked 100,464 scores. Swapped cases and shifted times each exceeded 1e-06 discrepancy. Logs confirm `jax_backend=gpu`, double precision and highest matmul precision. Transfer hashes, terminal accounting and removal records are in [runs](runs). The [fitted JSON](checks/fits.json) retains the original and new comparisons, bootstrap winner counts and full configuration.

The experiment cannot isolate a single training loss term. It does not establish stability on longer horizons, other training seeds or flows without strip symmetry.

## Glossary

- **Trial space, training POD and principal cosines.** The trial space contains every velocity field the bank can represent at a fixed alignment. Proper orthogonal decomposition orders directions by how much training data variation they capture. Principal cosines measure alignment between spaces. A smallest cosine close to unity means even their least aligned directions are close.

- **Bank, width, projection and drift.** The bank is an ordered list of velocity fields. Width counts fields used. Projection gives the closest representable reference at fixed translation. Drift measures how far the computed coefficients move from that best fit. Tail share isolates drift in the added columns. Power measures the nonlinear contribution to the rate of change of kinetic energy.

- **SiLU, GAL, LSPG, tests.** SiLU is the neural activation. Galerkin projects the equation onto trial directions. Least-squares Petrov–Galerkin minimizes the norm of the tested residual. Tests are Fourier directions used to measure equation errors. Production and tight refer to stopping tolerances.

- **Gram, mass, Jacobian.** These matrices measure column overlaps, the tested time derivative and the derivative of the midpoint equations. A large condition number indicates sensitivity to small errors. Quadrature samples products to form the reduced equations.

- **Features, coverage, compressed rows and tensor.** A feature is a function produced by the frozen network. Coverage is the fraction of a column’s squared norm represented by the tests. Test counts include both parities, although symmetry removes the even velocity equations. Compressed rows retain selected directions of the tested equations. The tensor tabulates pairwise interactions between columns.

- **Cases, production, audit, preferred.** A case fixes the shifts, disturbance and viscosity. Production uses the original timing tolerance. Tight and audit solves successively reduce that tolerance. Preferred marks banks meeting the development trend and improvement criteria. The geometric mean combines the median errors of their width and solver panels.

- **First and peak drift, restart and power.** First drift is measured at the first evolved frame. Peak drift is the largest over all evolved frames. Restart drift measures peak error in coefficients when each interval starts at the best projection. Power is the absolute contraction of the nonlinear term with the state, evaluated at projected snapshots.

- **Change, distance, solver and status.** These compare median errors, trajectories under time refinement, and trajectories under tighter solver tolerance. Status records whether each comparison was small enough. Time and solver controls deliberately stress these checks.

- **Project, evolve and decode.** These stages extract coefficients from the input, advance the reduced equations and return all grid velocities to host memory. An outlier is a case unusually large relative to its configuration’s median.

- **Floor, slope and interval.** The floor estimates remaining error after time refinement. Slope estimates the power of width in the error. Intervals span the central bootstrap estimates from resampling whole cases.

- **PS, FD, strip, match.** A pseudospectral solver uses Fourier modes. Finite differences use neighboring grid values. The strip is the repeating part of the square. A median or worst match must meet the corresponding error threshold. Joint requires both. The winner is the cheapest match. Ratios divide classical time by model time in milliseconds. Unmatched counts draws with no eligible winner.

- **Dense and sparse windows, winner notation.** Dense uses every evolved frame and sparse uses every fourth frame from the same timed output. A winner label lists the method, grid side and step count. A strip label denotes the periodic spectral solver on the repeating subdomain. Unprefixed PS uses the full square.

- **Attempt, job, commit, gap, swap and shift.** An attempt runs as a scheduler job from a specific code revision. Gap is the largest disagreement in independent scoring. Swap and shift are the smallest discrepancies among deliberately mismatched cases and times.
