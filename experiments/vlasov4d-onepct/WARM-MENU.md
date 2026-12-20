# Nonlinear solver and development menus

All rows come from checked archived data. The training and development sweeps precede the sealed test runs. Blank selections mean that the tested menu has no passing configuration for this service.

## Architecture and node sensitivity


| Run | Job | Dimensions | Rule | Data + fit s | Search s | Largest-width floor | Width | Floor | Sites | Dev worst | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sFit1 | 8493449 | 2 | Tensor | 11.3 | 21.73 | 0.041844% | 6 | 0.7901% | 576 | 0.91044% | selected |
| sFit1 | 8493449 | 2 | Sparse | 11.3 | 21.73 | 0.041844% | 6 | 0.7901% | 65,536 | 0.93278% | selected |
| sFit2 | 8493450 | 4 | Tensor | 12.27 | 36.55 | 0.077046% | 6 | 0.54821% | 65,536 | 0.86964% | selected |
| sFit2 | 8493450 | 4 | Sparse | 12.27 | 36.55 | 0.077046% | 6 | 0.54821% | 65,536 | 0.90885% | selected |
| sFit3 | 8493451 | 6 | Tensor | 50.57 | 72.94 | 1.1949% | 16 | 1.1949% | 12,230,590,464 | 1.1951% | failed |
| sFit3 | 8493451 | 6 | Sparse | 50.57 | 72.94 | 1.1949% | 12 | 1.195% | 4,194,304 | 1.1966% | failed |
| sWide3 | 8493481 | 6 | Tensor | 52.53 | 96.56 | 0.76155% | 8 | 0.77526% | 16,777,216 | 0.83128% | selected |
| sWide3 | 8493481 | 6 | Sparse | 52.53 | 96.56 | 0.76155% | 8 | 0.77526% | 1,048,576 | 0.83587% | selected |
| sDeep3 | 8493482 | 6 | Tensor | 53.08 | 110.8 | 0.3382% | 6 | 0.81896% | 16,777,216 | 0.85155% | superseded |
| sDeep3 | 8493482 | 6 | Sparse | 53.08 | 110.8 | 0.3382% | 6 | 0.81896% | 262,144 | 0.96785% | superseded |

Data generation, fit and search were shared across the rules in each row pair. The floor is the best possible projection within the learned basis at that width. The following rows give the best development error at each quadrature budget over the width menu. Width selection is lexicographic, first width then count.

### sFit1


| Rule | Side or visits | Sites | Best width | Best worst error | First passing width |
|---|---|---|---|---|---|
| Tensor | 6 | 36 | 2 | 44.622% | — |
| Tensor | 8 | 64 | 2 | 108.99% | — |
| Tensor | 10 | 100 | 4 | 21.467% | — |
| Tensor | 12 | 144 | 2 | 57.91% | — |
| Tensor | 14 | 196 | 4 | 193.86% | — |
| Tensor | 16 | 256 | 6 | 139.48% | — |
| Tensor | 18 | 324 | 2 | 37.896% | — |
| Tensor | 20 | 400 | 4 | 17.195% | — |
| Tensor | 24 | 576 | 8 | 0.79461% | 6 |
| Tensor | 28 | 784 | 18 | 0.042784% | 6 |
| Tensor | 32 | 1,024 | 18 | 0.042298% | 6 |
| Tensor | 36 | 1,296 | 18 | 0.042298% | 6 |
| Tensor | 40 | 1,600 | 18 | 0.042298% | 6 |
| Tensor | 48 | 2,304 | 18 | 0.042298% | 6 |
| Sparse | 1024 | 1,024 | 2 | 62.145% | — |
| Sparse | 4096 | 4,096 | 4 | 5.1395% | — |
| Sparse | 16384 | 16,384 | 10 | 0.78375% | 8 |
| Sparse | 65536 | 65,536 | 12 | 0.16368% | 6 |
| Sparse | 262144 | 262,144 | 18 | 0.076822% | 6 |
| Sparse | 1048576 | 1,048,576 | 20 | 0.046728% | 6 |
| Sparse | 4194304 | 4,194,304 | 18 | 0.042304% | 6 |

### sFit2


| Rule | Side or visits | Sites | Best width | Best worst error | First passing width |
|---|---|---|---|---|---|
| Tensor | 6 | 1,296 | 2 | 42.143% | — |
| Tensor | 8 | 4,096 | 2 | 182.64% | — |
| Tensor | 10 | 10,000 | 6 | 106% | — |
| Tensor | 12 | 20,736 | 2 | 24.1% | — |
| Tensor | 14 | 38,416 | 4 | 7.3068% | — |
| Tensor | 16 | 65,536 | 8 | 0.68735% | 6 |
| Tensor | 18 | 104,976 | 14 | 0.10381% | 6 |
| Tensor | 20 | 160,000 | 14 | 0.077494% | 6 |
| Tensor | 24 | 331,776 | 22 | 0.077205% | 6 |
| Tensor | 28 | 614,656 | 22 | 0.077202% | 6 |
| Tensor | 32 | 1,048,576 | 22 | 0.077202% | 6 |
| Tensor | 36 | 1,679,616 | 22 | 0.077202% | 6 |
| Tensor | 40 | 2,560,000 | 22 | 0.077202% | 6 |
| Tensor | 48 | 5,308,416 | 22 | 0.077202% | 6 |
| Sparse | 1024 | 1,024 | 2 | 42.537% | — |
| Sparse | 4096 | 4,096 | 4 | 17.332% | — |
| Sparse | 16384 | 16,384 | 4 | 3.7425% | — |
| Sparse | 65536 | 65,536 | 8 | 0.67177% | 6 |
| Sparse | 262144 | 262,144 | 10 | 0.41726% | 6 |
| Sparse | 1048576 | 1,048,576 | 12 | 0.11382% | 6 |
| Sparse | 4194304 | 4,194,304 | 14 | 0.080172% | 6 |

### sFit3


| Rule | Side or visits | Sites | Best width | Best worst error | First passing width |
|---|---|---|---|---|---|
| Tensor | 6 | 46,656 | 2 | 25.021% | — |
| Tensor | 8 | 262,144 | 2 | 175.53% | — |
| Tensor | 10 | 1,000,000 | 2 | 40.304% | — |
| Tensor | 12 | 2,985,984 | 4 | 21.305% | — |
| Tensor | 14 | 7,529,536 | 4 | 3.2272% | — |
| Tensor | 16 | 16,777,216 | 14 | 1.222% | — |
| Tensor | 18 | 34,012,224 | 16 | 1.1954% | — |
| Tensor | 20 | 64,000,000 | 16 | 1.1951% | — |
| Tensor | 24 | 191,102,976 | 16 | 1.1951% | — |
| Tensor | 28 | 481,890,304 | 16 | 1.1951% | — |
| Tensor | 32 | 1,073,741,824 | 16 | 1.1951% | — |
| Tensor | 36 | 2,176,782,336 | 16 | 1.1951% | — |
| Tensor | 40 | 4,096,000,000 | 16 | 1.1951% | — |
| Tensor | 48 | 12,230,590,464 | 16 | 1.1951% | — |
| Sparse | 1024 | 1,024 | 4 | 58.052% | — |
| Sparse | 4096 | 4,096 | 4 | 15.349% | — |
| Sparse | 16384 | 16,384 | 4 | 4.4474% | — |
| Sparse | 65536 | 65,536 | 4 | 2.0028% | — |
| Sparse | 262144 | 262,144 | 10 | 1.4773% | — |
| Sparse | 1048576 | 1,048,576 | 10 | 1.2265% | — |
| Sparse | 4194304 | 4,194,304 | 12 | 1.1966% | — |

### sWide3


| Rule | Side or visits | Sites | Best width | Best worst error | First passing width |
|---|---|---|---|---|---|
| Tensor | 6 | 46,656 | 2 | 26.555% | — |
| Tensor | 8 | 262,144 | 2 | 181.68% | — |
| Tensor | 10 | 1,000,000 | 2 | 40.292% | — |
| Tensor | 12 | 2,985,984 | 4 | 20.873% | — |
| Tensor | 14 | 7,529,536 | 4 | 3.1374% | — |
| Tensor | 16 | 16,777,216 | 10 | 0.8109% | 8 |
| Tensor | 18 | 34,012,224 | 18 | 0.76215% | 8 |
| Tensor | 20 | 64,000,000 | 20 | 0.76157% | 8 |
| Tensor | 24 | 191,102,976 | 20 | 0.76157% | 8 |
| Tensor | 28 | 481,890,304 | 20 | 0.76157% | 8 |
| Tensor | 32 | 1,073,741,824 | 20 | 0.76157% | 8 |
| Tensor | 36 | 2,176,782,336 | 20 | 0.76157% | 8 |
| Tensor | 40 | 4,096,000,000 | 20 | 0.76157% | 8 |
| Tensor | 48 | 12,230,590,464 | 20 | 0.76157% | 8 |
| Sparse | 1024 | 1,024 | 4 | 57.744% | — |
| Sparse | 4096 | 4,096 | 4 | 15.882% | — |
| Sparse | 16384 | 16,384 | 4 | 4.6623% | — |
| Sparse | 65536 | 65,536 | 6 | 1.9518% | — |
| Sparse | 262144 | 262,144 | 10 | 1.1553% | — |
| Sparse | 1048576 | 1,048,576 | 10 | 0.81064% | 8 |
| Sparse | 4194304 | 4,194,304 | 12 | 0.76418% | 8 |

### sDeep3


| Rule | Side or visits | Sites | Best width | Best worst error | First passing width |
|---|---|---|---|---|---|
| Tensor | 6 | 46,656 | 2 | 26.642% | — |
| Tensor | 8 | 262,144 | 2 | 182.36% | — |
| Tensor | 10 | 1,000,000 | 2 | 40.476% | — |
| Tensor | 12 | 2,985,984 | 4 | 20.899% | — |
| Tensor | 14 | 7,529,536 | 4 | 3.1505% | — |
| Tensor | 16 | 16,777,216 | 10 | 0.43635% | 6 |
| Tensor | 18 | 34,012,224 | 14 | 0.33965% | 6 |
| Tensor | 20 | 64,000,000 | 18 | 0.33828% | 6 |
| Tensor | 24 | 191,102,976 | 24 | 0.33823% | 6 |
| Tensor | 28 | 481,890,304 | 24 | 0.33823% | 6 |
| Tensor | 32 | 1,073,741,824 | 24 | 0.33823% | 6 |
| Tensor | 36 | 2,176,782,336 | 24 | 0.33823% | 6 |
| Tensor | 40 | 4,096,000,000 | 24 | 0.33823% | 6 |
| Tensor | 48 | 12,230,590,464 | 24 | 0.33823% | 6 |
| Sparse | 1024 | 1,024 | 6 | 56.894% | — |
| Sparse | 4096 | 4,096 | 4 | 15.924% | — |
| Sparse | 16384 | 16,384 | 4 | 4.6351% | — |
| Sparse | 65536 | 65,536 | 6 | 1.9255% | — |
| Sparse | 262144 | 262,144 | 10 | 0.92739% | 6 |
| Sparse | 1048576 | 1,048,576 | 10 | 0.43924% | 6 |
| Sparse | 4194304 | 4,194,304 | 12 | 0.34363% | 6 |

## Sealed test comparisons

The key gives the method, position side, velocity side and steps. The linear method stores only driven spatial modes. Zero sides denote dimensions without a state mesh. Each method gets the same applicable step and grid choices. The main report defines eligibility, stage clocks and intervals.

## Glossary

Final ends at the last coefficient vector or source state. Dense includes all requested output fields. Init, Step and Output are component medians in milliseconds. Slow counts repetitions over three times the case median. Full uses the full distribution as denominator. Misses count cases above threshold.
Scope is all source grids, native only, coarse only, or the smallest passing coarse source with ties broken by time. A transfer source exceeds the requested side in at least one coordinate. Invalid draws count bootstrap samples without a match. See the [report](REPORT.md) for method names.
