# Cylinder trained leaves

Final retained results; missing checks are explicit.

No learned-leaf win.
At Re100, trained/native evolved count is 1.1086 and warm time is 1.846 times native.

Incompressible tree DG velocity–pressure projection, Brinkman cylinder, tree sparse pressure solves. Donors Re90/110, validation Re80; 16 learned plus 8–14 constraint coordinates replace polynomial coefficients. Learned wake shares: 61.5/61.4% at Re100/95; full-state shares 20.4/19.9%.

Each A100 panel retains one cold and three fresh warm full-startup solves. Errors are drag/lift/frequency/pressure percentages. Re95 uses a numerical reference with observed order/step sensitivity 0.459%. Q means complete qualification; † fails force/cycle screens.

| Re | Method | Mean evolved | Errors % | Cold/median-warm s/unit | Q |
|---|---|---:|---|---|---|
| 100 | Trained | 31,407 | 0.303/0.258/0.254/0.864 | 174.57/163.45 | yes |
| 100 | POD | 31,542 | 0.303/0.288/0.307/0.861 | 239.01/231.22 | yes |
| 100 | Bubble | 32,277 | 0.298/0.0895/0.104/0.824 | 213.10/203.46 | no |
| 100 | Polynomial-common | 45,580 | 0.35/0.626/0.214/0.904 | 225.31/214.82 | no |
| 100 | Polynomial-native | 28,331 | 0.345/0.411/0.176/0.995 | 95.25/88.54 | yes |
| 95 | Trained | 30,624 | 0.0582/0.723/0.0216/0.102 | 217.30/205.32 | no |
| 95 | POD | 30,850 | 0.0633/0.805/0.00409/0.103 | 251.54/234.87 | no |
| 95 | Bubble | 31,619 | 0.0401/0.404/0.0514/0.0838 | 231.30/210.74 | no |
| 95 | Polynomial-common† | 44,700 | 0.0976/1.04/0.0138/0.143 | 219.56/211.24 | no |
| 95 | Polynomial-native† | 27,962 | 0.128/1.06/0.0206/0.437 | 82.38/74.65 | no |

Citations below use different hardware/protocols; counts retain their source definitions. No equal-accuracy tree-over-classical win is established.

| Cited method | Reported count | Errors (% unless marked absolute) | s/unit |
|---|---|---|---:|
| Weakly-compressible tree, A100 | 61,278 | 0.23/0.57/0.03/0.39 | 156 |
| Basilisk, one CPU core | 40,372 | 0.92/2.65/0.41/0.67 | 399 |
| Body-fitted FE | — | 0.01/0.04/0/0.01 | unpaired |
| Earlier global POD | 48, includes pressure | D 0.02%, L 0.007 absolute, St 0.06%, pressure unreported | 2.77 |
| Earlier neural bank | 48, includes pressure | D 1.02%, L 0.001 absolute, St 0.20%, pressure unreported | 2.82 |

The cited FE 381 normalization is invalid; audited warm timing is 6472 s/unit at re105, 16 CPU threads, separately from accuracy. Global ROM timings omit startup/reconstruction; their fitting includes Re100.

ROM accuracy is Re95 development; timing is re105; their formal ranking remains unresolved.

Verification: independent state replay, constraint/padding audits, and Re100 trained/POD/native half-step and tight-CG checks pass. Re95 trained half-step passes. POD half-step, Re95 CG/control checks, much of the frozen ladder, and immersed-geometry convergence remain incomplete.

Conservative charge: 70.0594/70 GPU-hours; 214 s over budget (my unchecked Slurm grace assumption). Unattempted Re95 settings: 37/44. Target commits: `e78fd67c1`, `d272680ff`.

Full evidence: [REPORT.md](REPORT.md), [SUMMARY.md](SUMMARY.md).

Glossary: Re—Reynolds number; DG—integrated face-coupled equations; projection—pressure correction enforcing divergence constraints; Brinkman—solid friction; POD—fitted linear modes; bubble—untrained field control; native—direct polynomial coefficients; CG—iterative pressure solve; St—normalized shedding frequency; FE—finite elements; ROM—reduced model; evolved—active velocity coordinates; cold/warm—first/fresh repeated solve; unpaired—cost and accuracy from different workloads.
