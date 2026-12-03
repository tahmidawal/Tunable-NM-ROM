# Amendment 4 — 2026-12-02, Burgers LM round-off acceptance (before any round-2 held-out run)

Round-1 held-out and one round-2 development case (span at M_rule, case 1) failed only the strict
second-tolerance (1e-8) stationarity gate, with trajectories agreeing to round-off. The NS solver has
a round-off acceptance rule (accept a tiny step that does not raise the objective by more than
1024 eps, halves the stationarity, once stationarity <= 1e-5); the Burgers solver did not. From now on
every Burgers arm uses that same rule; thresholds unchanged. The tighter solve's termination counts,
maximum stationarity and failing steps are now recorded. All Burgers arms used for round-2 decisions
are rerun with it.
