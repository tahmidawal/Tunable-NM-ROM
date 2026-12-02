# Unified model, round 2 — 2026-12-02 (development only until a held-out run is registered)

User instruction (2026-12-02): keep pushing until one model works on both problems at the level of the
better fixed variant. Guard rules kept from round 1: all iteration on development cases; every attempt
retained; held-out once at the end with the selection rule committed first; same success bar
(`configs/criteria.json`); sealed cohorts untouched.

Why not a bigger Burgers head: the round-5 head-refit campaign (`worktrees/2026-10-18-jcp-qualify/
experiments/separable-decoder/HFIT.md`) already swept K 8–128, widths to 2048, depth, regularisation
and 8x data; the best head's fresh-state best fit stays 6–10x the span floor (t=0 worse). So round 2
tries to make the **span** work on Navier–Stokes instead (the span is already the paper's knob R').

Step S1 (diagnostic): the NS span's drift is along directions the 584 smooth tests barely see. Sweep
M = 584, 2336, 9344, 37376 and the full dealiased space 159012 (= the complete spectral residual),
recording test energy captured per bank function, visibility, span/head error and time, and the span's
projection floor, on 8 development cases. Promotion: a span setting whose dev median error is within
1.10x of the head is carried to the full 32-case development sweep.
