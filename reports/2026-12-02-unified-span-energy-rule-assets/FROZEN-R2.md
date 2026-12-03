# Round-2 unified model — FROZEN 2026-12-02 before any round-2 held-out run

**Model (both problems, no per-problem knob):** the span of the full ordered bank (NS R'=64, Burgers
R'=512), tested against the first M_rule smooth tests, M_rule = smallest multiple of 4 at which every
bank function has >= 98% of its energy in the tests (bank-only rule; NS 35432, Burgers 28308). NS: the
unweighted residual, compressed once offline with importance weights (bank training spread) at
relative tolerance 1e-6 (279 rows), compiled LM. Burgers: dense driver at M_rule, LM with the
round-off acceptance of Amendment 4. All other numerics as round 1.

**Comparators (unchanged, as the paper uses them):** NS head (k=8) at 584 tests, compiled LM;
Burgers span at 8192 tests.

**Held-out cohorts (fresh, never used anywhere in the repository, checked 2026-12-02):**
NS seed 2026120201, 32 cases; Burgers seed 2026120202, 8 cases (the earlier Burgers held-out seed 2026111902 is not reused).
Both drivers assert that no fresh case coincides with a development, earlier held-out or training case.

**Verdict:** `analysis/r2_verdict.py` (committed now) applies criteria.json unchanged: S1 median paired
error ratio <= 1.10, S2 worst-case error ratio <= 1.10, S3 median paired time ratio <= 1.5, S4 all
gates (both solver tolerances stationary, refinement gap, FD Jacobian action, compiled run
stationary, reference refinement, initial fit), on both problems.

**Development status at freezing:** NS 1.039 / 1.131 / 1.32 / 32 of 32; Burgers 1.000 / 1.000 / 1.30 /
6 of 6. The NS worst-case criterion is NOT met on development; the held-out run is the user's
explicit decision (2026-12-02: "do 1 and 2"). Round-2 exploration ("option 2") continues on
development cases only; any model that changes after this file needs a new, unused cohort.
