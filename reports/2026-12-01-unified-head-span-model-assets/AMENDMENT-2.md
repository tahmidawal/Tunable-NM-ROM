# Amendment 2 — 2026-12-01, after the independent Codex code review (`reviews/codex-code-review-1.md`)

The review found the solver mathematics sound and found gaps in qualification and timing. All
are fixed before any held-out run; none changes the success bar, a knob grid or a cohort.

| Finding | Fix |
|---|---|
| Timing ratios paired arms with baselines from other jobs/GPUs | every arm is paired with the head/span arms of its own job |
| `meets_S1_S4` ignored reference/initial-fit gates, the comparator's gates, repeat identity | S4 now requires all of them |
| Missing identity pairs were skipped and passed vacuously | missing pairs are recorded as `null` and fail the control |
| Partial cohorts could be summarised | a cohort counts only with every registered case in complete jobs |
| NS clock excluded coefficient reconstruction and B's initial basis | clock covers setup, every solve and every reconstruction |
| NS had no GPU warm-up before timed rollouts | 0.3 s matmul burn before each rollout (Burgers already had one) |
| Burgers B finite-difference gate passed on an empty list | B is checked at 3 steps with its own (recomputed, subspace-verified) basis; an empty list fails |
| NS FD check covered 3 steps (B: 1) | every step, each with that step's basis |
| FD error normalised by the augmented action (penalty can hide physical errors) | FD compared on PDE rows only |
| Secondary-tolerance solve's stationarity unchecked | recorded and required on held-out (`loose`/`tighter_all_steps_stationary`) |
| Burgers B common start overwritten | fixed (no such arm was registered) |

**Consequences for runs.** The first NS development runs (jobs 7783913–7783924) are kept under
`runs/_superseded/` and rerun with the fixed driver, because their time measurement changed.
The Burgers development jobs (7785185–7785276) were already running on the pre-fix driver; their
errors, identities and in-job timing pairs are unaffected, but their FD check covers 2 states for
non-B arms and none for B, and secondary-tolerance stationarity is not recorded. They are used for
development only; the held-out runs use the fixed driver. The Burgers refinement bound
$\min(10^{-6},0.01e)$ is inherited unchanged from the parent lane (review item 11, noted, not changed).
