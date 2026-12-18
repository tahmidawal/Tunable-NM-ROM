# Coordinator audits of the NS 3D v2 (harder family) lane

Independent read-only checks run by the coordinating Claude Code session (subagents) while the Codex lane ran, 2026-12-18.
The Codex agent did not see these until the follow-up resume (`final-v2b-conv-ns3d.md`).

## Audit 1 — fairness and cleanup (at fe820bdd01, ~01:45)
Verdict: no fairness problem; three attention items.
- Menu (450 output-time / 255 dense candidates), matching rule and held-out seed 2026121703 registered at b647c206d2
  (21:48); A1 (FD-CG) at e3711ab182 (21:50); both before the first job and long before held-out jobs (01:42).
- Held-out jobs submitted alongside dev_1 but read nothing from it; model = archived seed-0 heads, no refit.
- fe820bdd01 changed validation only (RK4 keys vs `r*` head keys). Its `analyze.py` part restored RK4 candidates
  to the eligible menu (fairness-favouring). Attention: labelled "implementation note", not a numbered amendment.
- replay_1 + 127 GB tmp removed with receipt. Attention: job ids of new runs uncommitted at the time.
- Attention: "3.45–12.31×" is the worst-case-matched published range; median-matched is 2.26–8.84× (repeat 2.22–6.64×).
- dev_1 and pair64_1 shared node pax010.

## Audit 2 — post-data amendments (at f446466cd6, ~03:00)
Verdict: held-out comparison clean; one bug.
- A2 (finer 384³ reference, loosened LM band 1024·eps → 1e-7 for `fine_*` only, extra CN/AB2 fit) numbered, dated,
  labelled post-data; touches development questions only. plan.json, menu, matching, seed, model hashes unchanged.
- Trigger: dev reference tail check 4.6e-5 > 1e-5; original tight LM solves stalled (Q3/Q4 n=0).
- BUG in uncommitted `v2/analyze.py:185`: loop variable `finer` shadowed the `finer` flag, wiping Q1/Q5 from the
  working-tree `dev.json`. Codex fixed it before committing (5f7136beb8, loop var `next_level`); coordinator confirmed
  committed Q1/Q5 equal the c53a6c8c3c originals, plus the new `q1.sensitivity`.

## Audit 3 — final verification (at 4b316bde6c, ~06:10)
Verdict: numbers verified; two documentation items (fixed at 7fc3558913).
- Own matching implementation from DESIGN-v2.md (scripts in `verify-ns3d/`): all 96 ratios match `v2/MATCHES.md`
  to three decimals; five bootstrap intervals reproduced exactly at seed 20261211.
- Matching code unchanged since fe820bdd01 (the commit the held-out jobs ran). A3 concerns the development Q5 fit only.
- Finer reference cannot flip any matched winner (closest margin 6.2δ, δ = reference change).
- `finalize.sh --check` passes; cluster namespace emptied; all seven logs `jax_backend=gpu`; 13.557 GPU-h.
- Fixed in the follow-up: A1 dated, implementation note → A1b, pax010 co-tenancy disclosed, median-matched E1 range quoted.
