# Fixes to send to the NS3D Codex lane on resume (found by audits 2026-12-18)

1. RESOLVED by Codex at 5f7136beb8 (loop var renamed next_level; committed dev.json Q1/Q5 equal c53a6c8c3c, plus q1.sensitivity). Was: BUG (confirmed): `v2/analyze.py:185` reuses `finer` as a loop variable (`for level,finer in [...]`), shadowing the
   `finer=r["kind"]=="fine"` flag from line 171. After the loop `finer=="check"` (truthy), so lines 206/220 skip Q5 and
   set q1={} for dev_1. The working-tree `v2/checks/dev.json` has lost Q1 and Q5 (966 lines). Rename the loop variable,
   re-run `analyze.py dev_1`, and confirm Q1/Q5 match the committed copy at c53a6c8c3c before committing dev.json.
   Also confirm the "sensitivity" (80–320-step) fit is now produced.
2. Label the RK4-key validation fix (fe820bdd01, "Implementation note after the published replay ...") as a numbered,
   dated amendment in DESIGN-v2.md (renumber as needed so A-numbers stay chronological, or call it A1b), stating that no
   rule changed.
3. Commit the job ids / submit logs for dev_1, pair64_1, pair96_1, pair128_1, fine_1, verify_1.
4. In REPORT.md, say which statistic every headline speedup range refers to. Published E1 output-time ranges:
   worst-case-matched 3.45–12.31× (replay 3.05–9.69×), median-matched 2.26–8.84× (replay 2.22–6.64×).
5. Report A2's loosened-LM-band Q3/Q4 results as sensitivity only, next to the original empty Q3/Q4 (n=0, LM stalled).
6. dev_1 and pair64_1 shared node pax010 — check drift/interference in the held-out timings and report it.
