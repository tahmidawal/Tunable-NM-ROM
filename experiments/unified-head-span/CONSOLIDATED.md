# Unified-model lanes, consolidated (2026-12-05; dense-bank lane added 2026-12-06)

Branch `exp/2026-12-05-unified-consolidated` holds the four unified-model lanes, which form one chain
(each branched from the previous one, no divergent commits), so the consolidation is a fast-forward:

| Lane | Head | Question | Report on main |
|---|---|---|---|
| `exp/2026-12-01-unified-head-span` | 19bb3d265 | one model $a=h(z)+E\beta$ with one knob | `reports/2026-12-01-unified-head-span-model.md` |
| `exp/2026-12-02-unified-span-tests` | f58e06668 | span with a bank-energy test count | `reports/2026-12-02-unified-span-energy-rule.md` |
| `exp/2026-12-03-unified-confirm` | 9f00b1485 | seven confirmation checks | `reports/2026-12-03-unified-model-confirmation.md` |
| `exp/2026-12-04-unified-hard-wide-tests` | f28585668 | harder NS family: wider tests and diagnostics | `reports/2026-12-04-harder-ns-wide-tests.md` |
| `exp/2026-12-05-hard-dense-bank` | (this branch's history) | harder NS: states between output times, 21-frame bank, held-out; matched-solver speedup at all times | `reports/2026-12-05-harder-ns-dense-bank.md`, `reports/2026-12-06-harder-ns-alltimes-speedup.md` |
| `exp/2026-12-06-hard-heldout-alltimes` | 4559fd954 | E1: held-out matched-solver speedup at the output times and every 0.01 (Codex agent) | `reports/2026-12-06-harder-ns-heldout-alltimes-speedup.md` |
| `exp/2026-12-06-hard-dense-head` | 55c4fd179 | E2: head trained on the 21-frame bank (Codex agent) | `reports/2026-12-06-harder-ns-dense-head.md` |
| `exp/2026-12-06-ns-cost-heldout` | 1e8c66397 | E3: held-out complete-query cost with the corrected fit (Codex agent) | `reports/2026-12-06-ns-cost-heldout.md` |

Base: `exp/2026-11-23-jcp-consolidated` (e34631ed1), which descends from the fork point
`exp/2026-10-20-jcp-consolidated` (93f399faa). Merged at the user's request (2026-12-05). The JCP paper
reads these results through the aggregates of the four reports, not through this branch.

The dense-bank lane (`exp/2026-12-05-hard-dense-bank`) was branched from this branch and fast-forwarded into it on 2026-12-06
at the user's request ("finish the rest"). Its saved 21-frame bank is git-ignored and tracked in `BANK-MANIFEST.json`.

The three 2026-12-06 lanes were merged (true merges, 2026-12-07, at the user's request). Their shared operational
scripts (`cluster/pull.sh`, `cluster/submit.sh`, `sync_github.sh`) had lane-specific namespaces and checks; the merge
keeps the generic versions of this branch, and each lane's variant remains in its own history. `.gitignore` keeps the
union of all lanes' rules.
