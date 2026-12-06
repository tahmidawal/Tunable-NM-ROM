# Unified-model lanes, consolidated (2026-12-05)

Branch `exp/2026-12-05-unified-consolidated` holds the four unified-model lanes, which form one chain
(each branched from the previous one, no divergent commits), so the consolidation is a fast-forward:

| Lane | Head | Question | Report on main |
|---|---|---|---|
| `exp/2026-12-01-unified-head-span` | 19bb3d265 | one model $a=h(z)+E\beta$ with one knob | `reports/2026-12-01-unified-head-span-model.md` |
| `exp/2026-12-02-unified-span-tests` | f58e06668 | span with a bank-energy test count | `reports/2026-12-02-unified-span-energy-rule.md` |
| `exp/2026-12-03-unified-confirm` | 9f00b1485 | seven confirmation checks | `reports/2026-12-03-unified-model-confirmation.md` |
| `exp/2026-12-04-unified-hard-wide-tests` | f28585668 | harder NS family: wider tests and diagnostics | `reports/2026-12-04-harder-ns-wide-tests.md` |

Base: `exp/2026-11-23-jcp-consolidated` (e34631ed1), which descends from the fork point
`exp/2026-10-20-jcp-consolidated` (93f399faa). Merged at the user's request (2026-12-05). The JCP paper
reads these results through the aggregates of the four reports, not through this branch.
