"""Knob-selection rule, fixed on development cases and committed BEFORE any held-out run.

Rule (registered 2026-12-01 after all development runs, before held-out):
1. A setting qualifies on a problem if its development row meets S1-S4 against that problem's
   better variant (same-job pairs, all gates) -- `meets_S1_S4` in analysis/aggregates.json.
2. Per family and problem, choose the qualifying setting with the smallest development median
   error ratio; settings within 0.01 of that minimum are tied and the tie is broken by the
   smaller median time ratio, then by the larger knob (closer to the head limit; for C the
   smaller width).
3. A family is eligible only if it has a qualifying setting on BOTH problems. The primary family
   is the eligible family with the smallest max-over-problems median ratio, ties (0.01) broken
   by the smaller sum of median time ratios. Every eligible family is run on held-out.
4. Interior check (reported, not a selection): the same rule with the head and span endpoints of
   every family excluded (A/Aw mu in {0, 1e8}, B tau in {0, 2}, C R' in {0, R}). If no family has
   an interior qualifying setting on both problems, a "unified" pass on held-out can only be the
   per-problem choice of head or span under another name, and the report must say so.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
agg = json.loads((HERE / 'analysis/aggregates.json').read_text())
ENDPOINTS = {'A': {0, 1e8}, 'Aw': {0, 1e8}, 'B': {0, 2}, 'C': {0, 64, 512}}


def choose(rows, family, interior):
    q = [(t, r) for t, r in rows.items() if r['arm']['method'] == family and r['arm'].get('init') == 'consistent'
         and r['meets_S1_S4'] and not (interior and r['arm']['knob'] in ENDPOINTS[family])]
    if not q:
        return None
    best = min(r['median_ratio_to_better'] for _, r in q)
    tied = [(t, r) for t, r in q if r['median_ratio_to_better'] <= best + 0.01]
    sign = -1 if family != 'C' else 1
    t, r = min(tied, key=lambda x: (x[1]['median_time_ratio_to_better'], sign * x[1]['arm']['knob']))
    return dict(tag=t, knob=r['arm']['knob'], median_ratio=r['median_ratio_to_better'],
                worst_ratio=r['worst_ratio_to_better'], time_ratio=r['median_time_ratio_to_better'])


out = {'rule': __doc__, 'source': 'analysis/aggregates.json', 'selection': {}, 'interior': {}}
for interior, key in ((False, 'selection'), (True, 'interior')):
    for fam in ('A', 'Aw', 'B', 'C'):
        out[key][fam] = {p: choose(agg[f'{p}_dev']['rows'], fam, interior) for p in ('ns', 'burgers')}
    elig = {f: v for f, v in out[key].items() if all(v.values())}
    out[key + '_eligible'] = sorted(elig)
    if elig:
        out[key + '_primary'] = min(elig, key=lambda f: (round(max(v['median_ratio'] for v in elig[f].values()), 2),
                                                         sum(v['time_ratio'] for v in elig[f].values())))
(HERE / 'configs/knob-selection.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps({k: v for k, v in out.items() if k != 'rule'}, indent=1))
