"""Stage 0 tables: leaf.npz + eval0.json (job_eval0.py) -> out/stage0.json -> STAGE0.md. Every number in the tables comes from here.

  python report0.py --src <dir with leaf.npz, eval0.json> [--data <data.json>] [--train <train_*.json> ...]
"""
import argparse, json, os, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument('--src', default=f'{HERE}/out'); ap.add_argument('--tag', default=''); a = ap.parse_args()
if os.path.abspath(a.src) != f'{HERE}/out':
    for f in ('leaf.npz', 'eval0.json'): shutil.copy(f'{a.src}/{f}', f'{HERE}/out/{f}')
Z = dict(np.load(f'{HERE}/out/leaf.npz')); EV = json.load(open(f'{HERE}/out/eval0.json')); COST = EV['cost']; CASES = [c for c, s in EV['split'].items() if s == 'dev']; T = [1, 2, 3, 4]; TOLS = [.03, .01, .003]
TAGS = [r[4:] for r in COST if r.startswith('dec_')]; RCOST = 16                      # r stays a degree-3 polynomial on every leaf
has = lambda c, k, l, r: f'{c}|t{k}|L{l}|{r}' in Z
LAB = {'poly_p2': 'polynomial p2', 'poly_p3': 'polynomial p3', 'poly_p5': 'polynomial p5', 'burgers_k8': '2D Burgers decoder k=8, zero-shot, per component (fitted)'}
for t in TAGS: LAB[f'dec_{t}'] = f'TRAINED decoder {t}, fitted'; LAB[f'enc_{t}'] = f'trained decoder {t}, encoder guess only'
for r in COST:
    if r.startswith('pod_'): LAB[r] = f'linear control (POD), {r[4:]} numbers'


def tiling(c, k, options, lam, cap=7):
    """Minimize sum(residual + lam * unknowns) over quadtree tilings with leaves at levels 2..cap (no 2:1 balance: an estimate)."""
    best = None
    for l in range(cap, 1, -1):
        n = 1 << l; cur = None
        if best is not None:
            ch = lambda x: x.reshape(n, 2, n, 2).sum((1, 3)); cur = dict(res=ch(best['res']), cost=ch(best['cost']), leaves=ch(best['leaves']), nl=ch(best['nl']), deep=best['deep'].reshape(n, 2, n, 2).max((1, 3)))
        for r in options.get(l, []):
            if not has(c, k, l, r): continue
            new = dict(res=Z[f'{c}|t{k}|L{l}|{r}'].astype(float).reshape(n, n), cost=np.full((n, n), float(COST[r])), leaves=np.ones((n, n)), nl=np.full((n, n), float(not r.startswith('poly'))), deep=np.full((n, n), l))
            if cur is None: cur = new; continue
            take = new['res']+lam*new['cost'] < cur['res']+lam*cur['cost']; cur = {q: np.where(take, new[q], cur[q]) for q in cur}
        best = cur
    return best


def solve(c, k, options, tol, cap=7):
    E = float(Z[f'{c}|t{k}|energy']); target = tol**2*E; b0 = tiling(c, k, options, 0., cap)
    if b0 is None: return None, None
    floor = float(np.sqrt(b0['res'].sum()/E))
    if b0['res'].sum() > target: return None, floor
    lo, hi = -16., 4.; found = b0
    for _ in range(40):
        mid = .5*(lo+hi); b = tiling(c, k, options, 10.**mid*E, cap)
        if b['res'].sum() <= target: found = b; lo = mid
        else: hi = mid
    return dict(unknowns=float(found['cost'].sum()), leaves=float(found['leaves'].sum()), deepest=int(found['deep'].max()), nonpoly_leaves=float(found['nl'].sum()), error=float(np.sqrt(found['res'].sum()/E))), floor


P3 = {l: ['poly_p3'] for l in range(2, 8)}; variants = {'p3': P3}
for t in TAGS:
    variants[f'dec_{t}'] = {l: [f'dec_{t}'] for l in range(2, 6)}; variants[f'mix_{t}'] = {l: P3[l]+([f'dec_{t}'] if l < 6 else []) for l in range(2, 8)}
    n = COST[f'dec_{t}']
    if f'pod_{n}' in COST: variants[f'pod_{n}'] = {l: [f'pod_{n}'] for l in range(2, 6)}; variants[f'podmix_{n}'] = {l: P3[l]+([f'pod_{n}'] if l < 6 else []) for l in range(2, 8)}
VLAB = {'p3': 'polynomial p3 only'}
for t in TAGS:
    n = COST[f'dec_{t}']; VLAB[f'dec_{t}'] = f'trained decoder {t} only ({n} numbers)'; VLAB[f'mix_{t}'] = f'mix: decoder {t} or p3 per leaf'; VLAB[f'pod_{n}'] = f'control: POD-{n} only'; VLAB[f'podmix_{n}'] = f'control mix: POD-{n} or p3 per leaf'
out = dict(cases=CASES, tags=TAGS, cost=COST, uniform={}, adaptive={}, stop={}, pressure={}, gap={}, source=dict(job=EV['meta'].get('job'), commit=EV['meta'].get('commit'), device=EV.get('device')))
for c in CASES:
    out['uniform'][c] = {r: {l: dict(worst=max(np.sqrt(Z[f'{c}|t{k}|L{l}|{r}'].astype(float).sum()/Z[f'{c}|t{k}|energy']) for k in T), t0=float(np.sqrt(Z[f'{c}|t0|L{l}|{r}'].astype(float).sum()/Z[f'{c}|t0|energy'])))
                             for l in range(2, 8) if has(c, 1, l, r)} for r in COST}
    out['pressure'][c] = {l: max(float(np.sqrt(Z[f'{c}|t{k}|L{l}|press_p3'].astype(float).sum()/Z[f'{c}|t{k}|penergy'])) for k in T) for l in range(2, 8)}
    out['adaptive'][c] = {}
    for v, opt in variants.items():
        out['adaptive'][c][v] = {}
        for tol in TOLS:
            rows = [solve(c, k, opt, tol) for k in T]; d = dict(floor=max(f for _, f in rows), reached=all(r is not None for r, _ in rows))
            if d['reached']:
                rows = [r for r, _ in rows]; d.update(unknowns=max(r['unknowns'] for r in rows), leaves=max(r['leaves'] for r in rows), deepest=max(r['deepest'] for r in rows),
                                                      total_unknowns=max(r['unknowns']+RCOST*r['leaves'] for r in rows), nonpoly_share=float(np.mean([r['nonpoly_leaves']/r['leaves'] for r in rows])))
            d['cap'] = next((cap for cap in range(2, 8) if all((lambda b: b is not None and b['res'].sum() <= tol**2*float(Z[f'{c}|t{k}|energy']))(tiling(c, k, opt, 0., cap)) for k in T)), None)
            if d['cap'] is not None:
                rc = [solve(c, k, opt, tol, d['cap'])[0] for k in T]; d['cap_unknowns'] = max(r['unknowns'] for r in rc); d['cap_total_unknowns'] = max(r['unknowns']+RCOST*r['leaves'] for r in rc)
            out['adaptive'][c][v][str(tol)] = d
    out['stop'][c] = {}
    for tol in TOLS:
        p = out['adaptive'][c]['p3'][str(tol)]['cap']; out['stop'][c][str(tol)] = {}
        for v in variants:
            if v == 'p3': continue
            q = out['adaptive'][c][v][str(tol)]['cap']; out['stop'][c][str(tol)][v] = dict(p3_level=p, level=q, leaf_ratio=None if q is None else 2.**(p-q), passes=bool(q is not None and q <= p-1))
for c, s in EV['split'].items():                                       # gap check: uniform tilings, worst of the evolved times
    u = EV['uniform'][c]; ks = [k for k in u if k != '0']
    out['gap'][c] = dict(split=s, rows={r: {l: max(u[k][r][l] for k in ks) for l in u[ks[0]][r]} for r in u[ks[0]] if r.startswith(('dec_', 'poly_p3', 'enc_'))})
out['pod'] = EV.get('pod'); json.dump(out, open(f'{HERE}/out/stage0{a.tag}.json', 'w'), indent=1)

# ---------------------------------------------------------------- markdown ----------------------------------------------------------------
pc = lambda x: '-' if x is None else f'{100*x:.2f}%' if x >= 1e-3 else f'{100*x:.3f}%'; leaf = lambda l: '-' if l is None else f'1/{1 << l}'; L = []
L += ['# Stage 0: representation of the held-out development velocity fields (no solve)', '', f"Generated by `nonlinear/nsdec/report0.py` from `out/leaf.npz` and `out/eval0.json` (cluster job {out['source']['job']}, commit {str(out['source']['commit'])[:9]}). Do not edit by hand.", '',
      'Error = relative L2 error of the velocity on the 1024^2 scoring grid against the spectral reference, worst of the four evolved times (t = 0.3, 0.6, 0.9, 1.2). Numbers per leaf count the velocity only; "with r" adds 16 per leaf (r stays a degree-3 polynomial).', '']
L += ['## Uniform tilings', '']
for c in CASES:
    L += [f'**{c}**', '', '| representation | velocity numbers per leaf | '+' | '.join(f'level {l} (1/{1 << l})' for l in range(2, 8))+' |', '|---|---|'+'---|'*6]
    for r in sorted(COST, key=lambda r: (not r.startswith('poly'), not r.startswith('dec'), not r.startswith('enc'), not r.startswith('pod'), COST[r])):
        u = out['uniform'][c][r]; L.append(f"| {LAB[r]} | {COST[r]} | "+' | '.join(pc(u[l]['worst']) if l in u else '-' for l in range(2, 8))+' |')
    L.append('')
L += ['## Best tiling for a target error (Lagrangian tree search per time, no 2:1 balance; an estimate)', '', 'Cell: velocity unknowns / unknowns with r (smallest leaf in that tiling). Worst of the four evolved times.', '']
vs = list(variants); L += ['| case | target | '+' | '.join(VLAB[v] for v in vs)+' |', '|---|---|'+'---|'*len(vs)]
for c in CASES:
    for tol in TOLS:
        cells = []
        for v in vs:
            d = out['adaptive'][c][v][str(tol)]; cells.append(f"{d['unknowns']:,.0f} / {d['total_unknowns']:,.0f} ({leaf(d['deepest'])})" if d['reached'] else f"not reached (floor {pc(d['floor'])})")
        L.append(f'| {c} | {pc(tol)} | '+' | '.join(cells)+' |')
L += ['', '## Stop rule: does the decoder let leaves be at least 2x larger at equal error?', '', 'For each representation, the largest "smallest leaf" with which the target is still reachable (all leaves at that level or coarser), and the unknowns (velocity / with r) of the best such tiling. PASS = at least 2x larger than polynomial p3.', '']
L += ['| case | target | '+' | '.join(VLAB[v] for v in vs)+' | '+' | '.join(f'{v}: ratio, verdict' for v in vs if v.startswith(('dec_', 'mix_')))+' |', '|---|---|'+'---|'*(len(vs)+sum(v.startswith(('dec_', 'mix_')) for v in vs))]
for c in CASES:
    for tol in TOLS:
        cells = []
        for v in vs:
            d = out['adaptive'][c][v][str(tol)]; cells.append(f"{leaf(d['cap'])}: {d['cap_unknowns']:,.0f} / {d['cap_total_unknowns']:,.0f}" if d['cap'] is not None else 'not reached')
        for v in vs:
            if v.startswith(('dec_', 'mix_')):
                s = out['stop'][c][str(tol)][v]; cells.append(f"{s['leaf_ratio']:g}x, {'PASS' if s['passes'] else 'fail'}" if s['level'] is not None else 'not reached, fail')
        L.append(f'| {c} | {pc(tol)} | '+' | '.join(cells)+' |')
np_ = sum(out['stop'][c][str(t)][v]['passes'] for c in CASES for t in TOLS for v in vs if v.startswith('mix_')); nt = sum(1 for c in CASES for t in TOLS for v in vs if v.startswith('mix_'))
L += ['', f'Mix rows passing the 2x rule: {np_} of {nt}.', '']
L += ['## Gap check: training, validation and development flows (uniform tilings, worst evolved time)', '', '| flow | split | representation | level 2 | level 3 | level 4 | level 5 |', '|---|---|---|---|---|---|---|']
for c, g in out['gap'].items():
    for r, u in g['rows'].items():
        if r.startswith('enc_'): continue
        L.append(f"| {c} | {g['split']} | {LAB[r]} | "+' | '.join(pc(u[str(l)]) if str(l) in u else pc(u.get(l)) for l in range(2, 6))+' |')
L += ['', '## Pressure (the field r - 1 = p / c^2 follows it): degree-3 polynomial leaves, relative L2 error of p minus its mean, worst evolved time', '', '| case | '+' | '.join(f'level {l}' for l in range(2, 8))+' |', '|---|'+'---|'*6]
for c in CASES: L.append(f'| {c} | '+' | '.join(pc(out['pressure'][c][l]) for l in range(2, 8))+' |')
open(f'{HERE}/STAGE0{a.tag}.md', 'w').write('\n'.join(L)+'\n'); print('\n'.join(L))
