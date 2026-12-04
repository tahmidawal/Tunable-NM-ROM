"""Stage 0 tables: leaf.npz + eval0.json (job_eval0.py) -> out/stage0.json -> STAGE0.md. Every number in the tables comes from here.

  python report0.py --src <dir with leaf.npz, eval0.json> [--data <data.json>] [--train <train_*.json> ...]
"""
import argparse, json, os, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument('--src', default=f'{HERE}/out'); ap.add_argument('--tag', default=''); a = ap.parse_args()
if os.path.abspath(a.src) != f'{HERE}/out':
    for f in ('leaf.npz', 'eval0.json'): shutil.copy(f'{a.src}/{f}', f'{HERE}/out/{f}')
Z = dict(np.load(f'{HERE}/out/leaf.npz')); EV = json.load(open(f'{HERE}/out/eval0.json')); COST = EV['cost']; CASES = [c for c, s in EV['split'].items() if s == 'dev']; T = [1, 2, 3, 4]; TOLS = [.03, .01, .003]
COST = {r: v for r, v in COST.items() if not (r.startswith('pod_') and v > 32)}                # 30 modes + 2 constants were computed: a larger label would be the same basis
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


P3 = {l: ['poly_p3'] for l in range(2, 8)}; variants = {'p3': P3, 'p5': {l: ['poly_p5'] for l in range(2, 8)}}
for t in TAGS:
    variants[f'dec_{t}'] = {l: [f'dec_{t}'] for l in range(2, 6)}; variants[f'mix_{t}'] = {l: P3[l]+([f'dec_{t}'] if l < 6 else []) for l in range(2, 8)}
    n = min(COST[f'dec_{t}'], 32)
    if f'pod_{n}' in COST: variants[f'pod_{n}'] = {l: [f'pod_{n}'] for l in range(2, 6)}; variants[f'podmix_{n}'] = {l: P3[l]+([f'pod_{n}'] if l < 6 else []) for l in range(2, 8)}
VLAB = {'p3': 'polynomial p3 only', 'p5': 'polynomial p5 only'}
for t in TAGS:
    n = min(COST[f'dec_{t}'], 32); VLAB[f'dec_{t}'] = f'trained decoder {t} only ({n} numbers)'; VLAB[f'mix_{t}'] = f'mix: decoder {t} or p3 per leaf'; VLAB[f'pod_{n}'] = f'control: POD-{n} only'; VLAB[f'podmix_{n}'] = f'control mix: POD-{n} or p3 per leaf'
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
out['pod'] = EV.get('pod')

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
PODS = sorted({min(COST[f'dec_{t}'], 32) for t in TAGS if f"pod_{min(COST[f'dec_{t}'], 32)}" in COST}); cell = lambda d: f"{d['unknowns']:,.0f} / {d['total_unknowns']:,.0f} ({leaf(d['deepest'])})" if d['reached'] else f"not reached (floor {pc(d['floor'])})"
L += ['## Best tiling for a target error (Lagrangian tree search per time, no 2:1 balance; an estimate)', '', 'Cell: velocity unknowns / unknowns with r (smallest leaf in that tiling). Worst of the four evolved times. "mix" = each leaf is either a decoder leaf or a degree-3 polynomial leaf.', '']
L += ['| case | target | polynomial p3 only (32) | polynomial p5 only (72) | '+' | '.join(f"mix, decoder {t} ({COST[f'dec_{t}']})" for t in TAGS)+' |', '|---|---|---|---|'+'---|'*len(TAGS)]
for c in CASES:
    for tol in TOLS: L.append(f'| {c} | {pc(tol)} | '+' | '.join(cell(out['adaptive'][c][v][str(tol)]) for v in ['p3', 'p5']+[f'mix_{t}' for t in TAGS])+' |')
L += ['', 'Decoder leaves only (no polynomial leaves), and the linear control with the same number of unknowns per leaf (POD or p3 per leaf):', '', '| case | target | '+' | '.join(f'decoder {t} only' for t in TAGS)+' | '+' | '.join(f'control mix POD-{n}' for n in PODS)+' |', '|---|---|'+'---|'*(len(TAGS)+len(PODS))]
for c in CASES:
    for tol in TOLS: L.append(f'| {c} | {pc(tol)} | '+' | '.join(cell(out['adaptive'][c][v][str(tol)]) for v in [f'dec_{t}' for t in TAGS]+[f'podmix_{n}' for n in PODS])+' |')
capc = lambda d: f"{leaf(d['cap'])}: {d['cap_unknowns']:,.0f} / {d['cap_total_unknowns']:,.0f}" if d['cap'] is not None else 'not reached'
def verdict(c, tol, v):
    s_ = out['stop'][c][str(tol)][v]; return f"{capc(out['adaptive'][c][v][str(tol)])}; {s_['leaf_ratio']:g}x {'PASS' if s_['passes'] else 'fail'}" if s_['level'] is not None else 'not reached; fail'
L += ['', '## Stop rule: does the decoder let leaves be at least 2x larger at equal error?', '', 'For each representation: the largest "smallest leaf" with which the target is still reachable (every leaf that size or larger), the unknowns (velocity / with r) of the best such tiling, and the ratio of that leaf size to the polynomial one. PASS = at least 2x.', '']
L += ['| case | target | polynomial p3 only | polynomial p5 only (not part of the rule) | '+' | '.join(f'mix, decoder {t}' for t in TAGS)+' | '+' | '.join(f'control mix POD-{n}' for n in PODS)+' |', '|---|---|---|---|'+'---|'*(len(TAGS)+len(PODS))]
for c in CASES:
    for tol in TOLS: L.append(f"| {c} | {pc(tol)} | {capc(out['adaptive'][c]['p3'][str(tol)])} | {capc(out['adaptive'][c]['p5'][str(tol)])} | "+' | '.join(verdict(c, tol, v) for v in [f'mix_{t}' for t in TAGS]+[f'podmix_{n}' for n in PODS])+' |')
L += ['', 'Passing (case, target) pairs out of 6: '+', '.join(f"decoder {t} mix {sum(out['stop'][c][str(tol)][f'mix_{t}']['passes'] for c in CASES for tol in TOLS)}; decoder {t} only {sum(out['stop'][c][str(tol)][f'dec_{t}']['passes'] for c in CASES for tol in TOLS)}" for t in TAGS)
      + '; '+', '.join(f"POD-{n} mix {sum(out['stop'][c][str(tol)][f'podmix_{n}']['passes'] for c in CASES for tol in TOLS)}" for n in PODS)+'.', '']
out['passes'] = {v: sum(out['stop'][c][str(tol)][v]['passes'] for c in CASES for tol in TOLS) for v in variants if v != 'p3'}; json.dump(out, open(f'{HERE}/out/stage0{a.tag}.json', 'w'), indent=1)
L += ['## Gap check: training, validation and development flows (uniform tilings, worst evolved time)', '', '| flow | split | representation | level 2 | level 3 | level 4 | level 5 |', '|---|---|---|---|---|---|---|']
for c, g in out['gap'].items():
    for r, u in g['rows'].items():
        if r.startswith('enc_'): continue
        L.append(f"| {c} | {g['split']} | {LAB[r]} | "+' | '.join(pc(u[str(l)]) if str(l) in u else pc(u.get(l)) for l in range(2, 6))+' |')
L += ['', '## Pressure (the field r - 1 = p / c^2 follows it): degree-3 polynomial leaves, relative L2 error of p minus its mean, worst evolved time', '', '| case | '+' | '.join(f'level {l}' for l in range(2, 8))+' |', '|---|'+'---|'*6]
for c in CASES: L.append(f'| {c} | '+' | '.join(pc(out['pressure'][c][l]) for l in range(2, 8))+' |')
import glob
TR = {os.path.basename(f)[6:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{HERE}/out/train_*.json'))}
if TR:
    L += ['', '## The trained decoders', '', 'Root-mean-square error of the encoder guess on normalized leaves (leaf standard deviation = 1), last checkpoint; validation = 16 flows not trained on. Single precision, one A100.', '',
          '| decoder | latent size k | numbers per leaf | decoder weights | steps | minutes | training: level 2 / 3 / 4 / 5 | validation: level 2 / 3 / 4 / 5 |', '|---|---|---|---|---|---|---|---|']
    for t in TAGS:
        if t in TR: r = TR[t]; g = r['log'][-1]; L.append(f"| {t} | {r['k']} | {r['k']+3} | {r['n_decoder_params']:,} | {r['steps_done']:,} | {r['minutes']:.0f} | "+' / '.join(f'{100*x**.5:.1f}%' for x in g['train_nmse'])+' | '+' / '.join(f'{100*x**.5:.1f}%' for x in g['val_nmse'])+' |')
if os.path.exists(f'{HERE}/out/data.json'):
    D = json.load(open(f'{HERE}/out/data.json')); ck = D['checks']; PXS = {2: 64, 3: 64, 4: 64, 5: 32}
    L += ['', '## Training data', '', f"{sum(c['case'] < 'nstrain1000' for c in D['cases'])} training flows and {sum(c['case'] >= 'nstrain1000' for c in D['cases'])} validation flows (`nsgen.py`, seed {D['seed']}), spectral scheme at {D['N']}^2, {len(D['times'])} times each. "
          f"Largest difference between the {D['N']}^2 and {2*D['N']}^2 solutions over {len(ck['train_vs_2N'])} flows (the hardest by thickness and viscosity, plus random ones): {max(c['worst'] for c in ck['train_vs_2N']):.1e} relative L2 of the velocity. "
          f"The same scheme reproduces the stored development references to {max(max(v) for k, v in ck.items() if k.startswith('dev_')):.1e}. Device retries: {len(D['retries'])}.", '',
          '| level | leaf width | samples per axis | training leaves kept | selected before the cap | of all leaves |', '|---|---|---|---|---|---|']
    for l in (2, 3, 4, 5): k = D['kept'][f'train_L{l}']; L.append(f"| {l} | 1/{1 << l} | {PXS[l]} | {k['leaves']:,} | {k['selected_before_cap']:,} | {D['available_train_leaves'][str(l)]:,} |")
open(f'{HERE}/STAGE0{a.tag}.md', 'w').write('\n'.join(L)+'\n'); print('\n'.join(L))
