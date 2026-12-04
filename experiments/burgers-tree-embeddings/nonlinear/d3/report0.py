"""Stage 0 numbers -> out/stage0.json -> RESULTS_STAGE0.md (every table generated here from the saved per-leaf residuals).

  python report0.py [DIR with leaf_base.npz, leaf_dec_*.npz, eval_cases.json, train_*.json, data_meta.json]   (default out/stage0)
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = sys.argv[1] if len(sys.argv) > 1 else f'{HERE}/out/stage0'
Z = {}
for f in sorted(glob.glob(f'{SRC}/leaf_*.npz')): Z.update({k: v for k, v in np.load(f).items() if '|lat_' not in k})
SPLIT = json.load(open(f'{SRC}/eval_cases.json')); EV = {os.path.basename(f)[5:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{SRC}/eval_*.json')) if 'cases' not in f}
TAGS = sorted(EV, key=lambda t: (EV[t]['cost'], t)); COST = {'poly_p1': 8, 'poly_p2': 27, 'poly_p3': 64}; LABEL = {'poly_p1': 'polynomial degree 1 (8 numbers)', 'poly_p2': 'polynomial degree 2 (27 numbers)', 'poly_p3': 'polynomial degree 3 (64 numbers)'}
PODS = sorted({int(k.split('pod_')[1]) for k in Z if 'pod_' in k})
for r in PODS: COST[f'pod_{r}'] = r; LABEL[f'pod_{r}'] = f'linear learned basis (POD), {r} modes'
for t in TAGS:
    c = EV[t]['cfg']; COST[f'dec_{t}'] = EV[t]['cost']; COST[f'enc_{t}'] = EV[t]['cost']
    LABEL[f'dec_{t}'] = f"trained decoder {t} (k={c['k']}; {EV[t]['cost']} numbers), fitted"; LABEL[f'enc_{t}'] = f'trained decoder {t}, encoder guess only'
TOLS = [.03, .01, .003]; LMAX = 6; NF = 1 << LMAX
times = lambda c: sorted({int(k.split('|')[1][1:]) for k in Z if k.startswith(c+'|')})
has = lambda c, l, r: all(f'{c}|t{k}|L{l}|{r}' in Z for k in times(c))
err = lambda c, k, l, r: float(np.sqrt(Z[f'{c}|t{k}|L{l}|{r}'].sum()/Z[f'{c}|t{k}|energy']))
DEVS = [c for c in SPLIT if SPLIT[c] == 'dev']; TRS = [c for c in SPLIT if SPLIT[c] == 'train']

# ---- 1. uniform tilings: worst error over the saved evolved times
uniform = {c: {r: {l: max(err(c, k, l, r) for k in times(c)) for l in range(2, LMAX+1) if has(c, l, r)} for r in COST if any(has(c, l, r) for l in range(2, LMAX+1))} for c in SPLIT}


# ---- 2. best octree tiling for a target error (Lagrangian tree search; no 2:1 balance, so an optimistic estimate, equally for every row)
def tiling(c, k, options, lam):
    best = None
    for l in range(LMAX, 1, -1):
        n = 1 << l; cand = [(Z[f'{c}|t{k}|L{l}|{r}'].reshape(n, n, n), COST[r], r.startswith('dec')) for r in options.get(l, []) if has(c, l, r)]
        cur = None
        if best is not None:
            ch = lambda x: x.reshape(n, 2, n, 2, n, 2).sum((1, 3, 5)); cur = dict(res=ch(best['res']), cost=ch(best['cost']), nl=ch(best['nl']), ncost=ch(best['ncost']), lev=best['lev'])
        for res, cost, nonlin in cand:
            new = dict(res=res, cost=np.full((n,)*3, float(cost)), nl=np.ones((n,)*3), ncost=np.full((n,)*3, float(cost)*nonlin), lev=np.full((NF,)*3, l, np.int8))
            if cur is None: cur = new; continue
            take = new['res']+lam*new['cost'] < cur['res']+lam*cur['cost']; tk = np.kron(take, np.ones((NF//n,)*3, bool))
            cur = dict(res=np.where(take, new['res'], cur['res']), cost=np.where(take, new['cost'], cur['cost']), nl=np.where(take, 1, cur['nl']), ncost=np.where(take, new['ncost'], cur['ncost']), lev=np.where(tk, l, cur['lev']))
        best = cur
    return best


def solve(c, k, options, tol):
    E = float(Z[f'{c}|t{k}|energy']); target = tol**2*E; lo, hi = -14., 4.; found = None
    b0 = tiling(c, k, options, 0.); floor = float(np.sqrt(b0['res'].sum()/E))
    if b0['res'].sum() > target: return None, floor
    for _ in range(30):
        mid = .5*(lo+hi); b = tiling(c, k, options, 10.**mid*E)
        if b['res'].sum() <= target: found = b; lo = mid
        else: hi = mid
    found = found or b0
    return dict(unknowns=float(found['cost'].sum()), leaves=float(found['nl'].sum()), deepest=int(found['lev'].max()), nonlinear_share=float(found['ncost'].sum()/found['cost'].sum()), error=float(np.sqrt(found['res'].sum()/E))), floor


PL = range(2, LMAX+1); DL = range(2, 6); variants = {'polynomial degree 3': {l: ['poly_p3'] for l in PL}, 'polynomial degree 2': {l: ['poly_p2'] for l in PL}}
for t in TAGS:
    variants[f'decoder {t} only'] = {l: [f'dec_{t}'] for l in DL}
    variants[f'mix: decoder {t} or degree 3, per leaf'] = {l: ['poly_p3']+([f'dec_{t}'] if l in DL else []) for l in PL}
for r in PODS:
    variants[f'CONTROL linear POD {r} only'] = {l: [f'pod_{r}'] for l in DL}
    variants[f'CONTROL mix: linear POD {r} or degree 3, per leaf'] = {l: ['poly_p3']+([f'pod_{r}'] if l in DL else []) for l in PL}
adaptive = {}
for c in DEVS:
    adaptive[c] = {}
    for v, opt in variants.items():
        adaptive[c][v] = {}
        for tol in TOLS:
            rows = [solve(c, k, opt, tol) for k in times(c)]; floor = max(f for _, f in rows)
            if any(r is None for r, _ in rows): adaptive[c][v][str(tol)] = dict(reached=False, floor=floor); continue
            rows = [r for r, _ in rows]; d = dict(reached=True, floor=floor, unknowns=max(r['unknowns'] for r in rows), leaves=max(r['leaves'] for r in rows), deepest=max(r['deepest'] for r in rows), nonlinear_share=float(np.mean([r['nonlinear_share'] for r in rows])))
            for cap in range(2, LMAX+1):                 # coarsest "deepest level" at which the target is reachable at every time = largest usable smallest leaf
                rc = [solve(c, k, {l: o for l, o in opt.items() if l <= cap}, tol)[0] for k in times(c)]
                if all(r is not None for r in rc): d.update(cap=cap, cap_unknowns=max(r['unknowns'] for r in rc)); break
            adaptive[c][v][str(tol)] = d
    print('tilings', c, flush=True)

# ---- 3. the stop rule: does the decoder let the smallest leaf be at least 2x larger (one level coarser) at equal error?
rule = {}
for t in TAGS:
    rows = []
    for c in DEVS:
        if 'smooth' in c: continue
        for tol in TOLS:
            for base in ['polynomial degree 3', 'polynomial degree 2']:
                p = adaptive[c][base][str(tol)]; best = None
                for v in [f'decoder {t} only', f'mix: decoder {t} or degree 3, per leaf']:
                    d = adaptive[c][v][str(tol)]
                    if d['reached'] and (best is None or (d['cap'], d['cap_unknowns']) < (best['cap'], best['cap_unknowns'])): best = dict(d, variant=v)
                rows.append(dict(case=c, tol=tol, base=base, base_cap=p.get('cap'), base_unknowns=p.get('unknowns'), dec_cap=best and best['cap'], dec_unknowns=best and best['cap_unknowns'], dec_variant=best and best['variant'],
                                 passes=bool(best and p.get('cap') and best['cap'] <= p['cap']-1), fewer_unknowns=bool(best and p.get('unknowns') and best['cap_unknowns'] < p['unknowns'])))
    rule[t] = dict(rows=rows, passed=sum(r['passes'] for r in rows), total=len(rows), passed_vs_p3=sum(r['passes'] for r in rows if r['base'].endswith('3')), total_vs_p3=sum(r['base'].endswith('3') for r in rows))

# ---- 4. train versus held-out: share of the leaf variance left unexplained, pooled per level
gap = {}
for t in TAGS:
    for l in DL:
        for split, cs in (('train', TRS), ('dev', DEVS)):
            cs = [c for c in cs if has(c, l, f'dec_{t}')]
            if not cs: continue
            for r in [f'dec_{t}', f'enc_{t}']:
                num = sum(Z[f'{c}|t{k}|L{l}|{r}'].sum() for c in cs for k in times(c)); den = sum(Z[f'{c}|t{k}|L{l}|poly_p0'].sum() for c in cs for k in times(c)); gap[f'{r}|L{l}|{split}'] = float(np.sqrt(num/den))
train = {t: json.load(open(f'{SRC}/train_{t}.json')) for t in TAGS if os.path.exists(f'{SRC}/train_{t}.json')}
data = json.load(open(f'{SRC}/data_meta.json')) if os.path.exists(f'{SRC}/data_meta.json') else None
if data: data = {k: v for k, v in data.items() if k != 'cases'}; data['accuracy'] = {k: v for k, v in data['accuracy'].items() if k != 'cases'}
json.dump(dict(uniform=uniform, adaptive=adaptive, rule=rule, gap=gap, split=SPLIT, tags=TAGS, cost=COST, label=LABEL, evals=EV, data=data, times={c: times(c) for c in SPLIT},
               train={t: {a: b for a, b in v.items() if a != 'log'} | dict(final=v['log'][-1]) for t, v in train.items()}), open(f'{HERE}/out/stage0.json', 'w'), indent=1)

# ---- markdown, from the JSON only
R = json.load(open(f'{HERE}/out/stage0.json')); md = []; W = md.append
pc = lambda x: f'{100*x:.2f}%' if x >= 9.95e-4 else f'{100*x:.3f}%'; leaf = lambda l: f'1/{1 << l}'
W('# 3D stage 0: trained decoder leaves on the octree, representation only (no time stepping)\n')
W('Generated by `nonlinear/d3/report0.py` from `nonlinear/d3/out/stage0.json`. Do not edit by hand.\n')
W('- Fields: spectral reference solutions of 3D Burgers (viscosity 0.002) of the development cases, evaluated on cell-centre grids and cut into cubic leaves (level l = width 1/2^l).')
W('- Error: relative L2 error of the whole field rebuilt leaf by leaf, **worst over the five evolved times** t = 0.05 .. 0.25. **Held-out** = development cases (never trained on).')
W('- Polynomial leaf: degree 3 = 64 numbers, degree 2 = 27. Decoder leaf: k latents + offset + scale. POD: a linear basis of the same size as the decoder leaf, from the same training leaves (control).')
W('- Decoder latents are fitted per leaf by Levenberg-Marquardt from the encoder guess; decoder leaves exist at levels 2-5 (widths 1/4 .. 1/32), polynomials at levels 2-6.\n')
if R['data']:
    d = R['data']; a = d['accuracy']
    W('## Training data\n')
    W(f"- {d['count']} seeded random cases (`cases3.py`, seed {d['seed']}): " + ', '.join(f'{v} {k}' for k, v in sorted(d['families'].items())) + f"; 11 saved times each (t = 0, 0.025, ..., 0.25).")
    W(f"- Solver: sine pseudo-spectral ETDRK4 (`bench/spectral.py`), {d['modes']} modes per axis, dt = {d['dt']:.3g}; {d['solve_seconds_median']:.1f} s per case.")
    W(f"- Accuracy of the training solutions, measured on {len(json.load(open(f'{SRC}/data_meta.json'))['accuracy']['cases'])} cases (the sharpest sheets and pulses and cases spread over the cohort) against {a['reference_modes']} modes at half the step: " + '; '.join(f"{n} modes: worst {pc(a['worst'][n])}, median {pc(a['median'][n])}" for n in a['worst']) + f". Rule: smallest mode count with worst difference below {pc(a['accept'])}; chosen {a['chosen']}.")
    W(f"- Leaves kept per level (2/3/4/5): {' / '.join(f'{v:,}' for v in d['kept'].values())}, voxels across 32 / 32 / 16 / 8.\n")
if R['train']:
    W('## What was trained\n'); W('| decoder | k | widths H1 / H / HT | steps | minutes | GPU | decoder weights | all weights | final normalized RMS on validation-split leaves (L2/L3/L4/L5) |'); W('|---|---|---|---|---|---|---|---|---|')
    for t, v in R['train'].items():
        c = v['cfg']; W(f"| {t} | {c['k']} | {c['H1']} / {c['H']} / {c['HT']} | {v['steps']:,} | {v['minutes']:.0f} | {v['gpu']} | {v['n_decoder_params']:,} | {v['n_params']:,} | {' / '.join(f'{np.sqrt(x):.4f}' for x in v['final']['val_nmse'])} |")
    W('')
W('## The stop rule\n')
W('Question: at equal error, does the trained decoder let the smallest leaf be at least 2x larger (one octree level coarser) than polynomial leaves?')
W('"Smallest leaf needed" = the coarsest limit on the finest level at which a tiling reaching the target at all five times exists. For the decoder the better of "decoder only" and "decoder or degree-3 per leaf" is taken.\n')
for t in R['tags']:
    r = R['rule'][t]; W(f"**{R['label']['dec_'+t]}**: passes in {r['passed_vs_p3']} of {r['total_vs_p3']} case/target pairs against degree 3, {r['passed']-r['passed_vs_p3']} of {r['total']-r['total_vs_p3']} against degree 2.\n")
    W('| case | target | polynomial | smallest leaf needed, polynomial | smallest leaf needed, decoder | unknowns, polynomial (best tiling) | unknowns, decoder (at its largest leaf) | at least 2x larger? |'); W('|---|---|---|---|---|---|---|---|')
    for x in r['rows']:
        W(f"| {x['case']} | {pc(x['tol'])} | {x['base'][-8:]} | {leaf(x['base_cap']) if x['base_cap'] else 'not reached'} | {leaf(x['dec_cap']) if x['dec_cap'] else 'not reached'} | {x['base_unknowns']:,.0f} | " + (f"{x['dec_unknowns']:,.0f}" if x['dec_cap'] else '-') + f" | {'yes' if x['passes'] else 'no'} |")
    W('')
W('## Unknowns needed for a target error (best octree tiling per representation; an estimate, no solve)\n')
W('In brackets: the largest usable smallest leaf and the unknowns of the tiling restricted to it. 2:1 balance is not enforced (optimistic for every row alike).\n')
for c in [c for c in R['split'] if R['split'][c] == 'dev']:
    W(f'### {c} (held-out)\n'); W('| representation | ' + ' | '.join(f'{pc(t)}' for t in TOLS) + ' |'); W('|---|' + '---|'*len(TOLS))
    for v, d in R['adaptive'][c].items():
        W(f'| {v} | ' + ' | '.join((f"{d[str(t)]['unknowns']:,.0f} ({leaf(d[str(t)]['cap'])}: {d[str(t)]['cap_unknowns']:,.0f})" if d[str(t)]['reached'] else f"not reached (floor {pc(d[str(t)]['floor'])})") for t in TOLS) + ' |')
    W('')
W('## Uniform tilings: worst error over the evolved times\n')
for c in R['split']:
    W(f"### {c} ({'held-out' if R['split'][c] == 'dev' else 'TRAINING case, times t = 0.1 and 0.2'})\n"); W('| representation | numbers per leaf | ' + ' | '.join(f'level {l} ({leaf(l)})' for l in range(2, LMAX+1)) + ' |'); W('|---|---|' + '---|'*(LMAX-1))
    for r, d in R['uniform'][c].items():
        if r.startswith('enc_') or r == 'poly_p0': continue
        W(f"| {R['label'][r]} | {R['cost'][r]} | " + ' | '.join(pc(d[str(l)]) if str(l) in d else '-' for l in range(2, LMAX+1)) + ' |')
    W('')
if R['gap']:
    W('## Train versus held-out\n'); W('Share of the leaf variance (about the leaf mean) left unexplained, pooled over leaves, square root. Training cases: 4 cases at two times; held-out: the four development cases.\n')
    W('| decoder | split | ' + ' | '.join(f'level {l}: fitted (encoder guess)' for l in range(2, 6)) + ' |'); W('|---|---|---|---|---|---|')
    for t in R['tags']:
        for split in ['train', 'dev']:
            if f'dec_{t}|L2|{split}' in R['gap']: W(f"| {t} | {'training cases' if split == 'train' else 'held-out'} | " + ' | '.join(f"{pc(R['gap'][f'dec_{t}|L{l}|{split}'])} ({pc(R['gap'][f'enc_{t}|L{l}|{split}'])})" for l in range(2, 6)) + ' |')
    W('')
open(f'{HERE}/RESULTS_STAGE0.md', 'w').write('\n'.join(md)+'\n'); print('\n'.join(md[:60]))
