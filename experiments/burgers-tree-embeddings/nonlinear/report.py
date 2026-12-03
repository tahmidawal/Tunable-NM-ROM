"""Stage 0 numbers -> out/stage0.json -> RESULTS.md (every table is generated here from the saved per-leaf residuals)."""
import json, os, sys
import numpy as np
import common as C

Z = {}
for f in ['leaf_base', 'leaf_control', 'leaf_dec_k4', 'leaf_dec_k8', 'leaf_dec_k16']:
    p = f'{C.HERE}/out/{f}.npz'
    if os.path.exists(p): Z.update({k: v for k, v in np.load(p).items() if '|lat_' not in k})
SPLIT = json.load(open(f'{C.HERE}/out/eval_cases.json')); KS = [k for k in [4, 8, 16] if f'devD_two_pulses|t5|L6|dec_k{k}' in Z]
COST = {'poly_p1': 4, 'poly_p2': 9, 'poly_p3': 16, 'poly_p5': 36, 'pod_6': 6, 'pod_10': 10, 'pod_18': 18, 'front_deg1_J1': 8, 'front_deg2_J2': 16}
for k in KS: COST[f'dec_k{k}'] = k+2; COST[f'enc_k{k}'] = k+2
LABEL = {'poly_p1': 'polynomial p1', 'poly_p2': 'polynomial p2', 'poly_p3': 'polynomial p3', 'poly_p5': 'polynomial p5', 'pod_6': 'linear learned basis (POD), 6 modes', 'pod_10': 'linear learned basis (POD), 10 modes',
         'pod_18': 'linear learned basis (POD), 18 modes', 'front_deg1_J1': 'CONTROL hand-made: degree-1 poly + 1 tanh front', 'front_deg2_J2': 'CONTROL hand-made: degree-2 poly + 2 tanh fronts'}
for k in KS: LABEL[f'dec_k{k}'] = f'TRAINED decoder k={k} (+offset, scale), fitted'; LABEL[f'enc_k{k}'] = f'trained decoder k={k}, encoder guess only (no fit)'
TOLS = [.03, .01, .003]; T = range(1, 6)
has = lambda c, l, r: all(f'{c}|t{k}|L{l}|{r}' in Z for k in T)
err = lambda c, k, l, r: float(np.sqrt(Z[f'{c}|t{k}|L{l}|{r}'].sum()/Z[f'{c}|t{k}|energy']))

# ---- 1. uniform tilings: worst error over the five evolved times ------------------------------------------------------------
uniform = {c: {r: {l: max(err(c, k, l, r) for k in T) for l in [3, 4, 5, 6, 7] if has(c, l, r)} for r in COST if any(has(c, l, r) for l in range(3, 8))} for c in SPLIT}

# ---- 2. best adaptive tiling for a target error (Lagrangian tree search; an estimate, no 2:1 balance) ----------------------
def tiling(c, k, options, lam):
    """options: {level: [rep, ...]}. Minimize sum(residual + lam*unknowns) over quadtree tilings with leaves at levels 3..7."""
    best = None
    for l in [7, 6, 5, 4, 3]:
        n = 1 << l; cand = []
        for r in options.get(l, []):
            if has(c, l, r): cand.append((Z[f'{c}|t{k}|L{l}|{r}'].reshape(n, n), COST[r], r.startswith('dec') or r.startswith('front')))
        if best is not None:
            ch = lambda a: a.reshape(n, 2, n, 2).sum((1, 3))
            cur = dict(res=ch(best['res']), cost=ch(best['cost']), nl=ch(best['nl']), ncost=ch(best['ncost']), lev=best['lev'])
        else: cur = None
        for res, cost, nonlin in cand:
            new = dict(res=res, cost=np.full((n, n), float(cost)), nl=np.ones((n, n)), ncost=np.full((n, n), float(cost)*nonlin), lev=np.full((128, 128), l))
            if cur is None: cur = new; continue
            take = new['res']+lam*new['cost'] < cur['res']+lam*cur['cost']; tk = np.kron(take, np.ones((128//n, 128//n), bool))
            cur = dict(res=np.where(take, new['res'], cur['res']), cost=np.where(take, new['cost'], cur['cost']), nl=np.where(take, 1, cur['nl']),
                       ncost=np.where(take, new['ncost'], cur['ncost']), lev=np.where(tk, l, cur['lev']))
        best = cur
    return best


def solve(c, k, options, tol):
    E = float(Z[f'{c}|t{k}|energy']); target = tol**2*E; lo, hi = -14., 4.; found = None
    b0 = tiling(c, k, options, 0.); floor = float(np.sqrt(b0['res'].sum()/E))
    if b0['res'].sum() > target: return None, floor
    for _ in range(36):
        mid = .5*(lo+hi); b = tiling(c, k, options, 10.**mid*E)
        if b['res'].sum() <= target: found = b; lo = mid
        else: hi = mid
    found = found or b0; g = Z[f'{c}|t{k}|gmax7'].reshape(128, 128); front = g >= .25*g.max()
    return dict(unknowns=float(found['cost'].sum()), leaves=float(found['nl'].sum()), deepest=int(found['lev'].max()), front_level=float(found['lev'][front].mean()),
                front_deepest=int(found['lev'][front].max()), nonlinear_share=float(found['ncost'].sum()/found['cost'].sum()), error=float(np.sqrt(found['res'].sum()/E))), floor


P3 = {l: ['poly_p3'] for l in range(3, 8)}; PANY = {l: ['poly_p1', 'poly_p2', 'poly_p3', 'poly_p5'] for l in range(3, 8)}
variants = {'(i) polynomial p3 only': P3, '(i*) polynomial, degree free per leaf (p1/p2/p3/p5)': PANY}
for k in KS: variants[f'(ii) trained decoder k={k} only'] = {l: [f'dec_k{k}'] for l in range(3, 7)}
if KS:
    variants['(ii) trained decoder only, k free per leaf'] = {l: [f'dec_k{k}' for k in KS] for l in range(3, 7)}
    variants['(iii) mix: trained decoder (k free) or polynomial p3, per leaf'] = {l: P3[l]+([f'dec_k{k}' for k in KS] if l < 7 else []) for l in range(3, 8)}
    variants['(iii*) mix: trained decoder (k free) or polynomial (degree free), per leaf'] = {l: PANY[l]+([f'dec_k{k}' for k in KS] if l < 7 else []) for l in range(3, 8)}
variants['CONTROL mix: hand-made front patch or polynomial p3, per leaf'] = {l: P3[l]+(['front_deg1_J1', 'front_deg2_J2'] if l < 6 else []) for l in range(3, 8)}
adaptive = {}
for c in [c for c in SPLIT if SPLIT[c] == 'dev']:
    adaptive[c] = {}
    for v, opt in variants.items():
        if 'CONTROL' in v and not has(c, 3, 'front_deg1_J1'): continue
        if 'CONTROL' in v and not all(f'{c}|t{k}|L5|front_deg2_J2' in Z for k in T): continue
        adaptive[c][v] = {}
        for tol in TOLS:
            rows = [solve(c, k, opt, tol) for k in T]; floor = max(f for _, f in rows)
            if any(r is None for r, _ in rows): adaptive[c][v][str(tol)] = dict(reached=False, floor=floor); continue
            rows = [r for r, _ in rows]
            d = dict(reached=True, floor=floor, unknowns=max(r['unknowns'] for r in rows), leaves=max(r['leaves'] for r in rows), deepest=max(r['deepest'] for r in rows),
                     front_deepest=max(r['front_deepest'] for r in rows), front_level=float(np.mean([r['front_level'] for r in rows])), nonlinear_share=float(np.mean([r['nonlinear_share'] for r in rows])))
            for cap in range(3, 8):                      # coarsest "deepest level" at which the target is still reachable = largest usable h_min
                rc = [solve(c, k, {l: o for l, o in opt.items() if l <= cap}, tol)[0] for k in T]
                if all(r is not None for r in rc): d.update(cap=cap, cap_unknowns=max(r['unknowns'] for r in rc), cap_nonlinear_share=float(np.mean([r['nonlinear_share'] for r in rc]))); break
            adaptive[c][v][str(tol)] = d

# ---- 3. train vs held-out gap: share of the leaf's variance the decoder leaves unexplained, pooled per level -----------------
gap = {}; GC = lambda k, split: [c for c in SPLIT if SPLIT[c] == split and has(c, 3, f'dec_k{k}')]
for k in KS:
    for l in C.LEVELS:
        for split in ['train', 'dev']:
            if not GC(k, split): continue
            for r in [f'dec_k{k}', f'enc_k{k}']:
                num = sum(Z[f'{c}|t{t}|L{l}|{r}'].sum() for c in GC(k, split) for t in T); den = sum(Z[f'{c}|t{t}|L{l}|poly_p0'].sum() for c in GC(k, split) for t in T)
                gap[f'{r}|L{l}|{split}'] = float(np.sqrt(num/den))
train = {k: json.load(open(f'{C.HERE}/out/train_k{k}.json')) for k in KS}
verify = {k: json.load(open(f'{C.HERE}/out/verify_k{k}.json')) for k in KS if os.path.exists(f'{C.HERE}/out/verify_k{k}.json')}
tangent = {k: json.load(open(f'{C.HERE}/out/tangent_k{k}.json')) for k in KS if os.path.exists(f'{C.HERE}/out/tangent_k{k}.json')}
json.dump(dict(tangent=tangent, verify=verify, uniform=uniform, adaptive=adaptive, gap=gap, split=SPLIT, ks=KS, cost=COST, label=LABEL, train={k: {a: b for a, b in v.items() if a != 'log'} | dict(final=v['log'][-1]) for k, v in train.items()},
               data=json.load(open(f'{C.HERE}/out/data_meta.json'))['kept']), open(f'{C.HERE}/out/stage0.json', 'w'), indent=1)

# ---- markdown, from the JSON only ---------------------------------------------------------------------------------------------
R = json.load(open(f'{C.HERE}/out/stage0.json')); md = []; W = md.append
pc = lambda x: f'{100*x:.2f}%' if x >= 9.95e-4 else f'{100*x:.3f}%'
devs = [c for c in R['split'] if R['split'][c] == 'dev']; trs = [c for c in R['split'] if R['split'][c] == 'train']
W('# Stage 0: trained nonlinear patches, representation only (no time stepping)\n')
W('Generated by `nonlinear/report.py` from `nonlinear/out/stage0.json`. Do not edit by hand.\n')
W('- Fields: exact spectral solutions of 2D Burgers (viscosity 0.001) on a 1024^2 cell-centre grid, cut into leaves at levels 3-6 (128, 64, 32, 16 pixels across; polynomials also at level 7).')
W('- Error: relative L2 error of the whole field rebuilt leaf by leaf; **worst over the five evolved times** t = 0.05 .. 0.25.')
W('- **Held-out** = the four development cases (never trained on). **Train** = 4 of the training cases (decoder) / 8 (baselines). The sealed test cohort was not opened.')
W('- A decoder leaf costs k + 2 numbers (latent + offset + scale). Decoder latents are fitted per leaf by Levenberg-Marquardt from the encoder guess.\n')
if R['train']:
    W('## What was trained\n'); W('| k | training cases | leaves per level (3/4/5/6) | steps | minutes | decoder weights | all weights | final normalized RMS, train leaves (L3/L4/L5/L6) | same, validation split of training cases |'); W('|---|---|---|---|---|---|---|---|---|')
    for k, t in R['train'].items():
        W(f"| {k} | {t['train_cases']} | {'/'.join(str(v) for v in t['train_leaves'].values())} | {t['steps']} | {t['minutes']:.0f} | {t['n_decoder_params']:,} | {t['n_params']:,} | {' / '.join(f'{np.sqrt(x):.4f}' for x in t['final']['train_nmse'])} | {' / '.join(f'{np.sqrt(x):.4f}' for x in t['final']['val_nmse'])} |")
    W('')
W('## Headline: unknowns needed for a target error (held-out development cases, best adaptive tiling, worst time)\n')
W('"Largest usable smallest-leaf" = the coarsest limit on the finest level at which the target can still be reached at all five times (this is the h_min that sets an explicit time step), with the unknowns that tiling needs.\n')
W('Tiling = leaves at levels 3-7 chosen per leaf to minimize unknowns at the target error (tree search with a Lagrange multiplier; 2:1 balance not enforced, so every count is an optimistic estimate, equally for all rows). Decoder leaves exist at levels 3-6 only. "not reached (floor x)" = even the finest allowed tiling stays above the target; x is the best error it can reach.\n')
for c in devs:
    W(f'### {c} (held-out)\n'); W('| representation | ' + ' | '.join(f'unknowns for {pc(t)}' for t in TOLS) + ' | ' + ' | '.join(f'largest usable smallest-leaf for {pc(t)} (unknowns then)' for t in TOLS) + ' | share of unknowns in nonlinear leaves (3% / 1% / 0.3%) |'); W('|---|' + '---|'*(2*len(TOLS)+1))
    for v, d in R['adaptive'][c].items():
        a = [f"{d[str(t)]['unknowns']:,.0f}" if d[str(t)]['reached'] else f"not reached (floor {pc(d[str(t)]['floor'])})" for t in TOLS]
        b = [f"1/{2**d[str(t)]['cap']} ({d[str(t)]['cap_unknowns']:,.0f})" if d[str(t)]['reached'] else '-' for t in TOLS]
        s = ' / '.join(f"{100*d[str(t)]['nonlinear_share']:.0f}%" if d[str(t)]['reached'] else '-' for t in TOLS)
        W(f'| {v} | ' + ' | '.join(a) + ' | ' + ' | '.join(b) + f' | {s} |')
    W('')
W('## Stop rule: does the trained decoder allow leaves at least 2x larger at equal error?\n')
W('Compared: (i) polynomial p3 only against (iii) the per-leaf mix of trained decoder and polynomial p3, and against the trained decoder alone. "YES" needs the largest usable smallest-leaf (h_min) to be at least 2x larger than for p3 at the same target error.\n')
W('| case (held-out) | target | p3: h_min (unknowns) | mix: h_min (unknowns, nonlinear share) | decoder only: h_min (unknowns) | 2x larger leaves with the mix? |'); W('|---|---|---|---|---|---|')
verdicts = []
for c in devs:
    if c.startswith('devA'): continue
    a = R['adaptive'][c].get('(i) polynomial p3 only'); b = R['adaptive'][c].get('(iii) mix: trained decoder (k free) or polynomial p3, per leaf'); o = R['adaptive'][c].get('(ii) trained decoder only, k free per leaf')
    if not b: continue
    for t in TOLS:
        x, y, w = a[str(t)], b[str(t)], o[str(t)]; ok = y['cap'] <= x['cap']-1; verdicts.append(ok)
        ws = f"1/{2**w['cap']} ({w['cap_unknowns']:,.0f})" if w['reached'] else f"not reached (floor {pc(w['floor'])})"
        W(f"| {c} | {pc(t)} | 1/{2**x['cap']} ({x['cap_unknowns']:,.0f}) | 1/{2**y['cap']} ({y['cap_unknowns']:,.0f}, {100*y['cap_nonlinear_share']:.0f}%) | {ws} | {'YES' if ok else 'no'} |")
if verdicts: W(f"\n**Stop-rule answer: {'YES' if all(verdicts) else 'NO' if not any(verdicts) else 'PARTLY'}** ({sum(verdicts)} of {len(verdicts)} case-target pairs with fronts pass).\n")
W('## Uniform tilings: error at each leaf size (worst over the five evolved times)\n')
for c in devs+trs:
    W(f"### {c} ({'held-out' if R['split'][c] == 'dev' else 'TRAIN'})\n"); W('| representation | numbers per leaf | level 3 (h=1/8) | level 4 (1/16) | level 5 (1/32) | level 6 (1/64) | level 7 (1/128) |'); W('|---|---|---|---|---|---|---|')
    for r, d in R['uniform'][c].items():
        if r.startswith('enc') and R['split'][c] != 'dev': continue
        W(f"| {R['label'][r]} | {R['cost'][r]} | " + ' | '.join(pc(d[str(l)]) if str(l) in d else '-' for l in [3, 4, 5, 6, 7]) + ' |')
    W('')
if R['gap']:
    W('## Train versus held-out gap of the decoder\n'); W('Share of the leaf-to-leaf variance (what a constant per leaf leaves behind) that the fitted decoder fails to explain, pooled over all leaves, times and cases of each split.\n')
    W('| k | split | level 3 | level 4 | level 5 | level 6 |'); W('|---|---|---|---|---|---|')
    for k in R['ks']:
        for split, name in [('train', 'train (4 training cases)'), ('dev', 'held-out (4 development cases)')]:
            if f'dec_k{k}|L3|{split}' not in R['gap']: continue
            W(f'| {k} | {name} | ' + ' | '.join(pc(R['gap'][f'dec_k{k}|L{l}|{split}']) for l in C.LEVELS) + ' |')
        W(f'| {k} | held-out, encoder guess only | ' + ' | '.join(pc(R['gap'][f'enc_k{k}|L{l}|dev']) for l in C.LEVELS) + ' |')
    W('')
    W('## Error floor of the decoder\n'); W('Best error the representation can reach when every leaf is allowed down to its finest level (decoder: level 6, h = 1/64; polynomial p3: level 7, h = 1/128), worst over the five times.\n')
    W('| case (held-out) | ' + ' | '.join(f'decoder k={k} only' for k in R['ks']) + ' | polynomial p3 only |'); W('|---|' + '---|'*(len(R['ks'])+1))
    for c in devs: W(f'| {c} | ' + ' | '.join(pc(R['adaptive'][c][f'(ii) trained decoder k={k} only']['0.003']['floor']) for k in R['ks']) + f" | {pc(R['adaptive'][c]['(i) polynomial p3 only']['0.003']['floor'])} |")
    W('')
if R['verify']:
    W('## Independent check\n'); W('`verify.py` rebuilds whole fields from the saved per-leaf (z, a, s) only, in double precision, and compares with the field directly.\n'); W('| k | case | time index | level | error rebuilt from saved latents | error from stored residuals |'); W('|---|---|---|---|---|---|')
    for k, rows in R['verify'].items():
        for r in rows: W(f"| {k} | {r['case']} | {r['time_index']} | {r['level']} | {100*r['direct']:.4f}% | {100*r['stored']:.4f}% |")
    W('')
if R['tangent']:
    W('## Pre-check for stage 1: conditioning of the decoder tangent space\n'); W('`tangent_check.py`: condition number of J = d(leaf values)/d(z, a, s) (columns scaled to unit norm) on the 64 highest-variance leaves per level of three held-out fields. A solver must invert J^T J per leaf (its condition number is the square of these).\n')
    W('| k | level | leaves | numbers per leaf | median | 90th percentile | worst | smallest numerical rank (1e-3 cut) |'); W('|---|---|---|---|---|---|---|---|')
    for k, d in R['tangent'].items():
        for l, r in d.items(): W(f"| {k} | {l} | {r['leaves']} | {r['numbers']} | {r['cond_median']:.1f} | {r['cond_p90']:.1f} | {r['cond_max']:.1f} | {r['rank_min']} |")
    W('')
notes = f'{C.HERE}/NOTES.md'
if os.path.exists(notes): W(open(notes).read())
open(f'{C.HERE}/RESULTS.md', 'w').write('\n'.join(md)+'\n'); print('\n'.join(md))
