"""Fits of the convergence / complexity study (DESIGN.md section 4 and its amendments). CPU only, no GPU, no new runs.

Inputs: data/*.json (collect_sources.py), checks/selfconv-<attempt>.json (selfconv.py), checks/scores-<attempt>-<dim>_e0.json
(jcp-combined/score.py on this lane's archives). Output: checks/fits.json. Every number in the report comes from here.

    /home/tahmid/Dev/.venv/bin/python experiments/conv-complexity/fits.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA, CHECKS = HERE / 'data', HERE / 'checks'
B, SEED = 2000, 20261211
DT0_2D, DT0_3D = .005, .01


def load(p):
    return json.loads(Path(p).read_text())


def slope(x, y):
    """Least-squares slope of log y on log x; NaN unless there are >= 2 distinct x and every value is finite and > 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(np.unique(x)) < 2 or not (np.all(x > 0) and np.all(y > 0) and np.isfinite(x).all() and np.isfinite(y).all()):
        return float('nan')
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def pairwise(x, y):
    """Consecutive log-log slopes, x sorted as given."""
    return [float(np.log(y[i + 1] / y[i]) / np.log(x[i + 1] / x[i])) for i in range(len(x) - 1)]


def boot(M, stat, b=B, seed=SEED):
    """Case bootstrap: M is (cases, ...) ; stat(M_resampled) -> float. Returns (2.5, 97.5) percentiles."""
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    v = []
    for _ in range(b):
        s = stat(M[rng.integers(0, n, n)])
        if np.isfinite(s):
            v.append(s)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]


def med(a, axis=0):
    return np.median(np.asarray(a, float), axis=axis)


# ------------------------------------------------------------------------------------------------------- Q1 FOM
def q1_fom():
    out = {}
    lad = load(DATA / 'fom2d_ladder.json')
    for fam in ('CC', 'UB'):
        pts = lad['points'][fam]
        T = defaultdict(dict)
        for p in pts:
            _, _, L, dt, _ = p['key'].split('|')
            T[int(L[1:])][float(dt)] = p
        Ls = sorted(T)
        dtmin = min(min(T[L]) for L in Ls)
        Lsp = [L for L in Ls if dtmin in T[L]]
        e = np.array([T[L][dtmin]['median'] for L in Lsp])
        floor = e[-1]
        use = [i for i in range(len(Lsp)) if e[i] >= 3 * floor]
        h = 1. / np.array(Lsp, float)
        space = dict(dt=dtmin, L=Lsp, median=e.tolist(), floor_median=float(floor), fit_L=[Lsp[i] for i in use],
                     p_h=slope(h[use], e[use]) if len(use) >= 2 else None, pairwise_p_h=pairwise(h, e))
        Lmax = Ls[-1]
        dts = sorted(T[Lmax])
        et = np.array([T[Lmax][d]['median'] for d in dts])
        tuse = [i for i, d in enumerate(dts) if d <= .0125]              # amendment A1: asymptotic range dt <= 0.0125
        time = dict(L=Lmax, dt=dts, median=et.tolist(), fit_dt=[dts[i] for i in tuse],
                    q=slope(np.array(dts)[tuse], et[tuse]), pairwise_q=pairwise(np.array(dts), et))
        n = {L: L ** 2 for L in Ls}
        top = Ls[-3:]
        alph = {}
        for d in sorted(set.intersection(*[set(T[L]) for L in top])):
            alph[f'{d:g}'] = slope([n[L] for L in top], [T[L][d]['cost'] for L in top])
        allL = {f'{d:g}': dict(L=[L for L in Ls if d in T[L]], cost=[T[L][d]['cost'] for L in Ls if d in T[L]])
                for d in sorted(set().union(*[set(T[L]) for L in Ls]))}
        front = sorted(lad['points'][fam], key=lambda p: p['cost'])
        fr, best = [], np.inf                                          # lower envelope: cheapest config per accuracy
        for p in front:
            if p['median'] < best:
                fr.append(p)
                best = p['median']
        fe, fc = np.array([p['median'] for p in fr]), np.array([p['cost'] for p in fr])
        sel = (fe <= .03) & (fe >= 3e-4)
        out[f'2d|{fam}'] = dict(space=space, time=time,
                                alpha_per_run=dict(L=top, per_dt=alph, median=float(np.median(list(alph.values()))),
                                                   range=[float(min(alph.values())), float(max(alph.values()))]),
                                cost_by_L=allL,
                                cost_to_accuracy=dict(front=[p['key'] for p in fr], median=fe.tolist(), cost=fc.tolist(),
                                                      fit_range=[3e-4, .03],
                                                      slope_cost_vs_error=slope(fe[sel], fc[sel]) if sel.sum() >= 2 else None))
    ref = load(DATA / 'fom_ref_orders.json')
    for dim in ('2', '3'):
        for kind in ('ST', 'S'):
            rows = [r for r in ref['cases'][dim] if r['kind'] == kind]
            pc = np.array([np.median(r['p']) for r in rows])
            allp = np.concatenate([r['p'] for r in rows])
            out[f'{dim}d|E0-{kind}'] = dict(cases=len(rows), levels=rows[0]['levels'] if rows else None,
                                           median_of_case_medians=float(np.median(pc)),
                                           range_case_medians=[float(pc.min()), float(pc.max())],
                                           range_all_times=[float(allp.min()), float(allp.max())],
                                           ci_median=boot(pc[:, None], lambda m: float(np.median(m[:, 0]))))
    m3 = load(DATA / 'rom3d_mesh.json')
    for fam in ('CC|0.01', 'UB|0.01'):
        F = m3['fom'][fam]
        Ls = sorted(F, key=int)
        Li = [int(L) for L in Ls]
        sec = [F[L]['seconds_warm'] for L in Ls]
        e = [F[L]['median'] for L in Ls]
        top = [i for i, L in enumerate(Li) if L >= 128]
        out[f'3d|{fam}'] = dict(L=Li, seconds=sec, median=e, pairwise_p_h=pairwise(1. / np.array(Li, float), np.array(e)),
                                alpha_per_run=slope([Li[i] ** 3 for i in top], [sec[i] for i in top]), alpha_fit_L=[Li[i] for i in top],
                                n_cases=F[Ls[0]].get('n_cases'),
                                note='fixed dt = 0.01: the error stalls at the time-step error; no space order is fitted here')
    return out


# ------------------------------------------------------------------------------------------------------- Q2 mesh
def q2_mesh():
    out = {}
    m2 = load(DATA / 'rom2d_mesh.json')
    for cfg, byL in m2['errors'].items():
        Ls = sorted(byL, key=int)
        if len(Ls) < 2:
            out[f'2d|{cfg}'] = dict(L=[int(L) for L in Ls], note='one mesh only; no fit')
            continue
        common = sorted(set.intersection(*[set(byL[L]) for L in Ls]))
        M = np.array([[byL[L][c] for L in Ls] for c in common])
        h = 1. / np.array([int(L) for L in Ls], float)
        st = lambda A: slope(h, med(A))
        out[f'2d|{cfg}'] = dict(L=[int(L) for L in Ls], cases=len(common), median=med(M).tolist(), p_h=st(M),
                                ci=boot(M, st))
        out[f'2d|{cfg}']['flat'] = bool(out[f'2d|{cfg}']['ci'][0] >= -.1 and out[f'2d|{cfg}']['ci'][1] <= .1)
    m3 = load(DATA / 'rom3d_mesh.json')
    for name, byL in m3['rom'].items():
        Ls = sorted(byL, key=int)
        M = np.array([byL[L]['e'] for L in Ls]).T
        h = 1. / np.array([int(L) for L in Ls], float)
        st = lambda A: slope(h, med(A))
        out[f'3d|{name}'] = dict(L=[int(L) for L in Ls], cases=M.shape[0], median=med(M).tolist(), p_h=st(M), ci=boot(M, st))
        out[f'3d|{name}']['flat'] = bool(out[f'3d|{name}']['ci'][0] >= -.1 and out[f'3d|{name}']['ci'][1] <= .1)
    return out


# ------------------------------------------------------------------------------------------------------- Q3 order
def contamination(S, tag, dt):
    """Median solver contamination at step dt for a ladder tag 'form|scheme|level' (2D) / 'path|scheme|level' (3D)."""
    form_sc, lev = tag.rsplit('|', 1)
    if lev in ('prod',):
        key = f'{form_sc}|prod-tight'
    elif lev == 'tight':
        key = f'{form_sc}|tight-tighter'
    else:
        return None, 'no finer level'
    d = S['solver'].get(key, {})
    if f'{dt:.8g}' in d:
        return float(np.median(d[f'{dt:.8g}'])), 'measured'
    if d:
        return float(max(np.median(v) for v in d.values())), 'max over measured steps'
    return None, 'not measured'


def q3_order():
    out = {}
    for f in sorted(CHECKS.glob('selfconv-*.json')):
        sc = load(f)
        for sname, S in sc['settings'].items():
            for tag, byd in S['time'].items():
                dts = sorted((float(k) for k in byd), reverse=True)        # coarse step of each pair
                D = np.array([byd[f'{d:.8g}'] for d in dts]).T            # (cases, pairs)
                md = med(D)
                pair_q = [float(np.median(np.log2(D[:, i] / D[:, i + 1]))) for i in range(len(dts) - 1)]
                cont = [contamination(S, tag, d / 2) for d in dts]
                ok = [i for i in range(len(dts)) if cont[i][0] is not None and md[i] >= 10 * cont[i][0]]
                st = lambda A, ok=ok, dts=dts: slope(np.array(dts)[ok], med(A)[ok]) if len(ok) >= 2 else np.nan
                rec = dict(dim=sc['dim'], attempt=f.stem[len('selfconv-'):], dt_coarse=dts, median_d=md.tolist(),
                           pair_order_median=pair_q, contamination=[c[0] for c in cont], contamination_source=[c[1] for c in cont],
                           fit_pairs=[dts[i] for i in ok], cases=int(D.shape[0]))
                rec['q'] = st(D) if len(ok) >= 2 else None
                rec['ci'] = boot(D, st) if len(ok) >= 2 else [None, None]
                rec['solver_limited_pairs'] = [dts[i] for i in range(len(dts)) if i not in ok]
                out[f"{sc['dim']}d|{sname}|{tag}"] = rec
    return out


# ------------------------------------------------------------------------------------------------------- Q4 floor
def arm_table(arms, keyfn):
    """{arm: {dt: {case: e}}} -> per arm sorted dt, median, worst, n."""
    out = {}
    for arm, byd in arms.items():
        k = keyfn(arm)
        if k is None:
            continue
        rows = []
        for d, cases in byd.items():
            if '|' in d:
                continue
            v = np.array(list(cases.values()), float)
            rows.append((float(d), float(np.median(v)), float(v.max()), len(v)))
        rows.sort()
        out[k] = dict(dt=[r[0] for r in rows], median=[r[1] for r in rows], worst=[r[2] for r in rows], n=[r[3] for r in rows])
    return out


def new_scores(dim):
    """{arm: {dt: {case: e}}} from this lane's E0 scores (score.py output)."""
    arms = defaultdict(lambda: defaultdict(dict))
    for f in sorted(CHECKS.glob(f'scores-*-{dim}d_e0.json')):
        s = load(f)
        for k, v in s['scores'].items():
            e = (v['ST'] if dim == 2 else v['ref'])['worst']
            p = k.split('|')
            if dim == 2:                         # setting|form|scheme|dt|level[|rule=..]|coh|case
                if p[5].startswith('rule='):
                    arms[f'{p[0]}|{p[1]}|{p[2]}|{p[4]}|{p[5]}'][p[3]][f'{p[6]}|{p[7]}'] = e
                else:
                    arms[f'{p[0]}|{p[1]}|{p[2]}|{p[4]}'][p[3]][f'{p[5]}|{p[6]}'] = e
            else:                                # setting|rule|path|...|case
                if p[2] == 'vendor':
                    continue
                if p[2] == 'fs':
                    arms[f'{p[0]}|fs|{p[3]}|{p[5]}'][f'{float(p[4]):.10g}'][p[-1]] = e
                else:
                    arms[f'{p[0]}|{p[3]}|{p[4]}|{p[6]}'][f'{float(p[5]):.10g}'][p[-1]] = e
    return arms


def q4_floor():
    out = {}
    r2 = load(DATA / 'rom2d_time.json')['arms']
    r3 = load(DATA / 'rom3d_time.json')['arms']
    floors = {}
    for w in ('R128', 'R256', 'R384', 'R512'):
        a = r2.get(f'{w}|GAL|BDF2|tight', {})
        if a:
            f16, f8 = np.array(list(a['0.0003125'].values())), np.array(list(a['0.000625'].values()))
            floors[f'2d|{w}'] = dict(Rp=int(w[1:]), median=float(np.median(f16)), worst=float(f16.max()),
                                     change_vs_dt0_8=float(abs(np.median(f16) - np.median(f8)) / np.median(f16)), cases=len(f16),
                                     per_case=a['0.0003125'])
    for w in ('W256', 'W512', 'W768', 'W1024'):
        a = r3.get(f'{w}|GAL|BDF2|tight', {})
        if a:
            f16, f8 = np.array(list(a['0.000625'].values())), np.array(list(a['0.00125'].values()))
            floors[f'3d|{w}'] = dict(Rp=int(w[1:]), median=float(np.median(f16)), worst=float(f16.max()),
                                     change_vs_dt0_8=float(abs(np.median(f16) - np.median(f8)) / np.median(f16)), cases=len(f16),
                                     per_case=a['0.000625'])
    for dim, ws in (('2d', ('R128', 'R256', 'R384', 'R512')), ('3d', ('W256', 'W512', 'W768', 'W1024'))):
        fl = [floors.get(f'{dim}|{w}') for w in ws]
        fl = [x for x in fl if x]
        if len(fl) >= 2:
            cases = sorted(set.intersection(*[set(x['per_case']) for x in fl]))
            M = np.array([[x['per_case'][c] for x in fl] for c in cases])
            R = np.array([x['Rp'] for x in fl], float)
            st = lambda A, R=R: slope(R, med(A))
            out[f'{dim}|width_rate'] = dict(Rp=R.tolist(), median=med(M).tolist(), rate=st(M), ci=boot(M, st),
                                            pairwise=pairwise(R, med(M)), cases=len(cases))
            mono = [x for x in fl]
            out[f'{dim}|width_rate']['rate_up_to_min'] = None
            imin = int(np.argmin(med(M)))
            if imin >= 1:
                st2 = lambda A, R=R, imin=imin: slope(R[:imin + 1], med(A)[:imin + 1])
                out[f'{dim}|width_rate'].update(rate_up_to_min=st2(M), ci_up_to_min=boot(M, st2), Rp_min=float(R[imin]))
    out['floors'] = {k: {kk: vv for kk, vv in v.items() if kk != 'per_case'} for k, v in floors.items()}
    # total error against dt: archived grids + this lane's runs (E0)
    key2 = lambda a: a if a.split('|')[-1] in ('prod', 'tight', 'tighter') else None
    old2 = arm_table(r2, key2)
    new2 = arm_table(new_scores(2), lambda a: a)
    out['total_2d'] = dict(archived=old2, new=new2)
    old3 = arm_table(r3, lambda a: a)
    new3 = arm_table(new_scores(3), lambda a: a)
    out['total_3d'] = dict(archived=old3, new=new3)
    # reproduction controls: same arm, same dt in archive and new run
    rep = {}
    for dim, A, N in ((2, r2, new_scores(2)), (3, r3, new_scores(3))):
        for arm in N:
            if arm in A:
                for d in N[arm]:
                    dd = f'{float(d):.10g}'
                    old = A[arm].get(d) or A[arm].get(dd) or A[arm].get(f'{float(d):.8g}')
                    if old:
                        cs = sorted(set(old) & set(N[arm][d]))
                        if cs:
                            rel = max(abs(N[arm][d][c] - old[c]) / max(abs(old[c]), 1e-300) for c in cs)
                            rep[f'{dim}d|{arm}|{d}'] = dict(cases=len(cs), max_rel_diff=float(rel))
    out['reproduction'] = rep
    return out


# ------------------------------------------------------------------------------------------------------- Q5 cost
def q5_cost():
    out = {}
    m2 = load(DATA / 'rom2d_mesh.json')
    for cfg, t in m2['timing'].items():
        Ls = sorted(t['t_evolve'], key=int)
        n = [int(L) ** 2 for L in Ls]
        rec = dict(L=[int(L) for L in Ls], gpu=t.get('gpu'), verdict=t['verdict'], R=t['R'], R_ci=t['ci'])
        for stage in ('t_init', 't_evolve', 't_decode'):
            v = [t[stage][L] for L in Ls]
            rec[stage] = dict(seconds=v, alpha=slope(n, v), pairwise=pairwise(np.array(n, float), np.array(v)))
        tot = [t['t_init'][L] + t['t_evolve'][L] + t['t_decode'][L] for L in Ls]
        rec['t_query'] = dict(seconds=tot, alpha=slope(n, tot), pairwise=pairwise(np.array(n, float), np.array(tot)))
        out[f'2d|{cfg}'] = rec
    m3 = load(DATA / 'rom3d_mesh.json')
    for name, secs in m3['rom_seconds'].items():
        Ls = sorted(secs, key=int)
        n = [int(L) ** 3 for L in Ls]
        v = [secs[L] for L in Ls]
        out[f'3d|{name}'] = dict(L=[int(L) for L in Ls], seconds=v, alpha=slope(n, v),
                                 contract=m3['label'])
    k = load(DATA / 'kernels.json')
    out['kernels_vs_Rp'] = dict(d2=k['kernels_2d'], d3=k['kernels_3d'])
    return out


# ------------------------------------------------------------------------------------------------------- Q6 quadrature
def q6_quad():
    out = {}
    for f in sorted(CHECKS.glob('selfconv-*.json')):
        sc = load(f)
        for sname, S in sc['settings'].items():
            if not S.get('quad'):
                continue
            qr = S['quad_run']
            rules = sorted(qr['rules'], key=lambda r: qr['rules'][r])
            m = [qr['rules'][r] for r in rules[:-1]]
            D = np.array([S['quad']['to_finest'][r] for r in rules[:-1]]).T
            st = lambda A, m=m: slope(m, med(A))
            out[f"{sc['dim']}d|{sname}"] = dict(run=qr, rules=rules, m=m, finest=qr['finest'],
                                                 median_to_finest=med(D).tolist(), worst_to_finest=D.max(0).tolist(),
                                                 consecutive={k: float(np.median(v)) for k, v in S['quad']['consecutive'].items()},
                                                 slope_vs_m=st(D), ci=boot(D, st), cases=int(D.shape[0]))
    out['p1e_2d_R256'] = load(DATA / 'quadrature.json')['p1e'].get('2d_judged')
    return out


def main():
    res = dict(q1_fom=q1_fom(), q2_mesh=q2_mesh(), q3_order=q3_order(), q4_floor=q4_floor(), q5_cost=q5_cost(),
               q6_quad=q6_quad(), bootstrap=dict(B=B, seed=SEED), sources=load(DATA / 'SOURCES.json'))
    (CHECKS / 'fits.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print('wrote', CHECKS / 'fits.json')


if __name__ == '__main__':
    main()
