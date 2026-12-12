"""Fits of the convergence / complexity study (DESIGN.md section 4 and amendment A1). CPU only, no GPU, no new runs.

Inputs: data/*.json (collect_sources.py); for the production attempts only (A1.8): checks/selfconv-<attempt>.json
(selfconv.py), checks/scores-<attempt>-<dim>d_e0.json (jcp-combined/score.py), checks/gscore-<attempt>.json /
checks/scores-<attempt>-3d_first_order.json (G-score gates), runs/<attempt>/archive/output/result.json (3D timing panels).
Output: checks/fits.json. Every number in the report comes from here.

    /home/tahmid/Dev/.venv/bin/python experiments/conv-complexity/fits.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA, CHECKS, RUNS = HERE / 'data', HERE / 'checks', HERE / 'runs'
B, SEED = 2000, 20261211
PROD = {2: ['c2oR128', 'c2oR256', 'c2oR384', 'c2oR512'], 3: ['c3fW256', 'c3fW512', 'c3fW768', 'c3fW1024']}


def load(p):
    return json.loads(Path(p).read_text())


def slope(x, y):
    """Least-squares slope of log y on log x; NaN unless >= 2 distinct x and every value finite and > 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(np.unique(x)) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all() and (x > 0).all() and (y > 0).all()):
        return float('nan')
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def pairwise(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return [float(np.log(y[i + 1] / y[i]) / np.log(x[i + 1] / x[i])) if y[i] > 0 and y[i + 1] > 0 else float('nan')
            for i in range(len(x) - 1)]


def boot(M, stat, b=B, seed=SEED):
    """Case bootstrap of stat over the rows of M; (2.5, 97.5) percentiles of the finite resampled values."""
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    v = [s for s in (stat(M[rng.integers(0, n, n)]) for _ in range(b)) if np.isfinite(s)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]


def med(a, axis=0):
    return np.median(np.asarray(a, float), axis=axis)


def fit_label(npts):
    return 'no admissible range' if npts == 0 else ('one point' if npts == 1 else ('two-point slope' if npts == 2 else f'{npts}-point fit'))


def present(dim, pattern):
    """Production attempts whose file exists (allowlist, A1.8)."""
    return [(a, CHECKS / pattern.format(a=a)) for a in PROD[dim] if (CHECKS / pattern.format(a=a)).exists()]


# ------------------------------------------------------------------------------------------------------- Q1 FOM
def q1_fom():
    out = {}
    lad = load(DATA / 'fom2d_ladder.json')
    for fam in ('CC', 'UB'):
        T = defaultdict(dict)
        for p in lad['points'][fam]:
            _, _, L, dt, _ = p['key'].split('|')
            T[int(L[1:])][float(dt)] = p
        Ls = sorted(T)
        Lmax = Ls[-1]
        # space order, registered rule: smallest dt; meshes with median >= 3 x the median of the largest mesh at that dt
        dtmin = min(min(T[L]) for L in Ls)
        Lsp = [L for L in Ls if dtmin in T[L]]
        e = np.array([T[L][dtmin]['median'] for L in Lsp])
        h = 1. / np.array(Lsp, float)
        use = [i for i in range(len(Lsp)) if e[i] >= 3 * e[-1]]
        space = dict(dt=dtmin, L=Lsp, median=e.tolist(), floor_median=float(e[-1]), fit_L=[Lsp[i] for i in use],
                     label=fit_label(len(use)), p_h=slope(h[use], e[use]), pairwise_p_h=pairwise(h, e))
        # time order, registered rule: largest mesh; dt with error >= 3 x the error at the smallest dt of the second-largest mesh
        L2 = Ls[-2]
        thr = 3 * T[L2][min(T[L2])]['median']
        dts = sorted(T[Lmax])
        et = np.array([T[Lmax][d]['median'] for d in dts])
        reg = [i for i, d in enumerate(dts) if et[i] >= thr]
        sens = [i for i, d in enumerate(dts) if d <= .0125]                      # A1.5 sensitivity
        time = dict(L=Lmax, dt=dts, median=et.tolist(), pairwise_q=pairwise(dts, et),
                    registered=dict(rule=f'error >= 3 x {thr:.4g}', fit_dt=[dts[i] for i in reg], label=fit_label(len(reg)),
                                    q=slope(np.array(dts)[reg], et[reg])),
                    sensitivity=dict(rule='dt <= 0.0125 (A1.5, post data)', fit_dt=[dts[i] for i in sens],
                                     label=fit_label(len(sens)), q=slope(np.array(dts)[sens], et[sens])))
        # cost per run against n at fixed dt: one job only (A1.5); three largest meshes of that job
        jobs = defaultdict(set)
        for L in Ls:
            for d, p in T[L].items():
                jobs[p['attempt']].add(L)
        main = max(jobs, key=lambda j: len(jobs[j]))
        top = sorted(jobs[main])[-3:]
        alph = {}
        for d in sorted(set.intersection(*[set(T[L]) for L in top])):
            if all(T[L][d]['attempt'] == main for L in top):
                alph[f'{d:g}'] = slope([L ** 2 for L in top], [T[L][d]['cost'] for L in top])
        # cost to accuracy along the lower envelope (A1.5 sensitivity), one job only
        pts = sorted((p for L in Ls for p in T[L].values() if p['attempt'] == main), key=lambda p: p['cost'])
        fr, best = [], np.inf
        for p in pts:
            if p['median'] < best:
                fr.append(p)
                best = p['median']
        fe, fc = np.array([p['median'] for p in fr]), np.array([p['cost'] for p in fr])
        sel = (fe <= .03) & (fe >= 3e-4)
        out[f'2d|{fam}'] = dict(space=space, time=time,
                                alpha_per_run=dict(job=main, job_id=lad['jobs'][main], L=top, per_dt=alph,
                                                   median=float(np.median(list(alph.values()))),
                                                   range=[float(min(alph.values())), float(max(alph.values()))]),
                                cost_to_accuracy=dict(job=main, front=[p['key'] for p in fr], median=fe.tolist(), cost=fc.tolist(),
                                                      fit_range=[3e-4, .03], label='sensitivity (A1.5, post data)',
                                                      points=int(sel.sum()), slope_cost_vs_error=slope(fe[sel], fc[sel])))
    ref = load(DATA / 'fom_ref_orders.json')
    for dim in ('2', '3'):
        for kind in ('ST', 'S'):
            rows = [r for r in ref['cases'][dim] if r['kind'] == kind]
            pc = np.array([np.median(r['p']) for r in rows])
            allp = np.concatenate([r['p'] for r in rows])
            out[f'{dim}d|E0-{kind}'] = dict(cases=len(rows), levels=rows[0]['levels'],
                                           excluded=[x for x in ref['excluded'].get(dim, []) if x['kind'] == kind],
                                           median_of_case_medians=float(np.median(pc)),
                                           range_case_medians=[float(pc.min()), float(pc.max())],
                                           range_all_times=[float(allp.min()), float(allp.max())],
                                           ci_median=boot(pc[:, None], lambda m: float(np.median(m[:, 0]))))
    out['G2'] = {f"{g['d']}d": dict(p_true=g['p_true'], p_obs=g['p_obs'], effectivity=g['effectivity'], passed=g['pass'])
                 for g in ref['G2']}
    m3 = load(DATA / 'rom3d_mesh.json')
    for fam in ('CC|0.01', 'UB|0.01'):
        F = m3['fom'][fam]
        Li = sorted(int(L) for L in F)
        sec = [F[str(L)]['seconds_warm'] for L in Li]
        e = np.array([F[str(L)]['median'] for L in Li])
        use = [i for i in range(len(Li)) if e[i] >= 3 * e[-1]]
        top = [i for i, L in enumerate(Li) if L >= 128]
        out[f'3d|{fam}'] = dict(L=Li, seconds=sec, median=e.tolist(), n_cases=F[str(Li[0])].get('n_cases'),
                                pairwise_p_h=pairwise(1. / np.array(Li, float), e),
                                space_registered=dict(fit_L=[Li[i] for i in use], label=fit_label(len(use)),
                                                      p_h=slope(1. / np.array(Li, float)[use], e[use])),
                                alpha_per_run=slope([Li[i] ** 3 for i in top], [sec[i] for i in top]),
                                alpha_fit_L=[Li[i] for i in top], job=m3.get('gpu'),
                                note='one job (speed3d m1); fixed dt = 0.01, so the error stalls at the time-step error')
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
        st = lambda A, h=h: slope(h, med(A))
        r = dict(L=[int(L) for L in Ls], cases=len(common), median=med(M).tolist(), p_h=st(M), ci=boot(M, st))
        r['flat'] = bool(r['ci'][0] is not None and r['ci'][0] >= -.1 and r['ci'][1] <= .1)
        out[f'2d|{cfg}'] = r
    m3 = load(DATA / 'rom3d_mesh.json')
    for name, byL in m3['rom'].items():
        Ls = sorted(byL, key=int)
        M = np.array([byL[L]['e'] for L in Ls]).T
        h = 1. / np.array([int(L) for L in Ls], float)
        st = lambda A, h=h: slope(h, med(A))
        r = dict(L=[int(L) for L in Ls], cases=M.shape[0], median=med(M).tolist(), p_h=st(M), ci=boot(M, st))
        r['flat'] = bool(r['ci'][0] is not None and r['ci'][0] >= -.1 and r['ci'][1] <= .1)
        out[f'3d|{name}'] = r
    return out


# ------------------------------------------------------------------------------------------------------- Q3 order
def contamination(S, tag, dt):
    """(median contamination, source) of one ladder point (A1.3)."""
    path_form_sc, lev = tag.rsplit('|', 1)
    if path_form_sc.startswith('fs|'):
        return 0., 'fixed sweeps (no stopping tolerance)'
    key = {'prod': f'{path_form_sc}|prod-tight', 'tight': f'{path_form_sc}|tight-tighter',
           'tighter': f'{path_form_sc}|tight-tighter'}[lev]
    v = S['solver'].get(key, {}).get(f'{dt:.8g}')
    if v is None:
        return None, 'unmeasured'
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None, 'unmeasured'
    return float(np.median(v)), ('measured' if lev != 'tighter' else 'bounded by tight-tighter')


def q3_order():
    out, seen = {}, set()
    for dim in (2, 3):
        for att, f in present(dim, 'selfconv-{a}.json'):
            sc = load(f)
            for sname, S in sc['settings'].items():
                for tag, byd in S['time'].items():
                    key = f'{dim}d|{sname}|{tag}'
                    assert key not in seen, ('duplicate ladder', key)
                    seen.add(key)
                    dts = sorted((float(k) for k in byd), reverse=True)          # coarse step of each halving pair
                    raw = [byd[f'{d:.8g}'] for d in dts]
                    n = len(raw[0])
                    okc = [c for c in range(n) if all(r[c] is not None and np.isfinite(r[c]) for r in raw)]
                    D = np.array([[raw[i][c] for i in range(len(dts))] for c in okc])   # (valid cases, pairs)
                    rec = dict(dim=dim, attempt=att, dt_coarse=dts, cases_total=n, cases_valid=len(okc))
                    if len(okc) == 0:
                        out[key] = dict(rec, note='no valid case')
                        continue
                    md = med(D)
                    cont = []
                    for d in dts:
                        c1, s1 = contamination(S, tag, d)
                        c2, s2 = contamination(S, tag, d / 2)
                        cont.append((None if c1 is None or c2 is None else max(c1, c2), s1 if s1 == s2 else f'{s1}/{s2}'))
                    ok = [i for i in range(len(dts)) if cont[i][0] is not None and md[i] >= 10 * cont[i][0]]
                    st = lambda A, ok=ok, dts=dts: slope(np.array(dts)[ok], med(A)[ok]) if len(ok) >= 2 else float('nan')
                    rec.update(median_d=md.tolist(), pair_order_median=[float(np.median(np.log2(D[:, i] / D[:, i + 1])))
                                                                        for i in range(len(dts) - 1)],
                               contamination=[c[0] for c in cont], contamination_source=[c[1] for c in cont],
                               qualified_pairs=[dts[i] for i in ok],
                               solver_limited_pairs=[dts[i] for i in range(len(dts)) if cont[i][0] is not None and i not in ok],
                               unmeasured_pairs=[dts[i] for i in range(len(dts)) if cont[i][0] is None])
                    if len(ok) >= 2:
                        rec.update(q=st(D), ci=boot(D, st), label=fit_label(len(ok)))
                    else:
                        rec.update(q=None, ci=[None, None], label='insufficient qualified pairs')
                    out[key] = rec
            for sname, S in sc['settings'].items():                           # descriptive fs-vs-adaptive (3D)
                for tag, byd in S.get('fs_vs_adaptive', {}).items():
                    out[f'{dim}d|{sname}|fs_vs_adaptive|{tag}'] = {
                        k: dict(median=float(np.median([x for x in v if x is not None])),
                                worst=float(np.max([x for x in v if x is not None]))) for k, v in byd.items()}
    return out


# ------------------------------------------------------------------------------------------------------- Q4 floor
def table(arms):
    out = {}
    for arm, byd in arms.items():
        rows = []
        for d, cases in byd.items():
            v = np.array([x for x in cases.values() if x is not None], float)
            rows.append((float(d), float(np.median(v)), float(v.max()), len(v)))
        rows.sort()
        out[arm] = dict(dt=[r[0] for r in rows], median=[r[1] for r in rows], worst=[r[2] for r in rows], n=[r[3] for r in rows])
    return out


def new_scores(dim):
    """{arm: {dt(str float): {case: e}}} from this lane's production E0 scores; duplicates refused (A1.8)."""
    arms = defaultdict(lambda: defaultdict(dict))
    used = []
    for att, f in present(dim, 'scores-{a}-%dd_e0.json' % dim):
        s = load(f)
        assert s['refs'] == f'{dim}d_e0' and not s.get('smoke'), f
        used.append(att)
        for k, v in s['scores'].items():
            e = (v['ST'] if dim == 2 else v['ref'])['worst']
            p = k.split('|')
            if dim == 2:                         # setting|form|scheme|dt|level[|rule=..]|coh|case
                if p[5].startswith('rule='):
                    arm, d, case = f'{p[0]}|{p[1]}|{p[2]}|{p[4]}|{p[5]}', p[3], f'{p[6]}|{p[7]}'
                else:
                    arm, d, case = f'{p[0]}|{p[1]}|{p[2]}|{p[4]}', p[3], f'{p[5]}|{p[6]}'
            else:                                # setting|rule|path|...|case
                if p[2] == 'vendor':
                    continue
                if p[2] == 'fs':
                    arm, d = f'{p[0]}|fs|{p[3]}|{p[5]}', p[4]
                else:
                    arm, d = f'{p[0]}|{p[3]}|{p[4]}|{p[6]}', p[5]
                case = p[-1]
            d = f'{float(d):.10g}'
            assert case not in arms[arm][d], ('duplicate observation', dim, arm, d, case)
            arms[arm][d][case] = e
    return arms, used


def q4_floor():
    out = {}
    r2 = load(DATA / 'rom2d_time.json')['arms']
    r3 = load(DATA / 'rom3d_time.json')['arms']
    anc = load(DATA / 'anchors.json')['anchors']
    floors = {}
    for dim, ws, A, f16, f8 in (('2d', ('R128', 'R256', 'R384', 'R512'), r2, '0.0003125', '0.000625'),
                                ('3d', ('W256', 'W512', 'W768', 'W1024'), r3, '0.000625', '0.00125')):
        for w in ws:
            a = A.get(f'{w}|GAL|BDF2|tight', {})
            if not a:
                continue
            v16, v8 = np.array(list(a[f16].values())), np.array(list(a[f8].values()))
            d_anc = anc[dim][w]['anchor_distance_median']
            floors[f'{dim}|{w}'] = dict(Rp=int(w[1:]), median=float(np.median(v16)), worst=float(v16.max()), cases=len(v16),
                                        change_vs_coarser_anchor=float(abs(np.median(v16) - np.median(v8)) / np.median(v16)),
                                        anchor_distance_median=d_anc,
                                        residual_time_error_est=d_anc / 3.,
                                        residual_time_error_rel_floor=float(d_anc / 3. / np.median(v16)),
                                        per_case=a[f16])
    for dim, ws in (('2d', ('R128', 'R256', 'R384', 'R512')), ('3d', ('W256', 'W512', 'W768', 'W1024'))):
        fl = [floors[f'{dim}|{w}'] for w in ws if f'{dim}|{w}' in floors]
        cases = sorted(set.intersection(*[set(x['per_case']) for x in fl]))
        M = np.array([[x['per_case'][c] for x in fl] for c in cases])
        R = np.array([x['Rp'] for x in fl], float)
        st = lambda A, R=R: slope(R, med(A))
        rec = dict(Rp=R.tolist(), median=med(M).tolist(), rate=st(M), ci=boot(M, st), pairwise=pairwise(R, med(M)),
                   cases=len(cases), label='conditional on M = 4R\' and the settings\' quadrature rules (A1.6)')
        imin = int(np.argmin(med(M)))
        if 1 <= imin < len(R) - 1:
            st2 = lambda A, imin=imin, R=R: slope(R[:imin + 1], med(A)[:imin + 1])
            rec.update(rate_up_to_min=st2(M), ci_up_to_min=boot(M, st2), Rp_min=float(R[imin]))
        out[f'{dim}|width_rate'] = rec
    out['floors'] = {k: {kk: vv for kk, vv in v.items() if kk != 'per_case'} for k, v in floors.items()}
    n2, u2 = new_scores(2)
    n3, u3 = new_scores(3)
    out['total'] = {'2d': dict(archived=table(r2), new=table(n2), attempts=u2),
                    '3d': dict(archived=table(r3), new=table(n3), attempts=u3)}
    rep = {}
    for dim, A, N in (('2d', r2, n2), ('3d', r3, n3)):                       # reproduction: identical (arm, dt) only
        for arm, byd in N.items():
            if arm not in A:
                continue
            old = {f'{float(d):.10g}': v for d, v in A[arm].items()}
            for d, cases in byd.items():
                if d in old:
                    cs = sorted(set(old[d]) & set(cases))
                    rel = [abs(cases[c] - old[d][c]) / abs(old[d][c]) for c in cs if old[d][c]]
                    rep[f'{dim}|{arm}|{d}'] = dict(cases_new=len(cases), cases_archived=len(old[d]), cases_common=len(cs),
                                                   max_rel_diff=float(max(rel)) if rel else None)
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
            rec[stage] = dict(seconds=v, alpha=slope(n, v), pairwise=pairwise(n, v))
        tot = [t['t_init'][L] + t['t_evolve'][L] + t['t_decode'][L] for L in Ls]
        rec['sum_of_stage_medians'] = dict(seconds=tot, alpha=slope(n, tot), pairwise=pairwise(n, tot),
                                           label='sum of stage medians, not a measured complete-query latency (A1.7)')
        out[f'2d|{cfg}'] = rec
    m3 = load(DATA / 'rom3d_mesh.json')
    for name, secs in m3['rom_seconds'].items():
        Ls = sorted(secs, key=int)
        n = [int(L) ** 3 for L in Ls]
        v = [secs[L] for L in Ls]
        out[f'3d|{name}'] = dict(L=[int(L) for L in Ls], seconds=v, alpha=slope(n, v), contract=m3['label'])
    k = load(DATA / 'kernels.json')
    out['kernels_vs_Rp'] = dict(d2=k['kernels_2d'], d3=k['kernels_3d'])
    dtc = {}                                                                 # cost against dt: 3D timing panels (A1.7)
    for att in PROD[3]:
        p = RUNS / att / 'archive' / 'output' / 'result.json'
        if not p.exists():
            continue
        res = load(p)
        for label, panel in res['timing'].items():
            if not label.startswith('setting|'):
                continue
            by = defaultdict(list)
            for inv in panel['invocations']:
                by[inv['B']].append(inv['tB'])
            pts = defaultdict(dict)
            for subj, ts in by.items():
                sname, rule, path, *rest = subj.split('|')
                if path != 'fs':
                    continue
                sc, dt, K = rest
                pts[f'{sname}|fs|{sc}|{K}'][float(dt)] = float(np.median(ts))
            for arm, m in pts.items():
                dts = sorted(m)
                steps = [round(.25 / d) for d in dts]
                dtc[arm] = dict(dt=dts, steps=steps, median_seconds=[m[d] for d in dts],
                                exponent_vs_steps=slope(steps, [m[d] for d in dts]), panel_valid=panel.get('valid'),
                                gpu=res.get('gpu'), job_id=res.get('job_id'))
    out['cost_vs_dt_3d'] = dtc
    return out


# ------------------------------------------------------------------------------------------------------- Q6 quadrature
def q6_quad():
    out = {}
    for att, f in present(2, 'selfconv-{a}.json'):
        sc = load(f)
        for sname, S in sc['settings'].items():
            if not S.get('quad'):
                continue
            qr = S['quad_run']
            rules = sorted(qr['rules'], key=lambda r: qr['rules'][r])
            raw = [S['quad']['to_finest'][r] for r in rules[:-1]]
            okc = [c for c in range(len(raw[0])) if all(r[c] is not None and np.isfinite(r[c]) for r in raw)]
            D = np.array([[r[c] for r in raw] for c in okc])
            m = [qr['rules'][r] for r in rules[:-1]]
            st = lambda A, m=m: slope(m, med(A))
            out[f'2d|{sname}'] = dict(attempt=att, run=qr, rules=rules, m=m, finest=qr['finest'], cases_valid=len(okc),
                                      median_to_finest=med(D).tolist(), worst_to_finest=D.max(0).tolist(),
                                      consecutive={k: float(np.median([x for x in v if x is not None]))
                                                   for k, v in S['quad']['consecutive'].items()},
                                      slope_vs_m=st(D), ci=boot(D, st), pairwise=pairwise(m, med(D)))
    return out


def gates():
    g = {}
    for att, f in present(2, 'gscore-{a}.json'):
        x = load(f)
        g[att] = dict(status=x['gate']['status'], compared=x['gate']['compared'], worst=x['gate']['worst'],
                      g1a=x['gate']['g1a_all_passed'], unverified_rows=x['gate']['unverified_rows'], controls=x['controls'])
    for att, f in present(3, 'scores-{a}-3d_first_order.json'):
        x = load(f)
        g[att] = dict(status=x['gate']['status'], compared=x['gate'].get('compared'), worst=x['gate'].get('worst'),
                      controls=x['controls'])
    return g


def main():
    res = dict(q1_fom=q1_fom(), q2_mesh=q2_mesh(), q3_order=q3_order(), q4_floor=q4_floor(), q5_cost=q5_cost(),
               q6_quad=q6_quad(), gates=gates(), bootstrap=dict(B=B, seed=SEED), sources=load(DATA / 'SOURCES.json'))
    (CHECKS / 'fits.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print('wrote', CHECKS / 'fits.json')


if __name__ == '__main__':
    main()
