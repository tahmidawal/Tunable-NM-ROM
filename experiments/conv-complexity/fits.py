"""Fits of the convergence / complexity study (DESIGN.md section 4, amendments A1 and A2). CPU only, no new runs.

Inputs: data/*.json (collect_sources.py, archived evidence) and, for the eight production attempts only, the accepted
inventory (A2.6): runs/<a>/archive/output/result.json, checks/gscore-<a>.json (2D) or
checks/scores-<a>-3d_first_order.json (3D) gate, checks/scores-<a>-<d>d_e0.json, checks/selfconv-<a>.json, all bound to
the same result.json sha256. Output: checks/fits.json (strict JSON; unavailable numbers are null).

    /home/tahmid/Dev/.venv/bin/python experiments/conv-complexity/fits.py
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA, CHECKS, RUNS = HERE / 'data', HERE / 'checks', HERE / 'runs'
B, SEED = 2000, 20261211
PROD = {2: ['c2oR128', 'c2oR256', 'c2oR384', 'c2oR512'], 3: ['c3fW256', 'c3fW512', 'c3fW768', 'c3fW1024']}
FAMILY = {'CC': 'central advection, Crank-Nicolson with Rannacher start (second order in space and time)',
          'UB': 'sign-upwind advection, backward Euler (first order in space and time)'}


def load(p):
    return json.loads(Path(p).read_text())


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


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


def fmed(a):
    """Median of the finite entries; NaN if none."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float('nan')


def fit_label(npts):
    return 'no admissible range' if npts == 0 else ('one point' if npts == 1 else ('two-point slope' if npts == 2 else f'{npts}-point fit'))


def clean(o):
    """Strict JSON: NaN / inf -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ------------------------------------------------------------------------------------------------------- inventory
def inventory():
    """Accepted production attempts (A2.6) with compact extracts (validity, test counts, timing); status of every attempt."""
    acc, info = {}, {}
    for dim in (2, 3):
        for a in PROD[dim]:
            files = dict(result=RUNS / a / 'archive' / 'output' / 'result.json',
                         gate=CHECKS / (f'gscore-{a}.json' if dim == 2 else f'scores-{a}-3d_first_order.json'),
                         e0=CHECKS / f'scores-{a}-{dim}d_e0.json', selfconv=CHECKS / f'selfconv-{a}.json')
            miss = [k for k, p in files.items() if not p.exists()]
            if miss:
                info[a] = dict(status='missing', missing=miss)
                continue
            sha = sha_file(files['result'])
            g, e, s = load(files['gate']), load(files['e0']), load(files['selfconv'])
            res = load(files['result'])
            cfg = res['config']
            chk = dict(gate_pass=g['gate']['status'] == 'pass', gate_bound=g.get('result_sha256') == sha,
                       e0_bound=e.get('result_sha256') == sha, e0_refs=e.get('refs') == f'{dim}d_e0',
                       selfconv_bound=s.get('result_sha256') == sha, complete=bool(res.get('complete')),
                       attempt=cfg.get('attempt') == a, production=not cfg.get('smoke') and not e.get('smoke'))
            if dim == 2:
                chk['g1a'] = bool(g['gate'].get('g1a_all_passed'))
                valid = {f"{r['setting']}|{r['run']}|{r['cohort']}|{r['case']}": bool(r['verified'] and r['finite'])
                         for r in res['rows']}
                M = {n: dict(Rp=v['Rp'], M=v['M'], rule=v['rule'], m=v['m']) for n, v in res['setup'].items() if 'Rp' in v}
                timing = None
            else:
                valid = {f"{r['setting']}|{r['rule']}|{r['spec']}|{r['case']}": bool(r['valid']) for r in res['rows']}
                M = {n: dict(Rp=v['Rp'], M=v['M'], rule=next(x['rule'] for x in cfg['settings'] if x['name'] == n))
                     for n, v in res['settings'].items()}
                timing = res['timing']
            ar = CHECKS / f'accept-{a}.json'                                   # codex-code-3 items 1-3
            if ar.exists():
                rec = load(ar)
                out_ = files['result'].parent
                chk['accept_record'] = (rec.get('result_sha256') == sha and
                                        all(sha_file(out_ / n) == h for n, h in rec['archives'].items()) and
                                        set(rec['archives']) == {p.name for p in out_.glob('W_*.npz')} and
                                        all(sha_file(HERE / v['path']) == v['sha256'] for v in rec['files'].values()))
            else:
                chk['accept_record'] = False
            ok = all(chk.values())
            info[a] = dict(status='accepted' if ok else 'rejected', checks=chk, job_id=res.get('job_id'), gpu=res.get('gpu'),
                           commit=res.get('commit'), result_sha256=sha, settings=M,
                           gate={k: g['gate'].get(k) for k in ('status', 'compared', 'expected', 'worst', 'unverified_rows')},
                           controls=g.get('controls'), invalid_rollouts=sum(not v for v in valid.values()), rollouts=len(valid))
            if ok:
                acc[a] = dict(dim=dim, valid=valid, scores=e['scores'], selfconv=s, timing=timing, settings=M,
                              gpu=res.get('gpu'), job_id=res.get('job_id'))
            del res
    return acc, info


# ------------------------------------------------------------------------------------------------------- Q1 FOM
def pareto3(pts):
    """Configurations not beaten in all of cost, median and worst (jcp-fom2d C1 definition, A2.2)."""
    out = []
    for p in pts:
        dom = any(q is not p and q['cost'] <= p['cost'] and q['median'] <= p['median'] and q['worst'] <= p['worst'] and
                  (q['cost'] < p['cost'] or q['median'] < p['median'] or q['worst'] < p['worst']) for q in pts)
        if not dom:
            out.append(p)
    return sorted(out, key=lambda p: p['cost'])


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
        dtmin = min(min(T[L]) for L in Ls)
        Lsp = [L for L in Ls if dtmin in T[L]]
        e = np.array([T[L][dtmin]['median'] for L in Lsp])
        h = 1. / np.array(Lsp, float)
        use = [i for i in range(len(Lsp)) if e[i] >= 3 * e[-1]]
        space = dict(dt=dtmin, L=Lsp, median=e.tolist(), floor_median=float(e[-1]), threshold=float(3 * e[-1]),
                     rule='meshes with median error >= 3 x the largest mesh\'s median error at the smallest dt',
                     fit_L=[Lsp[i] for i in use], label=fit_label(len(use)), p_h=slope(h[use], e[use]),
                     pairwise_p_h=pairwise(h, e))
        L2 = Ls[-2]
        eref = T[L2][min(T[L2])]['median']
        thr = 3 * eref
        dts = sorted(T[Lmax])
        et = np.array([T[Lmax][d]['median'] for d in dts])
        reg = [i for i in range(len(dts)) if et[i] >= thr]
        sens = [i for i, d in enumerate(dts) if d <= .0125]
        time = dict(L=Lmax, dt=dts, median=et.tolist(), pairwise_q=pairwise(dts, et),
                    registered=dict(rule='error >= 3 x the error at the smallest dt of the second-largest mesh',
                                    reference_mesh=L2, reference_error=float(eref), threshold=float(thr),
                                    fit_dt=[dts[i] for i in reg], label=fit_label(len(reg)), q=slope(np.array(dts)[reg], et[reg])),
                    sensitivity=dict(rule='dt <= 0.0125 (A1.5, post data)', fit_dt=[dts[i] for i in sens],
                                     label=fit_label(len(sens)), q=slope(np.array(dts)[sens], et[sens])))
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
        pts = [p for L in Ls for p in T[L].values() if p['attempt'] == main]
        fr3 = pareto3(pts)                                                     # registered (A2.2)
        e3, c3 = np.array([p['median'] for p in fr3]), np.array([p['cost'] for p in fr3])
        fr, best = [], np.inf                                                  # sensitivity (A1.5): median-only front
        for p in sorted(pts, key=lambda p: p['cost']):
            if p['median'] < best:
                fr.append(p)
                best = p['median']
        fe, fc = np.array([p['median'] for p in fr]), np.array([p['cost'] for p in fr])
        sel = (fe <= .03) & (fe >= 3e-4)
        out[f'2d|{fam}'] = dict(
            scheme=FAMILY[fam], space=space, time=time,
            alpha_per_run=dict(job=main, job_id=lad['jobs'][main], L=top, per_dt=alph,
                               median=float(np.median(list(alph.values()))),
                               range=[float(min(alph.values())), float(max(alph.values()))]),
            cost_to_accuracy=dict(
                job=main,
                registered=dict(front='not beaten in screening cost, median and worst error (jcp-fom2d C1)',
                                points=len(fr3), keys=[p['key'] for p in fr3], median=e3.tolist(), cost=c3.tolist(),
                                slope_cost_vs_error=slope(e3, c3)),
                sensitivity=dict(front='median-only front, median errors in [3e-4, 3e-2] (A1.5, post data)',
                                 points=int(sel.sum()), slope_cost_vs_error=slope(fe[sel], fc[sel]))))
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
        out[f'3d|{fam}'] = dict(scheme=FAMILY[fam.split('|')[0]], L=Li, seconds=sec, median=e.tolist(),
                                n_cases=F[str(Li[0])].get('n_cases'), pairwise_p_h=pairwise(1. / np.array(Li, float), e),
                                space_registered=dict(fit_L=[Li[i] for i in use], label=fit_label(len(use)),
                                                      p_h=slope(1. / np.array(Li, float)[use], e[use])),
                                alpha_per_run=slope([Li[i] ** 3 for i in top], [sec[i] for i in top]),
                                alpha_fit_L=[Li[i] for i in top], gpu=m3.get('gpu'),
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
        r = dict(L=[int(L) for L in Ls], cases=len(common), median=med(M).tolist(), p_h=st(M), ci=boot(M, st),
                 pairwise=pairwise(h, med(M)))
        r['flat'] = bool(r['ci'][0] is not None and r['ci'][0] >= -.1 and r['ci'][1] <= .1)
        out[f'2d|{cfg}'] = r
    m3 = load(DATA / 'rom3d_mesh.json')
    for name, byL in m3['rom'].items():
        Ls = sorted(byL, key=int)
        M = np.array([byL[L]['e'] for L in Ls]).T
        h = 1. / np.array([int(L) for L in Ls], float)
        st = lambda A, h=h: slope(h, med(A))
        r = dict(L=[int(L) for L in Ls], cases=M.shape[0], median=med(M).tolist(), p_h=st(M), ci=boot(M, st),
                 pairwise=pairwise(h, med(M)))
        r['flat'] = bool(r['ci'][0] is not None and r['ci'][0] >= -.1 and r['ci'][1] <= .1)
        out[f'3d|{name}'] = r
    return out


# ------------------------------------------------------------------------------------------------------- Q3 order
def contamination(S, tag, dt, okc):
    """Per-case contamination over the ladder's valid cases okc (A1.3, A2.3): (array or None, source, missing count)."""
    head, lev = tag.rsplit('|', 1)
    if head.startswith('fs|'):
        return np.zeros(len(okc)), 'fixed sweeps (no stopping tolerance)', 0
    key = {'prod': 'prod-tight', 'tight': 'tight-tighter', 'tighter': 'tight-tighter'}.get(lev)
    v = S['solver'].get(f'{head}|{key}', {}).get(f'{dt:.8g}') if key else None
    if v is None:
        return None, 'unmeasured', len(okc)
    arr = np.array([np.nan if v[c] is None else v[c] for c in okc], float)
    miss = int((~np.isfinite(arr)).sum())
    if miss == len(okc):
        return None, 'unmeasured', miss
    return arr, ('measured' if lev != 'tighter' else 'bounded by tight-tighter'), miss


def q3_order(acc):
    out, seen = {}, set()
    for att, A in acc.items():
        dim, sc = A['dim'], A['selfconv']
        for sname, S in sc['settings'].items():
            for tag, byd in S['time'].items():
                key = f'{dim}d|{sname}|{tag}'
                assert key not in seen, ('duplicate ladder', key)
                seen.add(key)
                dts = sorted((float(k) for k in byd), reverse=True)
                raw = [byd[f'{d:.8g}'] for d in dts]
                n = len(raw[0])
                okc = [c for c in range(n) if all(r[c] is not None and np.isfinite(r[c]) for r in raw)]
                rec = dict(dim=dim, attempt=att, dt_coarse=dts, cases_total=n, cases_valid=len(okc))
                if not okc:
                    out[key] = dict(rec, note='no valid case')
                    continue
                D = np.array([[raw[i][c] for i in range(len(dts))] for c in okc])
                C = [(contamination(S, tag, d, okc), contamination(S, tag, d / 2, okc)) for d in dts]

                def qual(idx):
                    md = med(D[idx])
                    ok, cont = [], []
                    for i, ((c1, _, _), (c2, _, _)) in enumerate(C):
                        if c1 is None or c2 is None:
                            cont.append(None)
                            continue
                        m1, m2 = fmed(c1[idx]), fmed(c2[idx])
                        if not (np.isfinite(m1) and np.isfinite(m2)):           # an endpoint unmeasured in this sample
                            cont.append(None)
                            continue
                        c = max(m1, m2)
                        cont.append(c)
                        if md[i] >= 10 * c:
                            ok.append(i)
                    return md, ok, cont

                allidx = np.arange(len(okc))
                md, ok, cont = qual(allidx)
                dd = np.array(dts)
                rng = np.random.default_rng(SEED)
                bv, short = [], 0
                for _ in range(B):                                            # joint bootstrap, requalified (A2.4)
                    idx = rng.integers(0, len(okc), len(okc))
                    m_, o_, _ = qual(idx)
                    if len(o_) >= 2:
                        bv.append(slope(dd[o_], m_[o_]))
                    else:
                        short += 1
                bv = [x for x in bv if np.isfinite(x)]
                rec.update(median_d=md.tolist(),
                           pair_order_median=[float(np.median(np.log2(D[:, i] / D[:, i + 1]))) for i in range(len(dts) - 1)],
                           contamination=cont, contamination_source=[f'{a[1]}/{b[1]}' if a[1] != b[1] else a[1] for a, b in C],
                           contamination_missing_cases=[a[2] + b[2] for a, b in C],
                           qualified=[i in ok for i in range(len(dts))], qualified_pairs=[dts[i] for i in ok],
                           ratio_to_threshold=[None if c is None or c == 0 else float(md[i] / (10 * c)) for i, c in enumerate(cont)],
                           pair_order_all_qualified=[bool(i in ok and i + 1 in ok) for i in range(len(dts) - 1)],
                           solver_limited_pairs=[dts[i] for i in range(len(dts)) if cont[i] is not None and i not in ok],
                           unmeasured_pairs=[dts[i] for i in range(len(dts)) if cont[i] is None],
                           bootstrap_insufficient_fraction=short / B)
                if len(ok) >= 2:
                    rec.update(q=slope(dd[ok], md[ok]), label=fit_label(len(ok)),
                               ci=[float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5))] if bv else [None, None])
                else:
                    rec.update(q=None, ci=[None, None], label='insufficient qualified pairs')
                out[key] = rec
        for sname, S in sc['settings'].items():
            for tag, byd in S.get('fs_vs_adaptive', {}).items():
                out[f'{dim}d|{sname}|fs_vs_adaptive|{tag}'] = {
                    k: dict(median=fmed([x for x in v if x is not None]), worst=float(np.nanmax([np.nan if x is None else x for x in v])),
                            label='method difference (fixed sweeps vs adaptive LSPG-tight), not contamination')
                    for k, v in byd.items()}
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


def new_scores(acc, dim):
    """{arm: {dt: {case: e}}} from the accepted attempts' E0 scores, driver-valid rollouts only (A2.3)."""
    arms = defaultdict(lambda: defaultdict(dict))
    used, excluded, detail = [], defaultdict(int), []
    for att, A in acc.items():
        if A['dim'] != dim:
            continue
        used.append(att)
        for k, v in A['scores'].items():
            assert k in A['valid'], ('score without a result row', att, k)
            p = k.split('|')
            if dim == 2:
                e = v['ST']['worst']
                if p[5].startswith('rule='):
                    arm, d, case = f'{p[0]}|{p[1]}|{p[2]}|{p[4]}|{p[5]}', p[3], f'{p[6]}|{p[7]}'
                else:
                    arm, d, case = f'{p[0]}|{p[1]}|{p[2]}|{p[4]}', p[3], f'{p[5]}|{p[6]}'
            else:
                e = v['ref']['worst']
                if p[2] == 'vendor':
                    continue
                if p[2] == 'fs':
                    arm, d = f'{p[0]}|fs|{p[3]}|{p[5]}', p[4]
                else:
                    arm, d = f'{p[0]}|{p[3]}|{p[4]}|{p[6]}', p[5]
                case = p[-1]
            if not A['valid'][k]:
                excluded[arm] += 1
                detail.append(dict(attempt=att, arm=arm, dt=float(d), case=case))
                continue
            d = f'{float(d):.10g}'
            assert case not in arms[arm][d], ('duplicate observation', dim, arm, d, case)
            arms[arm][d][case] = e
    return arms, used, dict(excluded=dict(excluded), detail=detail)


def q4_floor(acc):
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
                                        time_converged_registered=bool(abs(np.median(v16) - np.median(v8)) < .01 * np.median(v16)),
                                        anchor_distance_median=d_anc, residual_time_error_est=d_anc / 3.,
                                        residual_time_error_rel_floor=float(d_anc / 3. / np.median(v16)),
                                        residual_label='conditional Richardson estimate d/3 (assumes asymptotic second order)',
                                        per_case=a[f16])
    for dim, ws in (('2d', ('R128', 'R256', 'R384', 'R512')), ('3d', ('W256', 'W512', 'W768', 'W1024'))):
        fl = [floors[f'{dim}|{w}'] for w in ws if f'{dim}|{w}' in floors]
        cases = sorted(set.intersection(*[set(x['per_case']) for x in fl]))
        M = np.array([[x['per_case'][c] for x in fl] for c in cases])
        R = np.array([x['Rp'] for x in fl], float)
        st = lambda A, R=R: slope(R, med(A))
        mm = med(M)
        rec = dict(Rp=R.tolist(), median=mm.tolist(), rate=st(M), ci=boot(M, st), pairwise=pairwise(R, mm), cases=len(cases),
                   monotone_decreasing=bool(np.all(np.diff(mm) < 0)),
                   label="conditional on each setting's test count M and quadrature rule (A1.6, A2.7)")
        imin = int(np.argmin(mm))
        rec['Rp_min'] = float(R[imin])
        if 1 <= imin < len(R) - 1:
            st2 = lambda A, imin=imin, R=R: slope(R[:imin + 1], med(A)[:imin + 1])
            rec.update(rate_up_to_min=st2(M), ci_up_to_min=boot(M, st2), up_to_min_label='descriptive (range chosen at the minimum)')
        out[f'{dim}|width_rate'] = rec
    out['floors'] = {k: {kk: vv for kk, vv in v.items() if kk != 'per_case'} for k, v in floors.items()}
    n2, u2, x2 = new_scores(acc, 2)
    n3, u3, x3 = new_scores(acc, 3)
    out['total'] = {'2d': dict(archived=table(r2), archived_label='all scored cases (validity not archived in score files)',
                               new=table(n2), attempts=u2, new_excluded_invalid=x2),
                    '3d': dict(archived=table(r3), archived_label='all scored cases (validity not archived in score files)',
                               new=table(n3), attempts=u3, new_excluded_invalid=x3)}
    rep = {}
    for dim, A, N in (('2d', r2, n2), ('3d', r3, n3)):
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
def q5_cost(acc):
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
        out[f'3d|{name}'] = dict(L=[int(L) for L in Ls], seconds=v, alpha=slope(n, v), pairwise=pairwise(n, v),
                                 contract=m3['label'])
    k = load(DATA / 'kernels.json')
    out['kernels_vs_Rp'] = dict(d2=k['kernels_2d'], d3=k['kernels_3d'],
                                bootstrap='p1-scaling contract: 10000 resamples, seed 20261017 (jcp-p1-scaling/p1stats.py)')
    dtc, skipped = {}, {}
    for att, A in acc.items():                                          # cost against steps: 3D panels (A1.7, A2.5)
        if A['dim'] != 3:
            continue
        for label, panel in A['timing'].items():
            if not label.startswith('setting|'):
                continue
            if not panel.get('valid'):
                skipped[f'{att}|{label}'] = 'invalid panel'
                continue
            pts = defaultdict(dict)

            def add(subj, secs):
                sname, rule, path, *rest = subj.split('|')
                if path != 'fs':
                    return
                sc, dt, K = rest
                arm = f'{sname}|fs|{sc}|{K}'
                assert float(dt) not in pts[arm], ('duplicate timing subject', subj)
                pts[arm][float(dt)] = secs
            by = defaultdict(list)
            for inv in panel['invocations']:
                by[inv['B']].append(inv['tB'])
            for subj, ts in by.items():
                add(subj, float(np.median(ts)))
            add(panel['A'], float(np.median([.5 * (x['tA1'] + x['tA2']) for x in panel['invocations']])))
            for arm, m in pts.items():
                assert arm not in dtc, ('duplicate timing arm', arm)
                dts = sorted(m)
                steps = [round(.25 / d) for d in dts]
                dtc[arm] = dict(dt=dts, steps=steps, median_seconds=[m[d] for d in dts],
                                exponent_vs_steps=slope(steps, [m[d] for d in dts]),
                                pairwise=pairwise(steps, [m[d] for d in dts]), gpu=A['gpu'], job_id=A['job_id'],
                                A_subject=panel['A'],
                                label='end-to-end query (projection, adaptive start, sweeps, decode on the scoring lattice); '
                                      'B subjects: median tB; A subject: median of (tA1+tA2)/2 over all invocations')
    out['cost_vs_dt_3d'] = dtc
    out['cost_vs_dt_3d_skipped'] = skipped
    out['test_counts'] = {a: A['settings'] for a, A in acc.items()}
    return out


# ------------------------------------------------------------------------------------------------------- Q6 quadrature
def q6_quad(acc):
    out = {}
    for att, A in acc.items():
        if A['dim'] != 2:
            continue
        for sname, S in A['selfconv']['settings'].items():
            if not S.get('quad'):
                continue
            key = f'2d|{sname}'
            assert key not in out, ('duplicate quadrature panel', key)
            qr = S['quad_run']
            rules = sorted(qr['rules'], key=lambda r: qr['rules'][r])
            raw = [S['quad']['to_finest'][r] for r in rules[:-1]]
            okc = [c for c in range(len(raw[0])) if all(r[c] is not None and np.isfinite(r[c]) for r in raw)]
            m = [qr['rules'][r] for r in rules[:-1]]
            rec = dict(attempt=att, run=qr, rules=rules, m=m, finest=qr['finest'], cases_total=len(raw[0]), cases_valid=len(okc))
            cons = {}
            for k, v in S['quad']['consecutive'].items():
                a_ = np.array([np.nan if v[c] is None else v[c] for c in okc], float)      # common population (codex-code-3 item 7)
                cons[k] = dict(median=fmed(a_), worst=float(np.nanmax(a_)) if np.isfinite(a_).any() else None,
                               cases=int(np.isfinite(a_).sum()))
            rec['consecutive'] = cons
            if okc:
                D = np.array([[r[c] for r in raw] for c in okc])
                st = lambda X, m=m: slope(m, med(X))
                rec.update(median_to_finest=med(D).tolist(), worst_to_finest=D.max(0).tolist(), slope_vs_m=st(D),
                           ci=boot(D, st), pairwise=pairwise(m, med(D)))
            else:
                rec['note'] = 'no case valid in every rule'
            out[key] = rec
    q = load(DATA / 'quadrature.json')['p1e']                           # archived P1e evidence (A2.7)
    arch = {}
    for dim in ('2d', '3d'):
        blocks = q[dim].items() if dim == '2d' else [('', q['3d'])]
        for w, b in blocks:
            pairs = sorted({k for r in b['rows'] for k in r['dist']})
            judged = q[f'{dim}_judged'][w] if dim == '2d' else q['3d_judged']
            ent = {}
            for pr in pairs:
                v = np.array([r['dist'][pr] for r in b['rows'] if pr in r['dist']], float)
                r1, r2 = pr.split('|')
                lab = (lambda r: b['rules'][{'main': 'deployed', 'qp': 'finer', 'qpp': 'check'}.get(r, r)]) if dim == '2d' else (lambda r: r)
                ent[pr] = dict(rules=[lab(r1), lab(r2)], m=[b['m'][r1], b['m'][r2]], cases=len(v), median=fmed(v),
                               worst=float(v.max()), rollout_bar=judged[pr]['rollout_bar'], worst_rho=judged[pr]['worst_rho'])
            arch[f'{dim}|{w or "W" + str(q["3d"]["Rp"])}'] = ent
    out['archived_p1e'] = dict(label='archived P1e quadrature check (jcp-p1-scaling); rollout_bar = registered pass flag',
                               pairs=arch)
    return out


def main():
    acc, info = inventory()
    res = dict(inventory=info, accepted=list(acc), final=len(acc) == 8,
               q1_fom=q1_fom(), q2_mesh=q2_mesh(), q3_order=q3_order(acc), q4_floor=q4_floor(acc), q5_cost=q5_cost(acc),
               q6_quad=q6_quad(acc), bootstrap=dict(B=B, seed=SEED), sources=load(DATA / 'SOURCES.json'))
    (CHECKS / 'fits.json').write_text(json.dumps(clean(res), indent=1, sort_keys=True, allow_nan=False) + '\n')
    print('wrote', CHECKS / 'fits.json', 'accepted', list(acc), {a: v['status'] for a, v in info.items()})


if __name__ == '__main__':
    main()
