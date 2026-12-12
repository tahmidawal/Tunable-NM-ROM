"""Self-convergence (Cauchy) distances of the reduced solutions in the time step, the solver level and the quadrature rule.

Reads one archived run (2D c2order or 3D c3run grid), decodes every saved output-coefficient array on the scoring lattice
through jcp-combined/score.py's independent decode path (2D: bank evaluated at the 255^2 interior nodes x = i/256; 3D:
feature rows at the 63^3 lattice x = k/64), and writes per case:

  time   for each ladder (setting, form/path, scheme, level-or-K): d(dt) = max_{k=1..5} ||u_dt(t_k) - u_{dt/2}(t_k)|| / n0
         for every consecutive pair of the halving ladder (the observed order is log2 d(dt)/d(dt/2));
  solver d_prod_tight(dt) and d_tight_tighter(dt) (same metric) where both levels exist (solver contamination);
  quad   (2D quadrature panel) distances between consecutive rules (ordered by point count) and to the finest rule;
  fs_vs_adaptive (3D, descriptive) fixed-sweep solution against the adaptive LSPG-tight solution at the same scheme/step.
A distance is None when either rollout is flagged invalid by its driver (2D verified and finite; 3D valid) and NaN when
any evolved frame is non-finite; fits.py uses the case population valid in every pair of a ladder.

n0 = ||u(t_0)|| on the scoring lattice with the same convention as score.py (2D: ||initial(256)||; 3D: interior 63^3).
CPU only (score.py imports `offline`: CPU, x64, highest precision).

    python selfconv.py --dim 2 --run <archive>/output --out checks/selfconv-<attempt>.json
    python selfconv.py --dim 3 --run <archive>/output --out checks/selfconv-<attempt>.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'jcp-combined'))
import score as SC  # noqa: E402  (imports `offline` first: CPU, x64, highest)
import numpy as np  # noqa: E402


def dist(A, B, n0):
    """max over the five evolved outputs; NaN if any frame of either trajectory is non-finite (codex-code-1 item 3)."""
    A, B = np.asarray(A), np.asarray(B)
    if not (np.isfinite(A[1:]).all() and np.isfinite(B[1:]).all()):
        return float('nan')
    return max(float(np.linalg.norm(A[k] - B[k])) / n0 for k in range(1, 6))


def valid_dist(A, B, n0, ok_a, ok_b):
    """dist() only when both rollouts are valid per the driver's own flags; otherwise None (excluded, counted)."""
    return dist(A, B, n0) if (ok_a and ok_b) else None


def halving_pairs(dts):
    """Consecutive (dt, dt/2) pairs present in a ladder, coarse to fine."""
    s = sorted(dts, reverse=True)
    return [(a, b) for a, b in zip(s, s[1:]) if abs(a / b - 2.) < 1e-9]


def gauss_m(rule):
    m = re.fullmatch(r'gauss(\d+)', rule)
    assert m, rule
    return int(m.group(1)) ** 2


def two_d(run):
    res = json.loads((run / 'result.json').read_text())
    assert res.get('complete'), 'run not complete'
    Rps = [res['setup'][s['name']]['Rp'] for s in res['config']['settings']]
    Q, G = SC.bank2d(max(Rps))
    phys = {coh: np.asarray(v['physical']) for coh, v in res['cohorts'].items()}
    okrow = {(r['setting'], r['run'], f"{r['cohort']}|{r['case']}"): bool(r['verified'] and r['finite']) for r in res['rows']}
    out = dict(dim=2, run=str(run), job_id=res.get('job_id'), gpu=res.get('gpu'), commit=res.get('commit'), settings={})
    for s in res['config']['settings']:
        z = np.load(run / f"W_{s['name']}.npz")
        W, keys, cases = z['W'], [str(k) for k in z['runs']], [str(c) for c in z['cases']]
        assert W.shape[:2] == (len(cases), len(keys)), 'archive shape does not match its case/run lists'
        assert all((s['name'], k, c) in okrow for k in keys for c in cases), 'archive entry without a result row'
        parsed = []
        for k in keys:
            p = k.split('|')
            parsed.append(dict(form=p[0], scheme=p[1], dt=float(p[2]), level=p[3],
                               rule=p[4][5:] if len(p) > 4 else None))
        lad = defaultdict(dict)                    # (form, scheme, level) -> {dt: run index}
        quad = {}                                  # rule -> run index
        for i, q in enumerate(parsed):
            if q['rule'] is None:
                lad[(q['form'], q['scheme'], q['level'])][q['dt']] = i
            else:
                quad[q['rule']] = i
                qrun = (q['form'], q['scheme'], q['dt'], q['level'])
        S = dict(Rp=int(s['Rp']), rule=s['rule'], cases=cases, time={}, solver={}, quad={})
        for ci, ck in enumerate(cases):
            coh, c = ck.split('|')
            n0 = float(np.linalg.norm(Q.e.initial(256, phys[coh][int(c)])))
            U = {}
            dec = lambda i: U.setdefault(i, SC.decode2d(G, W[ci, i]))
            ok = lambda i: okrow[(s['name'], keys[i], ck)]
            vd = lambda i, j: valid_dist(dec(i), dec(j), n0, ok(i), ok(j)) if (ok(i) and ok(j)) else None
            for (form, sc, lev), dd in lad.items():
                tag = f'{form}|{sc}|{lev}'
                for a, b in halving_pairs(dd):
                    S['time'].setdefault(tag, {}).setdefault(f'{a:.8g}', []).append(vd(dd[a], dd[b]))
            for (form, sc), _ in {(f, s_): 0 for f, s_, _ in lad}.items():
                levs = {lev: lad[(form, sc, lev)] for f_, s_, lev in lad if (f_, s_) == (form, sc)}
                for l1, l2 in (('prod', 'tight'), ('tight', 'tighter')):
                    if l1 in levs and l2 in levs:
                        for dt in sorted(set(levs[l1]) & set(levs[l2])):
                            S['solver'].setdefault(f'{form}|{sc}|{l1}-{l2}', {}).setdefault(f'{dt:.8g}', []).append(
                                vd(levs[l1][dt], levs[l2][dt]))
            if quad:
                rules = sorted(quad, key=gauss_m)
                fin = rules[-1]
                for r1, r2 in zip(rules, rules[1:]):
                    S['quad'].setdefault('consecutive', {}).setdefault(f'{r1}->{r2}', []).append(vd(quad[r1], quad[r2]))
                for r1 in rules[:-1]:
                    S['quad'].setdefault('to_finest', {}).setdefault(r1, []).append(vd(quad[r1], quad[fin]))
            U.clear()
        if quad:
            S['quad_run'] = dict(form=qrun[0], scheme=qrun[1], dt=qrun[2], level=qrun[3],
                                 rules={r: gauss_m(r) for r in quad}, finest=max(quad, key=gauss_m))
        out['settings'][s['name']] = S
    return out


def three_d(run):
    import c3common as C3
    res = json.loads((run / 'result.json').read_text())
    assert res.get('complete'), 'run not complete'
    cfg = res['config']
    tab = C3.C.table(cfg['cohort_seed'], cfg['cohort_count'])
    cases = cfg.get('case_subset') or list(range(cfg['cohort_count']))
    i65 = C3.lattice65_index(65)
    X65 = np.stack(np.meshgrid(*(np.arange(1, 64) / 64.,) * 3, indexing='ij'), -1).reshape(-1, 3)
    n0 = {j: float(np.linalg.norm(np.asarray(C3.C.initial_interior(65, tab, j))[i65])) for j in cases}
    Wz = np.load(run / f"W_{res['mode']}.npz")
    okrow = {(r['setting'], r['rule'], r['spec'], int(r['case'])): bool(r['valid']) for r in res['rows']}
    for key in Wz.files:                           # case alignment of every trajectory, once (codex-code-1 item 13)
        if key.startswith(('w0|', 'cases|')):
            continue
        assert [int(x) for x in Wz[f'cases|{key}']] == list(cases), ('case ids differ from the cohort plan', key)
        assert Wz[key].shape[:2] == (len(cases), 6), key
    G = {}
    for s in cfg['settings']:
        bk = C3.load_bank(s['bank'])
        G[s['name']] = np.asarray(C3.TB.feature_rows(bk['params'], bk['T'][:, :int(s['Rp'])], X65))
    lad = defaultdict(dict)                        # (setting, rule, path, scheme, level-or-K) -> {dt: key}
    for key in Wz.files:
        if key.startswith(('w0|', 'cases|')):
            continue
        sname, rule, spec = key.split('|', 2)
        p = spec.split('|')
        if p[0] == 'vendor':
            continue
        if p[0] == 'fs':                           # fs|scheme|dt|K
            lad[(sname, rule, 'fs', p[1], p[3])][float(p[2])] = key
        else:                                      # ad|form|scheme|dt|level
            lad[(sname, rule, f'ad-{p[1]}', p[2], p[4])][float(p[3])] = key
    out = dict(dim=3, run=str(run), job_id=res.get('job_id'), gpu=res.get('gpu'), commit=res.get('commit'), settings={})
    for (sname, rule, path, sc, lev), dd in lad.items():
        S = out['settings'].setdefault(sname, dict(rule=rule, cases=cases, time={}, solver={}))
        spec_of = lambda key: key.split('|', 2)[2]
        for a, b in halving_pairs(dd):
            A, B = Wz[dd[a]], Wz[dd[b]]
            S['time'].setdefault(f'{path}|{sc}|{lev}', {})[f'{a:.8g}'] = [
                valid_dist(A[ci] @ G[sname], B[ci] @ G[sname], n0[j], okrow[(sname, rule, spec_of(dd[a]), j)],
                           okrow[(sname, rule, spec_of(dd[b]), j)]) for ci, j in enumerate(cases)]
    spec_of = lambda key: key.split('|', 2)[2]
    for (sname, rule, path, sc, lev), dd in lad.items():
        S = out['settings'][sname]
        # solver: tight vs tighter (adaptive LSPG path)
        if path.startswith('ad') and lev == 'tight' and (sname, rule, path, sc, 'tighter') in lad:
            d2 = lad[(sname, rule, path, sc, 'tighter')]
            for dt in sorted(set(dd) & set(d2)):
                A, B = Wz[dd[dt]], Wz[d2[dt]]
                S['solver'].setdefault(f'{path}|{sc}|tight-tighter', {})[f'{dt:.8g}'] = [
                    valid_dist(A[ci] @ G[sname], B[ci] @ G[sname], n0[j], okrow[(sname, rule, spec_of(dd[dt]), j)],
                               okrow[(sname, rule, spec_of(d2[dt]), j)]) for ci, j in enumerate(cases)]
        # descriptive: fixed-sweep solution against the adaptive LSPG-tight solution, same scheme and step
        if path == 'fs' and (sname, rule, 'ad-LSPG', sc, 'tight') in lad:
            d2 = lad[(sname, rule, 'ad-LSPG', sc, 'tight')]
            for dt in sorted(set(dd) & set(d2)):
                A, B = Wz[dd[dt]], Wz[d2[dt]]
                S.setdefault('fs_vs_adaptive', {}).setdefault(f'{sc}|{lev}', {})[f'{dt:.8g}'] = [
                    valid_dist(A[ci] @ G[sname], B[ci] @ G[sname], n0[j], okrow[(sname, rule, spec_of(dd[dt]), j)],
                               okrow[(sname, rule, spec_of(d2[dt]), j)]) for ci, j in enumerate(cases)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, choices=(2, 3), required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run = Path(a.run)
    o = two_d(run) if a.dim == 2 else three_d(run)
    o['result_sha256'] = SC.sha_file(run / 'result.json')         # binds this file to the gated result (A2.6)
    Path(a.out).write_text(json.dumps(o, indent=1) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
