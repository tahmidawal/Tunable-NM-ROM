"""Registered fits. Slope, pairwise and serialization helpers from conv-complexity/fits.py."""
import math, json, numpy as np
from pathlib import Path
from accept import verify, CHECK
from score import WIDTHS, STEPS, RULES
from selfconv import compute
B, SEED = 2000, 20261211
PROD = ["val01","lad01","mod01","cost01","nat01"]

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


def med(a, axis=0):
    return np.median(np.asarray(a, float), axis=axis)

def fit_label(npts):
    return 'no admissible range' if npts == 0 else ('one point' if npts == 1 else ('two-point slope' if npts == 2 else f'{npts}-point fit'))


def clean(o):
    """Strict JSON: NaN / inf -> None, numpy scalars -> Python."""
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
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



def summary(Y):
    return dict(median=med(Y), worst=np.max(Y, axis=0), above=np.sum(Y>.01, axis=0))


def fit(x, Y, contam=None, admissible=None):
    """Paired case bootstrap, vectorizing A2.4 requalification at both endpoints."""
    x, Y = np.asarray(x, float), np.asarray(Y, float)
    assert Y.ndim == 2 and Y.shape[1] == len(x) and (Y>0).all() and np.isfinite(Y).all()
    rng = np.random.default_rng(SEED)
    idx = np.vstack([np.arange(len(Y)), rng.integers(0, len(Y), (B,len(Y)))])
    m = med(Y[idx], axis=1)
    keep = np.ones_like(m, dtype=bool)
    extra = {}
    if admissible is not None:
        keep &= admissible
    if contam is not None:
        c = med(contam[idx], axis=1)
        limit = 10*np.maximum(c[:, :-1], c[:, 1:])
        keep &= m >= limit
        extra.update(contamination=c[0], threshold=limit[0],
                     median_case_order=med(np.log2(Y[:, :-1]/Y[:, 1:])))
    count = keep.sum(1)
    dx = np.log(x)-(keep @ np.log(x)/np.maximum(count, 1))[:, None]
    dx[~keep] = 0
    qualified = count>=2
    vals = (dx*np.log(m)).sum(1)[qualified]/(dx**2).sum(1)[qualified]
    mask = keep[0]
    rate = slope(x[mask], m[0, mask])
    if qualified[0]:
        assert abs(rate-vals[0]) < 1e-10
        vals = vals[1:]
    return dict(x=x, median=m[0], slope=rate, ci=np.percentile(vals,[2.5,97.5]) if len(vals) else [None,None],
                pairwise=pairwise(x,m[0]), qualified=mask, label=fit_label(count[0]),
                insufficient=1-len(vals)/B, cases=len(Y), **extra)


def matrix(rows, labels, group='scores'):
    return np.array([[max(row[group][l]) for l in labels] for row in rows])


def classical(r):
    rows = r['rows']
    N = np.array(r['grids'][:-1])
    S = np.array(r['solver_steps'])
    gap = matrix(rows, ['time_gap'])[:, 0]
    result = dict(tail=np.max([row['tail'] for row in rows], axis=(0,2)),
                  time_gap=med(gap), uncertainty=med(gap)/3, N=N, S=S)
    for solver in ('fft', 'fd'):
        out = {}
        for quantity, labels, x in [
                ('space', [f'space_{solver}_{n}_128' for n in N], 1/N),
                ('time', [f'time_{solver}_32_{s}' for s in S], r['T']/S),
                ('half', [f'half_{solver}_32_{s}' for s in S], r['T']/S)]:
            y = matrix(rows, labels)
            out[quantity] = {**fit(x,y), **summary(y)}
        result[solver] = out
    return result


def reduced(r, cases):
    rows = r['rows']
    N = np.array([16,32,64])
    Y = matrix(rows, list(map(str,N)), 'native')
    mesh = {**fit(1/N,Y), **summary(Y), 'N':N}
    mesh['flat'] = np.max(abs(mesh['ci'])) <= .1
    widths, floor, time = [], [], {}
    for w in WIDTHS:
        D, C, A = [np.array([c[str(w)][k] for c in cases]) for k in ('time','contamination','anchor')]
        time[w] = fit(r['T']/np.array(STEPS[:-1]), D, C)
        e = matrix(rows, [f'{w}_36_{s}_1' for s in STEPS])
        y = e[:, -1]
        floor.append(y)
        change = abs(med(y)-med(e[:, -2]))/med(y)
        solver = med(C[:, -1])/med(y)
        widths.append(dict(w=w, tests=r['settings'][f'{w}_36']['M'], change=change,
                           error_by_steps=med(e), solver=solver, anchor=med(A), residual=med(A)/3/med(y),
                           passed=change<.01 and solver<.01, **summary(y)))
    E = np.array(floor).T
    mask = np.array([x['passed'] for x in widths])
    a = np.array(r['test'])[:, 0]
    perturb = E[:, -1]*np.sqrt(1+a*a)/a
    width = dict(rows=widths, rate=fit(WIDTHS,E), qualified=fit(WIDTHS,E,admissible=mask),
                 perturbation=summary(perturb))
    points = [r['settings'][f'16_{b}']['m'] for b in RULES]
    adj, finest = [np.array([c['quad'][k] for c in cases]) for k in ('adjacent','finest')]
    error = matrix(rows, [f'16_{q}_128_1' for q in RULES])
    quad = dict(m=points, b=RULES, adjacent=med(adj), error=summary(error),
                finest={**fit(points[:-1],finest), **summary(finest)})
    return mesh, time, width, quad


def cost(r):
    rows = r['rows']
    out = {}
    for axis, grid in [('n', [(n,32) for n in r['grids']]), ('steps', [(32,s) for s in r['solver_steps']])]:
        x = [n**4 if axis=='n' else s for n,s in grid]
        info = {}
        for name in ('fft','fd','model'):
            ids = [f'{name}_{n}_{s}' for n,s in grid]
            times = np.array([[row['timings'][l] for l in ids] for row in rows])
            errors = np.array([[row['scores'][l] for l in ids] for row in rows])
            fields = ['complete','evolve','decode'] if name=='model' else ['complete']
            for j, field in enumerate(fields):
                y = med(times[:,:,:,j],axis=2)
                info[name if j==0 else field] = dict(fit(x,y), error=summary(med(errors,axis=2)),
                                                      worst_case=y.max(0))
        out[axis] = info
    out['coarse'] = dict(seconds=med([med(x['timings']['coarse_64_32'], axis=None) for x in rows]),
                         error=summary(np.array([med(x['scores']['coarse_64_32']) for x in rows])))
    out['same_grid_ratio'] = out['n']['fft']['median'][-1]/out['n']['model']['median'][-1]
    return out


def paired(r):
    t,e = [np.array([[med(x[k][name]) for name in ('coarse','model')] for x in r['rows']])
           for k in ('timings','scores')]
    return dict(seconds=med(t), error=summary(e), coarse_faster=sum(t[:,0]<t[:,1]),
                coarse_better=sum(e[:,0]<e[:,1]), coarse_both=sum((t[:,0]<t[:,1]) & (e[:,0]<e[:,1])))


def main():
    inv, raw, paths = {}, {}, {}
    for a, panel in zip(PROD, ['validate','ladder','model','cost','native'], strict=True):
        path, r, rec = verify(a)
        record = json.loads((CHECK/f'accept-{a}.json').read_text())
        assert all(record[k]==v for k,v in rec.items()) and r['panel']==panel
        assert record['worst'] <= 1e-10 and record['compared'] and record['controls']
        assert all(v['failures']>0 for v in record['controls'].values())
        # Fail closed on a change to the complete, valid production population.
        assert not record['details'].get('invalid')
        inv[panel], raw[panel], paths[panel] = record, r, path
    assert len(set(v['job'] for v in inv.values())) == len(PROD)
    seconds = sum(x['seconds'] for x in inv.values())
    assert seconds <= 40*3600
    refmax = 0.
    for i in range(8):
        refs = [np.load(paths[p]/f'case{i}.npz')['ref'] for p in ['ladder','model','cost','native']]
        refmax = max(refmax, max(abs(refs[0]-f).max() for f in refs[1:]))
    assert refmax <= 1e-10
    bank = np.load(paths["model"]/"bank.npz")["B"]
    bankmax = max(np.max(abs(np.load(paths[p]/"bank.npz")["B"]-bank)) for p in ("cost","native"))
    assert bankmax < 1e-10
    model = raw['model']
    checks = compute(paths['model'], model)
    (CHECK/'selfconv.json').write_text(json.dumps(dict(result_sha256=inv['model']['result_sha256'], cases=checks),
                                                 indent=1, allow_nan=False)+'\n')
    q2, q3, q4, q6 = reduced(model, checks)
    val = raw['validate']
    g = val['grids']['48']
    setup = json.loads(Path('setup.json').read_text())
    params = {k:model[k] for k in ['T','seeds','family','grids','widths','steps','tolerances','reference','training',
                                    'scoring','outputs','rules','solver_steps']}
    params.update(setup, B=B, seed=SEED, cases=len(model['test']), repetitions=raw['cost']['repetitions'],
                  CI=95, score_tolerance=1e-10, threshold=10, flat=.1, timed_steps=32, timed_N=32, main_width=16,
                  test_multiplier=4, lattice=7, sample_degree=11, harmonics=2, budget=40,
                  features=list(np.load(paths['model']/'bank.npz')['B'].shape))
    result = dict(config=params, inventory=inv, seconds=seconds, hours=seconds/3600, refmax=refmax, bankmax=bankmax,
                  validation=dict(gamma=g['fit'][0], omega=g['fit'][1], target=val['target'], a=val['a'], k=val['k'],
                                  drift=g['drift'], orders=inv['validate']['details']['orders']),
                  q1=classical(raw['ladder']), q2=q2, q3=q3, q4=q4, q5=cost(raw['cost']), q6=q6,
                  native=paired(raw['native']))
    (CHECK/'fits.json').write_text(json.dumps(clean(result),indent=1,allow_nan=False)+'\n')
    print('Accepted', PROD, seconds, 'GPU-seconds')


if __name__ == '__main__':
    main()
