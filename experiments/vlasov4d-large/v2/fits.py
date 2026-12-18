"""Registered paired case selection and grid exponents. No comparisons across allocations."""
from collections import Counter
import json
import numpy as np
from audit import CHECK, verify
from verify_panels import write

B, SEED = 2000, 20261211
TARGET, CONFIDENCE = .01, .95


def bootstrap(n):
    return np.vstack([np.arange(n), np.random.default_rng(SEED).integers(0, n, size=(B, n))])


def interval(x):
    z = np.asarray(x)
    if not np.isfinite(z[0]):
        return [None, None, None]
    draws = z[1:][np.isfinite(z[1:])]
    return [z[0], *np.percentile(draws, [2.5, 97.5])] if len(draws) else [z[0], None, None]


def select(labels, times, errors, idx, target, eligible, rule):
    # Rows are resamples, columns are configurations in alphabetical order.
    ok = np.broadcast_to(eligible, times.shape).copy()
    for metric in rule:
        arr = errors[metric]
        ok &= arr <= arr[:, [target]]
    best = np.argmin(np.where(ok, times, np.inf), axis=1)
    valid = ok.any(1)
    ratio = np.where(valid, times[idx, best]/times[:, target], np.nan)
    counts = Counter(labels[i] for i in best[1:][valid[1:]])
    winner = labels[best[0]] if valid[0] else None
    out = dict(winner=winner, ratio=interval(ratio), misses=int((~valid[1:]).sum()),
               frequencies=dict(counts.most_common()))
    if valid[0]:
        j = best[0]
        out.update(ms=times[0, j], median=errors['median'][0, j], worst=errors['worst'][0, j])
    return out


def summary(r):
    keys = sorted(r['rows'][0]['results'])
    times = np.array([[case['results'][k]['times'] for k in keys] for case in r['rows']])*1000
    e = np.array([[case['results'][k]['scores'][0] for k in keys] for case in r['rows']])
    assert np.all(np.isfinite(e))
    return keys, times, e


def heldout(r, gate, ref):
    keys, times, err = summary(r)
    ids = bootstrap(len(times))
    refgap = max(c['peaks']['fine']+c['time'] for c in ref['cases'])
    t = np.median(times, 2)
    med = np.median(t[ids], 1)
    out = dict(menu=keys, cells={}, match={}, diagnostics={}, refgap=refgap)
    for j, key in enumerate(keys):
        rates = [case[key] for case in gate['physics']]
        out['diagnostics'][key] = dict(rate=np.median([c['rate'] for c in rates], 0),
              rate_gap=np.max([c['discrepancy'] for c in rates], 0),
              drift=np.max([c['drift'] for c in rates], 0),
              flags=sum(c['flag'] for c in rates))
        out['cells'][key] = dict(ms=med[0, j], cost_ci=interval(med[:, j, 0]),
                                outliers=int((times[:, j, :, 0] > 3*t[:, j, None, 0]).sum()))
    for window, start, step in [('dense', 0, 1), ('output', 3, 4)]:
        peak = err[:, :, start::step].max(2)
        boot = peak[ids]
        e = dict(median=np.median(boot, 1), worst=np.max(boot, 1))
        for j, key in enumerate(keys):
            out['cells'][key][window] = dict(median=interval(e['median'][:, j]),
                worst=interval(e['worst'][:, j]), over=int((peak[:, j] > TARGET).sum()))
        out['match'][window] = {}
        nonlinear = ('fft','real','fd')
        linear = ('linear','fourth')
        if r.get('panel')=='a3':
            panels = [('inclusive',nonlinear+linear+('delta',)),('nonlinear',nonlinear+('delta',)),
                      ('original',nonlinear+linear),('delta',('delta',))]
        else:
            panels = [('inclusive',nonlinear+linear),('nonlinear',nonlinear)]
        for menu,methods in panels:
            eligible = np.array([k.split('_')[0] in methods for k in keys])
            rows = {}
            for target, key in enumerate(keys):
                if not key.startswith('w'):
                    continue
                rows[key] = {}
                for name, rule in [('median', ['median']), ('worst', ['worst']),
                                   ('joint', ['median', 'worst'])]:
                    z = select(keys, med[:, :, 0], e, np.arange(len(ids)), target, eligible, rule)
                    if z['winner']:
                        z['close'] = bool(min(e[u][0, target]-z[u] for u in rule) <= refgap)
                    rows[key][name] = z
            out['match'][window][menu] = rows
    return out


def exponent(t, points):
    # Every row uses the same set of registered sides.
    x = np.log(points)
    d = x-x.mean()
    return (np.log(t)@d)/(d@d)


def scaling(r):
    labels, times, err = summary(r)
    ids = bootstrap(len(times))
    t = np.median(times, 2)
    med = np.median(t[ids], 1)
    grids = [(96,120),(100,120),(108,128),(120,128),(128,144)]
    js = {arm:[labels.index(f'{arm}_{x}_{v}_{s}') for x,v in grids]
          for arm,s in [('real',16),('w16',48)]}
    points = np.array([(x*v)**2 for x,v in grids])
    use = np.all([err[:,j].max((0,2))<=TARGET for j in js.values()],0)
    out = dict(grids=grids,points=points,accurate=use)
    for arm,j in js.items():
        stages = {}
        for i,name in enumerate(r['stages']):
            z = med[:,j,i]
            if np.all(z==0) or use.sum()<3:
                continue
            assert np.all(z>0)
            stages[name] = interval(exponent(z[:,use],points[use]))
        peaks = err[:,j].max(-1)
        out[arm] = dict(stages=stages,ms=med[0,j],median=np.median(peaks,0),
                        worst=np.max(peaks,0),over=(peaks>TARGET).sum(0),
                        outliers=(times[...,0][:,j,:]>3*t[...,0][:,j,None]).sum((0,2)))
    return out


def load(name):
    return json.loads((CHECK/f'{name}.json').read_text())


def panel(tag):
    gate = load(tag)
    path, r, job = verify(gate['job']['attempt'])
    assert job == gate['job'] and r['panel'] == tag
    return r, gate


def main():
    r, match = panel('match')
    scale, _ = panel('scale')
    ref = load('ref')
    assert load('pilot')['qualified'] and ref['qualified']
    out = dict(bootstrap=B, seed=SEED, target=TARGET, confidence=CONFIDENCE,
               match=heldout(r, match, ref), scaling=scaling(scale))
    write('fits', out)


if __name__ == '__main__':
    main()
