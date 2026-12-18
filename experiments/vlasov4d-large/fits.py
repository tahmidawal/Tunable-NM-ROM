"""Registered paired case selection and grid exponents. No comparisons across allocations."""
from collections import Counter
import json
import numpy as np
from audit import CHECK, verify
from verify_panels import write

B, SEED = 2000, 20261211
TARGET, SUFFIX, CONFIDENCE = .01, 1.5, .95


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
        for menu, methods in [('inclusive', ('fft', 'fd', 'linear', 'fourth')),
                              ('nonlinear', ('fft', 'fd'))]:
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
    out = {}
    for arm in ['fft', 'linear', 'w64']:
        js = sorted([i for i, label in enumerate(labels) if label.startswith(arm+'_')],
                    key=lambda i: int(labels[i].split('_')[1]))
        n = np.array([int(labels[j].split('_')[1]) for j in js])
        assert n.tolist() == [64, 72, 80, 96, 112]
        stages = {}
        for i, name in enumerate(r['stages']):
            z = med[:, js, i]
            if np.all(z == 0):
                continue
            assert np.all(z > 0)
            per = z[0]/n**4
            start = max(np.flatnonzero(per > SUFFIX*min(per)), default=-1)+1
            fit = dict(alpha=interval(exponent(z, n**4)))
            if len(n)-start >= 3:
                fit.update(suffix=n[start:], descriptive=exponent(z[:1, start:], n[start:]**4)[0])
            stages[name] = fit
        peaks = err[:, js].max(-1)
        out[arm] = dict(n=n, stages=stages, ms=med[0, js], median=np.median(peaks, 0),
                        worst=np.max(peaks, 0), over=(peaks > TARGET).sum(0),
                        outliers=(times[..., 0][:, js, :] > 3*t[..., 0][:, js, None]).sum((0, 2)))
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
    out = dict(bootstrap=B, seed=SEED, target=TARGET, confidence=CONFIDENCE, suffix=SUFFIX,
               match=heldout(r, match, ref), scaling=scaling(scale))
    write('fits', out)


if __name__ == '__main__':
    main()
