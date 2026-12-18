"""Independent replay of inventory, selections, intervals and exponents."""
from collections import Counter
import json
from pathlib import Path
import numpy as np


def read(tag):
    return json.loads(Path('checks', tag+'.json').read_text())


def replay(r, scale):
    from verify_panels import verify_menu
    expected = set(verify_menu(scale, r['panel']=='a3'))
    assert set(map(tuple, r['menu'])) == expected and len(expected) == len(r['menu'])
    rng = np.random.default_rng(2026121854)
    for row in r['rows']:
        order = []
        for side in (rng.permutation([96,100,108,120,128]) if scale else [None]):
            subset = [s for s in r['menu'] if side is None or s[1] == side]
            order.extend('_'.join(map(str, subset[j])) for j in rng.permutation(len(subset)))
        assert list(row['results']) == order


def check_match(raw, result):
    keys = sorted(raw[0])
    times = np.array([[sorted(z[k]['times'])[1][0] for k in keys] for z in raw])
    ids = np.random.default_rng(20261211).choice(6, (2000,6))
    idx = np.vstack([np.arange(6), ids])
    costs = np.median(times[idx], axis=1)
    ordered = np.argsort(costs, axis=1, kind='stable')
    checks = 0
    for window, panels in result['match'].items():
        columns = slice(3, None, 4) if window == 'output' else slice(None)
        err = np.array([[max(z[k]['scores'][1][columns]) for k in keys] for z in raw])
        median = np.median(err[idx], axis=1)
        worst = err[idx].max(axis=1)
        for panel, models in panels.items():
            classical = {j for j,key in enumerate(keys) if not key.startswith('w')}
            extra = {j for j,key in enumerate(keys) if key.startswith('delta_')}
            linear = {j for j,key in enumerate(keys) if key.startswith(('linear_','fourth_'))}
            allowed = dict(inclusive=classical,nonlinear=classical-linear,
                           original=classical-extra,delta=extra)[panel]
            for name, comp in models.items():
                target = keys.index(name)
                for rule, reported in comp.items():
                    winners = []
                    ratios = []
                    for b, order in enumerate(ordered):
                        winner = next((j for j in order if j in allowed and
                                       (rule == 'worst' or median[b,j] <= median[b,target]) and
                                       (rule == 'median' or worst[b,j] <= worst[b,target])), None)
                        winners.append(keys[winner] if winner is not None else None)
                        ratios.append(costs[b,winner]/costs[b,target] if winner is not None else np.nan)
                    count = Counter(winners[1:])
                    assert reported['winner'] == winners[0] and reported['misses'] == count.pop(None, 0)
                    assert dict(count) == reported['frequencies']
                    if winners[0]:
                        ref = np.r_[ratios[0], np.nanquantile(ratios[1:], [.025,.975])]
                        np.testing.assert_allclose(reported['ratio'], ref, atol=1e-12)
                    else:
                        assert reported['ratio'] == [None]*3
                    checks += len(idx)
    return checks


def check_scale(raw, result):
    ids = np.vstack([np.arange(3), np.random.default_rng(20261211).choice(3, (2000,3))])
    checks = 0
    accepted = []
    for (n,m),use in zip(result['grids'],result['accurate']):
        worst = max(max(z['scores'][0]) for row in raw for key,z in row.items()
                    if key.split('_')[1:3]==[str(n),str(m)])
        assert (worst<=.01)==use
        if use:
            accepted.append((n,m))
    for arm in ['real','w16']:
        group = result[arm]
        for stage, fit in group['stages'].items():
            pos = ['total', 'encode', 'solve', 'decode'].index(stage)
            y = []
            for n,m in accepted:
                key = next(k for k in raw[0] if k.startswith(f'{arm}_{n}_'))
                values = np.array([np.median([u[pos] for u in row[key]['times']]) for row in raw])
                y.append(np.median(values[ids], 1))
            slopes = np.polyfit(2*np.log([n*m for n,m in accepted]), np.log(y), 1)[0]
            np.testing.assert_allclose(fit, np.r_[slopes[0],np.quantile(slopes[1:], [.025,.975])],
                                       rtol=1e-10, atol=1e-10)
            checks += len(slopes)
    return checks


if __name__ == '__main__':
    fits = read('fits')
    counts = {}
    for tag in ['scale','match']:
        job = read(tag)['job']
        r = json.loads((Path('runs')/job['attempt']/'output/result.json').read_text())
        replay(r, tag == 'scale')
        raw = [row['results'] for row in r['rows']]
        counts[tag] = (check_scale(raw, fits['scaling']) if tag == 'scale'
                       else check_match(raw, fits['match']))
    Path('checks/replay.json').write_text(json.dumps(counts, indent=2)+'\n')
    print('Reproduced selections and slopes', counts)
