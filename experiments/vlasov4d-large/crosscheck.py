"""Independent replay of inventory, selections, intervals and exponents."""
from collections import Counter
import json
from pathlib import Path
import numpy as np


def read(tag):
    return json.loads(Path('checks', tag+'.json').read_text())


def replay(r, scale):
    expected = set()
    if scale:
        for n in (64, 72, 80, 96, 112):
            for method, steps in [('fft', 192), ('linear', 192), ('w64', 1152)]:
                expected.add((method, n, n, steps))
    else:
        for x, v, steps in [(48, 64, [192]), (64, 64, [192]), (64, 72, [192,384]),
                             (64, 80, [96,144,192,240,288,384,576]),
                             (64, 88, [192,288,384]), (64, 96, [144,192,240,288,384,576]),
                             (72, 96, [192,384]), (80, 96, [192,384,576])]:
            expected.update(('fft', x, v, s) for s in steps)
        expected.update([('fd',64,80,192), ('fd',80,96,192)])
        expected.update(('linear',80,96,s) for s in [96,144,192,240,288,384,576,1152])
        expected.update(('fourth',80,96,s) for s in [48,72,96,144,192,288])
        expected.update((f'w{w}',80,96,1152) for w in [32,48,64])
    assert set(map(tuple, r['menu'])) == expected and len(expected) == len(r['menu'])
    rng = np.random.default_rng(2026121844)
    for row in r['rows']:
        order = []
        for side in (rng.permutation([64,72,80,96,112]) if scale else [None]):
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
            allowed = {j for j, key in enumerate(keys)
                       if key.startswith(('fd_', 'fft_')) or (panel == 'inclusive' and not key.startswith('w'))}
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
    for arm, group in result.items():
        for stage, fit in group['stages'].items():
            pos = ['total', 'encode', 'solve', 'decode'].index(stage)
            y = []
            for n in group['n']:
                key = next(k for k in raw[0] if k.startswith(f'{arm}_{n}_'))
                values = np.array([np.median([u[pos] for u in row[key]['times']]) for row in raw])
                y.append(np.median(values[ids], 1))
            slopes = np.polyfit(4*np.log(group['n']), np.log(y), 1)[0]
            np.testing.assert_allclose(fit['alpha'], np.r_[slopes[0],np.quantile(slopes[1:], [.025,.975])],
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
