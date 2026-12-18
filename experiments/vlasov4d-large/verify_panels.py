"""NumPy-only independent reconstruction. No solver or neural module imports."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares

from audit import Gate, verify, sha, rescore, CHECK

WAVES = np.array([(31, 4), (4, 31), (30, -4), (-4, 30), (1, 8), (8, 1)])
WEIGHTS = Path('runs/train/output/weights.npz')


def write(tag, obj):
    CHECK.mkdir(exist_ok=True)
    path = CHECK/(tag+'.json')
    path.write_text(json.dumps(obj, indent=1, allow_nan=False, default=lambda a: a.tolist())+'\n')


def population(seed, n):
    return np.random.default_rng(seed).uniform([.000012, .49], [.000020, .51], (n, 2))


def decoder(weights, m):
    v = np.linspace(-np.pi, np.pi, m, endpoint=False)
    phase = np.outer(v, np.arange(1, 37))
    z = np.column_stack((np.cos(phase), np.sin(phase)))
    for layer in range(3):
        z = z@weights[f'w{layer}']+weights[f'b{layer}']
        if layer != 2:
            z *= expit(z)
    # Contract velocity axes in the opposite order to the GPU path.
    return (96*(z@(weights['core']@z.T))).reshape(64, 13*m*m)


def training():
    out, r, job = verify('train')
    assert r['train'] == population(2026121841, 8).tolist()
    assert r['mesh'] == [80, 96] and r['width'] == 64 and r['train_frames'] == 49
    assert r['layers'] == [72, 192, 192, 64] and r['iterations'] == [8000, 512]
    weights = dict(np.load(WEIGHTS))
    assert all(np.isfinite(v).all() for v in weights.values())
    gate = Gate()
    basis = decoder(weights, 96)/96
    gate.compare(basis@basis.T, np.eye(64))
    C = np.load(out/'codes.npz')['C']
    assert C.shape == (392, 64)
    gate.compare(C.T@C, np.diag(weights['spectrum'][:64]**2))
    for k in ('loss', 'refine'):
        gate.compare(weights[k][[0, -1]], r['objectives'][k])
    data = np.concatenate([np.load(out/f'target{i}.npz')['data'].reshape(-1, 13*96**2)
                           for i in range(0, 392, 40)])
    gate.compare(data@basis.T, C)
    scores = np.array(r['readout']).reshape(8, 49)
    codes = C.reshape(8, 49, 64)
    for i, targets in enumerate(np.split(data, 8)):
        for tag, c in [('real', codes[i]), ('swap', codes[(i+1) % 8]),
                       ('shift', np.roll(codes[i], 1, axis=0))]:
            gate.compare(np.linalg.norm(c@basis-targets, axis=1), scores[i], tag)
    report = dict(job=job, checks=gate.finish(), sha=sha(WEIGHTS),
                  objectives=r['objectives'], max_readout=scores.max())
    print(report)
    write('train', report)


def test_rule(out, r):
    basis = decoder(dict(np.load(WEIGHTS)), 96)
    tests = np.load(out/'tests.npz')
    v = np.arange(-48, 48)*np.pi/48
    phi = v[:, None]*np.arange(1, 49)
    A = np.column_stack([np.ones(96), np.sqrt(2)*np.cos(phi[:, :-1]), np.cos(phi[:, -1]),
                         np.sqrt(2)*np.sin(phi[:, :-1])])/96
    mat = (A.T@basis.reshape(64, 13, 96, 96)@A).reshape(64, -1)
    for w in r['width']:
        ids = tests[str(w)]
        M = len(ids)
        assert M % 4 == 0 and M >= 4*w and len(np.unique(ids)) == M
        power = mat[:w]**2
        tot = power.sum(0)
        np.testing.assert_allclose(power.sum(1), 1., atol=1e-9, rtol=0.)
        np.testing.assert_allclose(tot[ids], np.sort(tot)[::-1][:M], atol=1e-10, rtol=0.)
        seen = power[:, ids].sum(1).min()
        assert seen >= .98 and (M == 4*w or power[:, ids[:-4]].sum(1).min() < .98)
        for label, settings in r['settings'].items():
            width, b = map(int, label.split('_'))
            if width == w:
                assert M == settings['M'] and abs(seen-settings['seen']) < 1e-9
                assert settings['m'] == 101**2*b*b and np.isfinite(settings['condition'])


def expansion(C, basis, w=None):
    if w:
        return (C@basis[:w]).reshape(len(C), 13, -1)
    # Reconstruct the real and imaginary spatial coefficients, including partners.
    h = np.stack((C[:, 0], C[:, 0].transpose(0, 2, 1),
                  C[:, 1], C[:, 1].transpose(0, 2, 1)), axis=1).reshape(len(C), 4, -1)
    H = np.zeros((len(C), 13, h.shape[-1]))
    H[:, 1:5] = h.real/np.sqrt(2)
    H[:, 7:11] = -h.imag/np.sqrt(2)
    return H


def witness(H, n, m):
    z = np.arange(2)*2*np.pi/n
    phase = z[:, None, None]*WAVES[:, 0]+z[None, :, None]*WAVES[:, 1]
    X = np.concatenate([np.ones((2, 2, 1)), np.sqrt(2)*np.cos(phase),
                        np.sqrt(2)*np.sin(phase)], axis=-1)
    v = np.linspace(-6, 6, m, endpoint=False)[::9]
    F = np.exp(-.5*np.add.outer(v**2, v**2))/(2*np.pi)
    return F+np.einsum('ijh,thuv->tijuv', X, H.reshape(-1, 13, m, m)[:, :, ::9, ::9])


def norm(x):
    return np.sqrt(np.sum(x*x, axis=(1, 2)))


def fit(signal, a):
    t = np.arange(3, 25)*1.5
    y = signal[2:]/a

    def residual(z):
        g, w, A, B = z
        return np.exp(g*t)*(A*np.cos(w*t)+B*np.sin(w*t))-y
    opt = least_squares(residual, [-.15, 1.415, .8, .15], ftol=1e-13, xtol=1e-13, gtol=1e-13)
    assert opt.success
    return opt.x[:2]


def check_moments(gate, data, key, m):
    stats = data[key+'_stats']
    rows = data[key+'_rows']
    v = np.linspace(-6, 6, m, endpoint=False)
    kin = 72*((rows[:, 0]+rows[:, 1])@v**2)/m
    electric = .5*data[key+'_ef'].sum(1)
    other = np.stack([2*data[key+'_mode'], 144*rows[:, 0].mean(1), kin+electric,
                      12*np.sqrt(rows[:, 2].mean(1)), electric], 1)
    gate.compare(other, stats)
    return stats


def reference_rows():
    records = []
    for i in range(6):
        out, result, job = verify(f'ref{i}')
        row = result['rows'][0]
        assert row['case'] == i
        stats = np.array(row['stats'])
        rate = fit(stats[1:, 0], row['params'][0])
        samples = np.load(out/f'case{i}.npz')['sample']
        records.append(dict(sample=samples, rate=rate, init=stats[0, 1:4], row=row))
    return records


def trajectory(gate, truth, n, m, basis, width, coeff, sample, expected):
    h = expansion(coeff, basis, width)
    gate.compare(witness(h, n, m), sample)

    def distance(y):
        return np.hypot(n*norm(y-truth['proj']), truth['orth'])/truth['amp']
    gate.compare(distance(h), expected)
    gate.compare(distance(np.roll(h, 1, axis=0)), expected, 'shift')
    return h, distance


def panels(attempt):
    out, r, job = verify(attempt)
    scale = r['panel'] == 'scale'
    assert r['panel'] in ('scale', 'match')
    count = 3 if scale else 6
    assert len(r['rows']) == count and r['reps'] == 3 and r['rule'] == 256
    assert r['requested'] == (6 if scale else 24)
    assert r['weight_sha'] == sha(WEIGHTS) == sha(out.parent/'weights.npz')
    assert r['weight_sha'] == json.loads((CHECK/'train.json').read_text())['sha']
    test_rule(out, r)
    refs = reference_rows()
    params = population(2026121842, 6)
    assert len(np.unique(np.vstack([params, population(2026121840, 2),
                                    population(2026121841, 8)]).round(12), axis=0)) == 16
    gate = Gate()
    labels = ['_'.join(map(str, cfg)) for cfg in r['menu']]
    assert len(set(labels)) == len(labels) == (15 if scale else 44)
    physics, gaps = [], []
    for i, row in enumerate(r['rows']):
        assert i == row['case'] and row['params'] == params[i].tolist()
        assert refs[i]['row']['params'] == row['params'] and set(row['results']) == set(labels)
        physics.append({})
    for n, m in ([(s, s) for s in [64, 72, 80, 96, 112]] if scale else [(80, 96)]):
        basis = decoder(dict(np.load(WEIGHTS)), m)
        for i, row in enumerate(r['rows']):
            a, k = params[i]
            nxt = (i+1) % count
            truth = dict(np.load(out/f'c{i}x{n}.npz'))
            assert truth['params'].tolist() == row['params']
            # The origin is common to all interpolation lattices. A larger common
            # velocity sublattice ties the matching archive to each reference job.
            refsample = refs[i]["sample"]
            if scale:
                gate.compare(truth["sample"][:, 0, 0, 0, 0], refsample[3::4, 0, 0, 0, 0])
            else:
                gate.compare(truth["sample"][:, 0, 0, ::2, ::2], refsample[:, 0, 0, ::3, ::3])
            gate.compare(np.hypot(n*norm(truth['proj']), truth['orth']), truth['amp'])
            if not scale:
                fine = dict(np.load(out/f'fine{i}.npz'))
                other = np.load(out/f'fine{nxt}.npz')['C']
                expected = row['fine']['scores']
                assert row['fine']['solver'][0] <= 1e-10
                alt, distance = trajectory(gate, truth, n, m, basis, 64, fine['C'],
                                           fine['sample'], expected)
                gate.compare(distance(expansion(other, basis, 64)), expected, 'swap')
            for key, spec in zip(labels, r['menu']):
                arm, x, v, s = spec
                if scale and (x, v) != (n, m):
                    continue
                result = row['results'][key]
                times = np.array(result['times'])
                assert times.shape == (3, 4) and np.all(np.isfinite(times)) and (times >= 0).all()
                assert (times[:, :3] > 0).all()
                gate.compare(times[:, 0], times[:, 1:].sum(1))
                expected = np.asarray(result['scores'])
                assert expected.shape == (3, r['requested'])
                data = dict(np.load(out/f'c{i}_{key}.npz'))
                d2 = np.load(out/f'c{nxt}_{key}.npz')
                scores = rescore(data[key+'_blocks'])
                gate.compare(np.tile(scores, (3, 1)), expected)
                stats = check_moments(gate, data, key, m)
                if not scale:
                    rate = fit(stats[:, 0], a)
                    drift = abs(stats[:, 1:4]/refs[i]['init']-1).max(0)
                    err = abs(rate-refs[i]['rate'])
                    physics[i][key] = dict(rate=rate, drift=drift, discrepancy=err,
                        flag=bool(rate[0] >= 0 or max(err) > .02 or max(drift) > 1e-6))
                if arm in ('fd', 'fft'):
                    gate.compare(rescore(d2[key+'_blocks']), expected[0], 'swap')
                    gate.compare(np.roll(scores, 1), expected[0], 'shift')
                    d2.close()
                    continue
                w = int(arm[1:]) if arm.startswith('w') else None
                if w:
                    assert max(np.array(result['solver'])[:, 0]) <= r['tolerance'] == 1e-10
                stride = 4 if scale and w else 1
                C = data[key+'_C'][stride-1::stride]
                other = d2[key+'_C'][stride-1::stride]
                d2.close()
                h, distance = trajectory(gate, truth, n, m, basis, w, C,
                                         data[key+'_sample'], expected[0])
                gate.compare(distance(expansion(other, basis, w)), expected[0], 'swap')
                if not scale and w == 64:
                    gaps.append(max(n*norm(h-alt)/truth['amp']))
    report = dict(job=job, checks=gate.finish(), rates=[r['rate'] for r in refs], physics=physics, gaps=gaps)
    write(r['panel'], report)
    print(job, report['checks'])


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        training()
    else:
        panels(sys.argv[1])
