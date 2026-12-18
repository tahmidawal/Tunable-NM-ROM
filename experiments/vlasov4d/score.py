"""Independent NumPy/SciPy decoder. No simulation module imports."""
from functools import lru_cache
from math import factorial
import numpy as np
from scipy.special import eval_hermite

WIDTHS = [4, 8, 12, 16]
RULES = [14, 18, 22, 26, 30, 36]
STEPS = [16, 32, 64, 128, 256, 512]


@lru_cache(None)
def features(nx, nv):
    u, v = np.indices((nx, nx)).reshape(2, -1)*2*np.pi/nx
    phase = np.array([u, v, 2*u, 2*v, u+v, u-v])
    X = np.vstack([np.ones(nx*nx), np.sqrt(2)*np.cos(phase), np.sqrt(2)*np.sin(phase)]).T
    x = np.linspace(-6, 6, nv, endpoint=False)
    f = [eval_hermite(d, x)*np.exp(-x**2/2)/np.sqrt(np.sqrt(np.pi)*2**d*factorial(d))
         for d in range(12)]
    V = np.stack([np.kron(f[i], f[d-i]) for d in range(12) for i in range(d, -1, -1)])
    return X, V


def decode(B, W, nx=8, nv=16, projected=False):
    assert W.ndim == 2 and np.isfinite(W).all()
    X, V = features(nx, nv)
    weights = W @ B[:, :, :W.shape[1]].reshape(-1, W.shape[1]).T
    modes = weights.reshape(len(W), len(X.T), len(V)) @ V
    if projected:
        return modes
    return (X @ modes).reshape(-1, nx, nx, nv, nv)


def expected():
    ids = [f'{r}_36_{s}_{l}' for r in WIDTHS for s in STEPS for l in range(2)]
    return ids+[f'16_{q}_128_1' for q in RULES[:-1]]


def schedule():
    ids = [f'{name}_{n}_32' for name in ['model','fd','fft'] for n in (16,32,48,64)]
    return ids+[f'{name}_32_{s}' for name in ['model','fd','fft'] for s in (16,64,128)]+['coarse_64_32']


def check(out, r, gate):
    from accept import distances, init
    assert r['steps'] == STEPS and r['widths'] == WIDTHS and r['rules'] == RULES
    assert r['grids'] == [16,32,48,64] and r['solver_steps'] == STEPS[:4]
    assert r['tolerances'] == [1e-10, 1e-13] and r['reference'] == [64, 256]
    assert r['seeds'] == dict(train=2026121701, test=2026121702)
    for group in ['train', 'test']:
        params = np.random.default_rng(r['seeds'][group]).uniform([.025,.45],[.075,.55],(8,2))
        assert np.array_equal(params, r[group])
    assert len({tuple(p) for p in r['train']+r['test']}) == 16
    assert [x['case'] for x in r['rows']] == list(range(8))
    panel = r['panel']
    if panel != 'ladder':
        B = np.load(out/'bank.npz')['B']
        assert B.shape == (13, 78, 16)
        np.testing.assert_allclose(B.reshape(-1,16).T@B.reshape(-1,16), np.eye(16), atol=1e-12)
        assert r['training'] == dict(n=32, steps=128, frames=17)
        for key, meta in r['settings'].items():
            width, q = map(int, key.split('_'))
            assert len(set(meta['tests'])) == meta['M'] == 4*width and meta['m'] == 49*q*q
    rejected = []
    for i, row in enumerate(r['rows']):
        a = r['test'][i][0]
        norm = np.linalg.norm(init(a))
        d = dict(np.load(out/f'case{i}.npz'))
        after = np.load(out/f'case{(i+1)%8}.npz')
        assert int(d['case']) == i and np.array_equal(d['params'], r['test'][i])
        assert d['ref'].shape == (4, 8, 8, 16, 16) and np.isfinite(d['ref']).all()
        scores = row['scores']

        def assess(y, ref, label, swapped, shifted):
            gate.compare(distances(y, ref, norm), scores[label])
            gate.compare(distances(swapped, ref, norm), scores[label], 'swap')
            gate.compare(distances(shifted, ref, norm), scores[label], 'shift')

        if panel == 'ladder':
            spec = d['spectra']
            assert spec.shape == (4,4,64)
            band = np.abs(np.fft.fftfreq(64)) >= .375
            gate.compare(np.sqrt(spec[:, :, band].sum(2)/spec.sum(2)), row['tail'])
            pairs = {'time_gap': ('space64', 'ref')}
            for solver in ('fft', 'fd'):
                for n in (16, 32, 48):
                    name = f'{solver}_{n}_128'
                    pairs['space_'+name] = name, 'space64'
                for s in STEPS[:4]:
                    name = f'{solver}_32_{s}'
                    pairs['time_'+name] = name, f'{solver}_32_256'
                    pairs['half_'+name] = name, f'{solver}_32_{2*s}'
            assert set(scores) == set(pairs)
            for label, (u, v) in pairs.items():
                assess(d[u], d[v], label, after[u], np.roll(d[u], 1, axis=0))
        elif panel == 'model':
            assert set(scores) == set(row['solvers']) == set(expected())
            for label in expected():
                assert d[label].shape == (4, int(label.split('_')[0]))
                y = decode(B, d[label])
                assess(y, d['ref'], label, decode(B, after[label]), np.roll(y, 1, axis=0))
                if not 0 <= row['solvers'][label][0] <= r['tolerances'][int(label[-1])]:
                    rejected.append([i, label])
            for n in (16, 32, 64):
                modes = decode(B, d['16_36_512_1'], n, n, True)
                diff = modes-d['proj'+str(n)]
                # X.T X = n^2 I. Add the missing orthogonal complement exactly.
                errs = np.sqrt(n*n*(diff**2).sum((1,2))+d['res'+str(n)]**2)
                g = np.exp(-np.linspace(-6,6,n,endpoint=False)**2/2)
                norm_n = n*np.sqrt(1+a*a)*np.dot(g, g)/(2*np.pi)
                gate.compare(errs/norm_n, row['native'][str(n)])
        elif panel == 'native':
            whole_field(d, after, row, B, a, gate)
        elif panel == 'cost':
            assert set(scores) == set(row['timings']) == set(schedule()) and r['repetitions'] == 3
            for label in schedule():
                times = np.array(row['timings'][label])
                is_model = label.startswith('model')
                assert times.shape == (3, 3 if is_model else 1)
                assert np.all(times>0) and np.isfinite(times).all()
                y = d[label]
                if is_model:
                    np.testing.assert_allclose(times[:, 1:].sum(1), times[:, 0], atol=1e-14)
                    W = d['W_'+label]
                    assert W.shape == (3,4,16)
                    y = decode(B, W[:, -1])
                    np.testing.assert_allclose(y, d[label], rtol=0., atol=1e-12)
                    assert all(0 <= t[0] <= 1e-10 for t in row['solvers'][label])
                    gate.compare(distances(decode(B, after['W_'+label][:, -1]), d['ref'][-1:], norm),
                                 scores[label], 'coefficient_swap')
                    gate.compare(distances(decode(B, W[:, -2]), d['ref'][-1:], norm),
                                 scores[label], 'coefficient_shift')
                gate.compare(distances(y, d['ref'][-1:], norm), scores[label])
                gate.compare(distances(after[label], d['ref'][-1:], norm), scores[label], 'swap')
                gate.compare(distances(y, d['ref'][-2:-1], norm), scores[label], 'shift')
        else:
            raise ValueError(panel)
        after.close()
    return dict(invalid=rejected)


def whole_field(d, after, row, B, a, gate):
    from scipy.signal import resample
    P = resample(np.eye(16), 64, axis=0)
    G = P.T@P
    g = np.exp(-np.linspace(-6, 6, 64, endpoint=False)**2/2)
    norm = 64*np.sqrt(1+a*a)*np.dot(g, g)/(2*np.pi)

    def coarse(data):
        values = []
        for field in data['coarse']:
            gram = field
            for _ in range(4):
                gram = np.tensordot(gram, G, axes=(0, 0))
            sq = d['ref2']+np.vdot(field, gram-2*d['adj'])
            values.append(np.sqrt(sq)/norm)
        return values

    def model(data, t=-1):
        modes = decode(B, data['model'][:, t], 64, 64, True)
        return np.sqrt(4096*((modes-d['modes'])**2).sum((1, 2))+d['orth']**2)/norm

    assert d['coarse'].shape == (3,16,16,16,16) and d['model'].shape == (3,4,16)
    assert len(row['solvers']) == 3 and all(0 <= val[0] <= 1e-10 for val in row['solvers'])
    for name, fn in [('coarse', coarse), ('model', model)]:
        secs = np.array(row['timings'][name])
        assert secs.shape == (3,) and np.isfinite(secs).all() and (secs > 0).all()
        gate.compare(fn(d), row['scores'][name])
        gate.compare(fn(after), row['scores'][name], name+'_swap')
    gate.compare(model(d, -2), row['scores']['model'], 'model_shift')
