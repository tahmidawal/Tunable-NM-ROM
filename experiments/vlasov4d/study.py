"""Registered panels. References and learned weights are regenerated per allocation."""
from pathlib import Path
from functools import partial
import time

import bank as b
import vp
import jax
import jax.numpy as j
import numpy as np

OUT = Path('output')
NS = (16, 32, 48, 64)
TS = (16, 32, 64, 128)
SOLVERS = ('fft', 'fd')
REPS = 3


def plan():
    # Unique run keys like conv-complexity/c2order.py. Reuse the finest rule.
    runs = [(r, 36, s, l) for r in b.WIDTHS for s in b.STEPS for l in (0, 1)]
    runs += [(16, q, 128, 1) for q in b.RULES[:-1]]
    assert len(set(runs)) == len(runs)
    return runs


def key(spec):
    return '_'.join(map(str, spec))


@jax.jit
def tails(f):
    n = f.shape[-1]
    axes = tuple(range(1, 5))
    norm = j.sum(f*f, axis=axes)
    h = abs(j.fft.fftfreq(n)*n) >= 3*n/8
    def one(a):
        coeff = j.moveaxis(j.fft.fft(f, axis=a), a, -1)
        spec = j.sum(abs(coeff)**2, axis=(1, 2, 3))
        return spec, j.sqrt((spec@h.astype(j.float64))/(n*norm))
    return jax.tree.map(lambda *x: j.stack(x), *[one(a) for a in axes])


def ladder(a, k, truth, data, row):
    spectra, tail = tails(truth)
    data['spectra'] = np.asarray(spectra)
    row['tail'] = np.asarray(tail)
    norm = vp.restrict(vp.initial(16, a))
    data['space64'] = np.asarray(vp.restrict(vp.solve(64, a, k, 128)))
    scores = {}
    def compare(name, left, right):
        scores[name] = np.asarray(vp.errors(data[left], data[right], norm))
    compare('time_gap', 'space64', 'ref')
    for solver in SOLVERS:
        for n in NS[:-1]:
            label = f'{solver}_{n}_128'
            data[label] = np.asarray(vp.restrict(vp.solve(n, a, k, 128, solver=='fd')))
            compare('space_'+label, label, 'space64')
        for s in TS+(256,):
            label = f'{solver}_32_{s}'
            if s != 128:
                data[label] = np.asarray(vp.restrict(vp.solve(32, a, k, s, solver=='fd')))
        for s in TS:
            label = f'{solver}_32_{s}'
            compare('time_'+label, label, f'{solver}_32_256')
            compare('half_'+label, label, f'{solver}_32_{2*s}')
    row['scores'] = scores


@jax.jit
def native(truth, B, X, V, W, init):
    n = len(X)
    f = truth.reshape(4, n, n)
    # Independent offline re-score needs only all in-plane coefficients and
    # the length of the orthogonal component. No subtraction of large norms.
    proj = (X.T @ f)/n
    residual = j.linalg.norm((f-X@proj).reshape(4, -1), axis=1)
    u = jax.vmap(lambda w: b.decode(B, X, V, w))(W)
    return proj, residual, vp.errors(u, f, init)


def model(a, k, truth, data, row, B, operators):
    init = vp.restrict(vp.initial(16, a))
    X, V = b.tables(8, 16)
    row.update(solvers={}, scores={}, native={})
    for spec in plan():
        r, q, s, l = spec
        W, residual, it = b.evolve(operators[r, q], a, k, s, b.TOLS[l])
        data[key(spec)] = np.asarray(W)
        row['solvers'][key(spec)] = [float(residual), int(it)]
        u = jax.vmap(b.decode, (None, None, None, 0))(B[:, :, :r], X, V, W)
        row['scores'][key(spec)] = np.asarray(vp.errors(u.reshape(4, 8, 8, 16, 16), data['ref'], init))
    for n in (16, 32, 64):
        st = 64//n
        proj, residual, score = native(truth[:, ::st, ::st, ::st, ::st], B, *b.tables(n),
                                       data['16_36_512_1'], vp.initial(n, a))
        data['proj'+str(n)], data['res'+str(n)] = map(np.asarray, (proj, residual))
        row['native'][str(n)] = np.asarray(score)


def prolongation():
    # Real cardinal trigonometric interpolation with split Nyquist.
    delta = 2*np.pi*(np.arange(64)[:, None]/64-np.arange(16)/16)
    return (1+2*sum(np.cos(i*delta) for i in range(1, 8))+np.cos(8*delta))/16


@jax.jit
def prolong(f, P):
    for _ in range(4):
        f = j.tensordot(f, P, axes=(0, 1))
    return f


def burn():
    x = j.ones((1536, 1536), j.float64)
    (x@x).block_until_ready()
    end = time.perf_counter()+.16
    while time.perf_counter() < end:
        (x@x).block_until_ready()


def block(fn):
    """Warm, burn in, measure, retain evidence of every invocation."""
    fn()
    burn()
    times, samples = [], []
    for _ in range(REPS):
        sample, seconds = fn()
        samples.append(sample)
        times.append(seconds)
    return times, samples


def cost(a, k, data, row, B, operators):
    ref = data['ref'][-1:]
    init = vp.restrict(vp.initial(16, a))
    P = j.asarray(prolongation())
    row.update(timings={}, scores={}, solvers={})
    ops = jax.device_put(operators[16, 36])
    a, k = jax.device_put((a, k))
    schedule = [(n, 32) for n in NS]+[(32, s) for s in TS if s != 32]
    for n, s in schedule:
        X, V = jax.device_put(b.tables(n))
        for name in SOLVERS+('model',)+(('coarse',) if n==64 else ()):
            label = f'{name}_{n}_{s}'

            def invoke():
                t0 = time.perf_counter()
                if name == 'model':
                    W, err, it = jax.block_until_ready(b.evolve(ops, a, k, s, b.TOLS[0]))
                    t1 = time.perf_counter()
                    field = b.decode(B, X, V, W[-1]).block_until_ready()
                    t2 = time.perf_counter()
                    secs = [t2-t0, t1-t0, t2-t1]
                    stats = (np.asarray(W), float(err), int(it))
                else:
                    f = vp.solve(16 if name=='coarse' else n, a, k, s, name=='fd', frames=1)
                    field = (prolong(f[0], P) if name=='coarse' else f[0]).block_until_ready()
                    secs = [time.perf_counter()-t0]
                    stats = None
                sample = vp.restrict(field.reshape((n,)*4))[None]
                return (np.asarray(sample), stats, float(vp.errors(sample, ref, init)[0])), secs

            times, samples = block(invoke)
            row['timings'][label] = times
            row['scores'][label] = [z[2] for z in samples]
            data[label] = np.stack([z[0][0] for z in samples])
            if name == 'model':
                data['W_'+label] = np.stack([z[1][0] for z in samples])
                row['solvers'][label] = [z[1][1:] for z in samples]



def paired(a, k, truth, data, row, B, operators):
    """A1. Score full native fields of the very same calls, outside the timer."""
    P = j.asarray(prolongation())
    X, V = jax.device_put(b.tables(64))
    a, k = jax.device_put((a, k))
    norm = j.linalg.norm(vp.initial(64, a))
    ref = truth[-1]
    flat = ref.reshape(4096, 4096)
    coeff = (X.T@flat)/4096
    data.update(ref2=np.asarray(j.sum(ref**2)), adj=np.asarray(prolong(ref, P.T)),
                modes=np.asarray(coeff), orth=np.asarray(j.linalg.norm(flat-X@coeff)))
    row.update(scores={}, timings={})

    def baseline():
        start = time.perf_counter()
        f = vp.solve(16, a, k, 32, False, frames=1)
        y = prolong(f[0], P).block_until_ready()
        seconds = time.perf_counter()-start
        return (np.asarray(f[0]), float(j.linalg.norm(y-ref)/norm)), seconds

    def model_call():
        start = time.perf_counter()
        W, residual, it = jax.block_until_ready(b.evolve(operators[16,36], a, k, 32, b.TOLS[0]))
        y = b.decode(B, X, V, W[-1]).block_until_ready()
        seconds = time.perf_counter()-start
        return (np.asarray(W), float(j.linalg.norm(y-flat)/norm), float(residual), int(it)), seconds

    for name, fn in [('coarse', baseline), ('model', model_call)]:
        times, samples = block(fn)
        row['timings'][name] = times
        row['scores'][name] = [s[1] for s in samples]
        data[name] = np.stack([s[0] for s in samples])
        if name == 'model':
            row['solvers'] = [s[2:] for s in samples]


def run(r):
    panel = r['panel']
    r.update(train=vp.cases('train'), test=vp.cases('test'), grids=NS, solver_steps=TS,
             widths=b.WIDTHS, rules=b.RULES, steps=b.STEPS, tolerances=b.TOLS,
             reference=[64, 256], scoring=[8, 8, 16, 16], outputs=4, rows=[])
    if panel in ('model', 'cost', 'native'):
        B, sigma = b.train()
        np.savez(OUT/'bank.npz', B=B, sigma=sigma)
        operations = {}
        r.update(training=dict(n=32, steps=128, frames=17), settings={})
        settings = sorted(set(t[:2] for t in plan())) if panel=='model' else [(16, 36)]
        for width, rule in settings:
            ops, meta = b.operators(B[:, :, :width], rule)
            operations[width, rule] = jax.device_put(ops)
            r['settings'][f'{width}_{rule}'] = meta
        B = j.asarray(B)
        print('trained, spectrum', sigma[:16], flush=True)
        if panel in ('cost', 'native'):
            r.update(repetitions=REPS, timing_stages=['complete', 'evolve', 'decode'])
    for i, (a, k) in enumerate(r['test']):
        truth = vp.solve(64, a, k, 256)
        data = dict(ref=np.asarray(vp.restrict(truth)), case=i, params=[a, k])
        row = dict(case=i)
        if panel == 'ladder':
            ladder(a, k, truth, data, row)
        elif panel == 'model':
            model(a, k, truth, data, row, B, operations)
        elif panel == 'native':
            paired(a, k, truth, data, row, B, operations)
        elif panel == 'cost':
            cost(a, k, data, row, B, operations)
        else:
            raise ValueError(panel)
        np.savez_compressed(OUT/f'case{i}.npz', **data)
        r['rows'].append(row)
        print('completed', panel, i, flush=True)


if __name__ == '__main__':
    # Synthetic samples only. No production cohort.
    assert jax.default_backend() == 'gpu'
    X, V = b.tables(16)
    B = np.random.default_rng(14).normal(size=(13, 78, 4))
    U = vp.solve(16, .02, .5, 4)
    p, z, e = native(U, B, X, V, np.eye(4), vp.initial(16, .02))
    assert np.isfinite(e).all() and p.shape == (4, 13, 256)
    assert tails(U)[1].shape == (4, 4)
    P = prolongation()
    np.testing.assert_allclose(prolong(U[0, :2, :2, :2, :2], P[:4, :2]).shape, [4]*4)
    np.testing.assert_allclose(P[::4], np.eye(16), atol=3e-15)
    print('passed native scoring, tails, interpolation and inventory', len(plan()))
