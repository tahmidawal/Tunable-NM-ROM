"""Paired cost, full-field scores, diagnostics and audit inputs. Adapted from v2 measure.py."""
from functools import partial
import hashlib
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np
import neural as net
import physics as p

B, CHECK_B, S, TOL = 256, 320, 1152, 1e-10
SIDES = [64, 72, 80, 96, 112]
REPS = 3


def menu(scale):
    if scale:
        return [(arm, n, n, s) for n in SIDES for arm, s in
                [('fft', 192), ('linear', 192), ('w64', S)]]
    grids = {(48, 64): [192], (64, 64): [192], (64, 72): [192, 384],
             (64, 80): [96, 144, 192, 240, 288, 384, 576],
             (64, 88): [192, 288, 384], (64, 96): [144, 192, 240, 288, 384, 576],
             (72, 96): [192, 384], p.REF: [192, 384, 576]}
    full = [('fft', x, v, s) for (x, v), counts in grids.items() for s in counts]
    full += [('fd', x, v, 192) for x, v in [(64, 80), p.REF]]
    mode = [(method, *p.REF, s) for method, counts in
            [('linear', (96, 144, 192, 240, 288, 384, 576, 1152)),
             ('fourth', (48, 72, 96, 144, 192, 288))] for s in counts]
    return full+mode+[('w'+str(w), *p.REF, S) for w in net.WIDTHS]


def label(spec):
    return '_'.join(map(str, spec))


# Linearized Vlasov around F, h is the complex amplitude in Re(h exp(i q.z)).
# Swapping both axes recovers the two partners for this symmetric initial condition.
@partial(jax.jit, static_argnames=('m', 'fourth'))
def linear_encode(a, k, m, steps, fourth):
    v = p.axes(m)[1]
    u = j.stack([x*v[:, None]+y*v for x, y in p.Q[::2]])
    l = j.asarray((p.Q[::2]**2).sum(1))[:, None, None]
    dt = p.T/steps
    K = k/p.K0
    F = p.eq(m)
    # Drift and electric kick are exact flows of the split linearized equation
    # in continuous velocity, evaluated with periodic trapezoid moments.
    phase = -1j*dt*K*u
    # Periodic spectral derivative gives zero net kick even on a truncated box.
    dv = j.fft.ifft(j.fft.fft(F)*p.frequencies(m)*(2j*j.pi/12)).real
    grad = j.stack([x*dv.T+y*dv for x, y in p.Q[::2]])
    b = 1j*dt*grad*(12/m)**2/(K*l)
    w = 1/(2-2**(1/3)) if fourth else 1.
    half = j.exp(.5*w*phase)
    mid = j.exp(.5*(1-w)*phase) if fourth else half
    return a*F*half, (half, mid, w*b, (1-2*w)*b)


@partial(jax.jit, static_argnames=('frames', 'fourth'))
def linear_solve(g, op, count, frames, fourth):
    half, mid, b, c = op

    def kick(z, amount):
        return z+amount*z.sum((1, 2), keepdims=True)

    def step(_, z):
        z = kick(z, b)
        if fourth:
            z = kick(kick(z*mid, c)*mid, b)
        return z*(half*half)

    def block(z, _):
        z = jax.lax.fori_loop(0, count, step, z)
        return z, z*j.conj(half)
    return jax.lax.scan(block, g, None, length=frames)[1]


@jax.jit
def linear_decode(X, F, coeff):
    def decode(h):
        a, b = h
        modes = j.stack([a, a.T, b, b.T]).reshape(4, -1)
        return X@j.concatenate([modes.real, -modes.imag])/np.sqrt(2)+F
    return jax.lax.map(decode, coeff)


@jax.jit
def model_decode(tables, C):
    return jax.lax.map(lambda w: net.decode(tables, w), C)


@jax.jit
def interpolate(frames, A, B):
    return jax.lax.map(lambda f: p.prolong(f, A, B), frames)


def evaluation_matrix(n, dst):
    if n <= dst:
        return p.interpolation(n, dst)
    # Evaluation of the reference Fourier series on the requested coarse lattice.
    delta = 2*np.pi*(np.arange(dst)[:, None]/dst-np.arange(n)/n)
    return j.asarray((1+2*sum(np.cos(i*delta) for i in range(1, n//2))
                      +np.cos(n//2*delta))/n)


@jax.jit
def compress(truth, X):
    def one(f):
        n, m = len(f), f.shape[-1]
        g = (f-p.eq(m)).reshape(n*n, m*m)
        proj = (X.T@g)/(n*n)
        return proj, j.linalg.norm(g-X@proj), j.linalg.norm(g)
    return jax.lax.map(one, truth)


@jax.jit
def assess(output, truth, k):
    def one(pair):
        f, ref = pair
        e, blocks = p.score(f, ref)
        stats, rho, mean, sq = p.diagnostics(f, k)
        n = len(f)
        # An independent Parseval check for the electric energy and signal.
        freq = j.fft.fftfreq(n)*n
        h = freq.at[n//2].set(0.)
        spectrum = j.fft.fft2(rho, norm='forward')
        lap = (freq[:, None]**2+freq**2).at[0, 0].set(1.)
        ef = abs(spectrum)**2*(h[:, None]**2+h**2)/(k/p.K0*lap)**2
        rows = j.stack([mean.mean(0), mean.mean(1), sq.mean(1)])
        witness = f[:2, :2, ::9, ::9]
        return e, blocks, stats, rows, ef.sum(1), spectrum[31, 4].real, witness
    return jax.lax.map(one, (output.reshape(truth.shape), truth))


def burn():
    x = j.ones((1536, 1536), j.float64)
    (x@x).block_until_ready()
    end = time.perf_counter()+.2
    while time.perf_counter() < end:
        (x@x).block_until_ready()


def prepare(r, weights, scale):
    settings = [(64, B)] if scale else [(w, B) for w in net.WIDTHS]+[(64, CHECK_B)]
    ops, tests = {}, {}
    r['settings'] = {}
    for w, b in settings:
        idx, coverage = net.select(weights, w)
        operators, meta = net.operators(weights, w, b, (idx, coverage))
        r['settings'][f'{w}_{b}'] = meta
        tests[str(w)] = idx
        ops[w, b] = jax.device_put(operators)
        print('assembled', w, b, meta, flush=True)
    np.savez(p.OUT/'tests.npz', **tests)
    return ops


def query(spec, dest, frames, weights, ops, a, k):
    arm, n, m, steps = spec
    assert steps % frames == 0
    model = arm.startswith('w')
    linear = arm in ('linear', 'fourth')
    fourth = arm == 'fourth'
    if model:
        w = int(arm[1:])
        cold, *system = ops[w, B]
        tables = net.decode_data(weights, n, m, w)
        assert steps % p.FRAMES == p.FRAMES % frames == 0
    elif linear:
        X = j.asarray(net.space(n)[0][:, [1, 2, 3, 4, 7, 8, 9, 10]])
        F = p.eq(m).reshape(-1)
    elif (n, m) != dest:
        A, D = p.maps((n, m), dest)

    def invoke():
        C = stats = None
        t0 = time.perf_counter()
        if model:
            c0 = net.encode(cold, a).block_until_ready()
            t1 = time.perf_counter()
            C, err, it = jax.block_until_ready(net.evolve(system, c0, k, steps, TOL))
            t2 = time.perf_counter()
            y = model_decode(tables, C[p.FRAMES//frames-1::p.FRAMES//frames]).block_until_ready()
            t3 = time.perf_counter()
            stats = [float(err), int(it)]
        elif linear:
            g, op = jax.block_until_ready(linear_encode(a, k, m, steps, fourth))
            t1 = time.perf_counter()
            C = linear_solve(g, op, steps//frames, frames, fourth).block_until_ready()
            t2 = time.perf_counter()
            y = linear_decode(X, F, C).block_until_ready()
            t3 = time.perf_counter()
        else:
            g, op = jax.block_until_ready(p.encode(n, m, a, k, steps, arm == 'fd'))
            t1 = time.perf_counter()
            _, y = jax.block_until_ready(p.evolve(g, op, steps//frames, frames))
            t2 = time.perf_counter()
            if (n, m) != dest:
                y = interpolate(y, A, D).block_until_ready()
                t3 = time.perf_counter()
            else:
                t3 = t2
        return [t3-t0, t1-t0, t2-t1, t3-t2], y, C, stats
    return invoke


def block(fn, truth, k, row, d, key):
    fn()  # compiled warm-up
    times, scores, stats = [], [], []
    for rep in range(REPS):
        burn()
        elapsed, y, coef, diag = fn()
        times.append(elapsed)
        stats.append(diag)
        vals = jax.device_get(assess(y, truth, k))
        scores.append(vals[0])
        if rep == 0:
            saved = vals
            if coef is not None:
                d[key+'_C'] = np.asarray(coef)
        else:
            for x, z in zip(vals, saved):
                assert np.array_equal(x, z), (key, 'nondeterministic measurements')
            if coef is not None:
                assert np.array_equal(d[key+'_C'], np.asarray(coef))
        del y, coef
    for suffix, v in zip(['blocks', 'stats', 'rows', 'ef', 'mode', 'sample'], saved[1:]):
        d[key+'_'+suffix] = v
    row[key] = dict(times=times, scores=scores, solver=stats)
    print(key, 'median ms', 1000*np.median(times, 0), 'peak', max(scores[0]), flush=True)


def run(r):
    scale = r['panel'] == 'scale'
    count, frames = (3, 6) if scale else (6, p.FRAMES)
    weights = dict(np.load('weights.npz'))
    ops = prepare(r, weights, scale)
    r.update(menu=menu(scale), reps=REPS, requested=frames, stages=['total', 'encode', 'solve', 'decode'],
             weight_sha=hashlib.sha256(Path('weights.npz').read_bytes()).hexdigest(),
             tolerance=TOL, rule=B, finer=CHECK_B, rows=[], width=[64] if scale else net.WIDTHS)
    rng = np.random.default_rng(p.SEEDS['shuffle'])
    for i, (a, k) in enumerate(p.cases('test')[:count]):
        print('case', i, flush=True)
        row = dict(case=i, params=[a, k], results={})
        ref = next(p.stream(p.REF, a, k, p.STEPS, frames=frames, chunk=frames))
        a, k = jax.device_put((a, k))
        dests = [(int(n), int(n)) for n in rng.permutation(SIDES)] if scale else [p.REF]
        for dest in dests:
            n, m = dest
            if scale:
                truth = interpolate(ref, evaluation_matrix(p.REF[0], n), evaluation_matrix(p.REF[1], m))
            else:
                truth = ref
            prefix = p.OUT/f'c{i}x{n}'
            X = j.asarray(net.space(n)[0])
            proj, orth, amp = jax.device_get(compress(truth, X))
            np.savez(prefix.with_suffix('.npz'), proj=proj, orth=orth, amp=amp,
                     sample=np.asarray(truth[:, :2, :2, ::9, ::9]), params=np.asarray([a, k]))
            candidates = [s for s in r['menu'] if not scale or s[1:3] == dest]
            for idx in rng.permutation(len(candidates)):
                spec = candidates[idx]
                key = label(spec)
                fn = query(spec, dest, frames, weights, ops, a, k)
                d = {}
                block(fn, truth, k, row['results'], d, key)
                np.savez(p.OUT/f'c{i}_{key}.npz', **d)
                del d, fn
            if not scale:
                cold, *system = ops[64, CHECK_B]
                C, err, it = net.evolve(system, net.encode(cold, a), k, S, TOL)
                tables = net.decode_data(weights, n, m, 64)
                u = model_decode(tables, C)
                values = jax.device_get(assess(u, truth, k))
                row['fine'] = dict(scores=values[0], solver=[float(err), int(it)])
                np.savez(p.OUT/f'fine{i}.npz', C=np.asarray(C), sample=values[-1])
                del tables, u
            del truth
        del ref
        r['rows'].append(row)


def smoke():
    assert jax.default_backend() == 'gpu'
    a, k = .000015, .5
    n, m = 64, 12
    X = j.asarray(net.space(n)[0][:, [1, 2, 3, 4, 7, 8, 9, 10]])
    F = p.eq(m).reshape(-1)
    for fourth in (False, True):
        g, op = linear_encode(a, k, m, 576, fourth)
        u = linear_solve(g, op, 2, 2, fourth)
        q, back = linear_encode(a, k, m, -576, fourth)
        v = linear_solve(u[-1]*back[0], back, 2, 2, fourth)
        z = linear_decode(X, F, v)
        ref = p.initial(n, m, a)
        np.testing.assert_allclose(z[-1].reshape(ref.shape), ref, atol=1e-14)
        test = j.stack([ref, ref])
        checks = assess(z, test, k)
        print("reverse discrepancy",fourth,checks[0])
        assert checks[0][0] > 1e-6 and checks[0][1] < 1e-10
        proj, rem, amp = compress(test, net.space(n)[0])
        assert max(rem/amp) < 1e-9
        np.testing.assert_allclose(2*checks[5], checks[2][:, 0], atol=1e-13)
    print('linear splitting and fourth-order composition reverse, FFT signal and projection pass')
    print('planned menu sizes', len(menu(False)), len(menu(True)))


if __name__ == '__main__':
    smoke()
