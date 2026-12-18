"""Rectangular periodic Strang flows and independent scoring inputs.

Adapted from ../vlasov4d/{vp,physics,measure}.py. Axes x,y,u,v throughout.
"""
from functools import partial
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as j
import numpy as np

OUT = Path('output')
T, FRAMES = .3, 8
SIGMA = .128
Q = np.array([(12, 1), (1, 12), (13, -2), (-2, 13)])
K0 = 13.
SEEDS = dict(pilot=2026121850, train=2026121851, test=2026121852,
             net=2026121853, shuffle=2026121854, bootstrap=20261211)
BOX = [[.030, .49], [.034, .51]]
REF, FINE = (112, 128), (128, 144)
LADDER = [(40, 96), (48, 80), (48, 96), (64, 64), (64, 96), (80, 112), (96, 120), (112, 120)]
STEPS = 48


def cases(split):
    size = dict(pilot=2, train=8, test=6)[split]
    return np.random.default_rng(SEEDS[split]).uniform(*BOX, (size, 2))


def axes(n):
    t = j.arange(n, dtype=j.float64)/n
    return 2*j.pi*t, 12*t-6


def eq(m):
    v = axes(m)[1]
    h = sum(j.exp(-.5*((v-c)/SIGMA)**2) for c in (-3., 3.))/(2*SIGMA)
    return j.outer(h, h)/(2*j.pi)


def frequencies(n):
    return j.fft.fftfreq(n, d=1/n).at[n//2].set(0.)


def wave(n, modes=Q):
    z = axes(n)[0]
    return sum(j.cos(p*z[:, None]+q*z) for p, q in modes)


def initial(n, m, a):
    return (1+a*wave(n))[:, :, None, None]*eq(m)


def field(g, k):
    n, m = len(g), g.shape[-1]
    rho = g.sum((2, 3))*(12/m)**2
    h = frequencies(n)
    l = j.fft.fftfreq(n, d=1/n)**2
    c = 1j*j.fft.fft2(rho)/((k/K0)*(l[:, None]+l).at[0, 0].set(1.))
    return j.fft.ifft2(c*h[:, None]).real, j.fft.ifft2(c*h).real


def drift(f, phase):
    if phase.shape[1] < len(f):
        return j.fft.irfft2(j.fft.rfft2(f, axes=(0, 1))*phase, axes=(0, 1))
    return j.fft.ifft2(j.fft.fft2(f, axes=(0, 1))*phase, axes=(0, 1)).real


@partial(jax.jit, static_argnames=('n', 'm', 'fd', 'real'))
def encode(n, m, a, k, steps, fd=False, real=False):
    dt = T/steps

    def symbol(size):
        h = frequencies(size)
        return j.sin(2*j.pi*h/size)*size/(2*j.pi) if fd else h
    w = j.exp(-.5j*dt*(k/K0)*symbol(n)[:, None]*axes(m)[1])
    half = w[:, None, :, None]*w[None, :, None, :]
    if real:
        half = half[:, :n//2+1]
    kick = 1j*dt*(2*j.pi/12)*symbol(m)
    return drift(initial(n, m, a), half), (half, kick, k)


def advance(g, op, count):
    half, kick, k = op
    phase = half*half

    def step(_, g):
        ex, ey = field(g, k)
        px, py = j.exp(ex[..., None]*kick), j.exp(ey[..., None]*kick)
        if half.shape[1] < len(g):
            f = j.fft.irfft2(j.fft.rfft2(g)*px[..., :, None]*py[..., None, :g.shape[-1]//2+1])
        else:
            f = j.fft.ifft2(j.fft.fft2(g)*px[..., :, None]*py[..., None, :]).real
        return drift(f, phase)
    return jax.lax.fori_loop(0, count, step, g)


@partial(jax.jit, static_argnames=('frames',))
def evolve(g, op, count, frames):
    def block(g, _):
        g = advance(g, op, count)
        return g, drift(g, j.conj(op[0]))
    return jax.lax.scan(block, g, None, length=frames)


def stream(grid, a, k, steps, frames=FRAMES, chunk=1, fd=False):
    assert steps % frames == frames % chunk == 0
    g, op = encode(*grid, a, k, steps, fd)
    for _ in range(frames//chunk):
        g, u = evolve(g, op, steps//frames, chunk)
        yield u
        del u


def interpolation(n, out):
    assert n % 2 == 0 and out >= n
    delta = 2*np.pi*(np.arange(out)[:, None]/out-np.arange(n)/n)
    return j.asarray((1+2*sum(np.cos(i*delta) for i in range(1, n//2))
                      +np.cos(n//2*delta))/n)


def maps(src, dst):
    return tuple(interpolation(i, o) for i, o in zip(src, dst))


@jax.jit
def prolong(f, A, B):
    for P in (A, A, B, B):
        f = j.tensordot(f, P, axes=(0, 1)) if len(P) != P.shape[1] else j.moveaxis(f, 0, -1)
    return f


@jax.jit
def score(u, y):
    g, d = y-eq(y.shape[-1]), u-y
    e = j.linalg.norm(d)/j.linalg.norm(g)
    # Second path retains unnormalized sums over disjoint spatial blocks.
    blocks = j.stack([j.sum(z*z, axis=(1, 2, 3)) for z in (d, g)])
    return e, blocks


@jax.jit
def bands(f):
    g = f-eq(f.shape[-1])

    def axis(i, cutoff):
        n = g.shape[i]
        coeff = j.moveaxis(j.fft.fft(g, axis=i), i, -1)
        spec = j.sum(abs(coeff)**2, (0, 1, 2))
        mask = abs(j.fft.fftfreq(n)*n) >= cutoff-.25
        return spec, j.sqrt(j.sum(mask*spec)/(n*j.sum(g*g)))
    return axis(0, 24), axis(2, 43)


@jax.jit
def diagnostics(f, k):
    n, m = len(f), f.shape[-1]
    rho = f.sum((2, 3))*(12/m)**2
    v = axes(m)[1]
    mean = f.mean((0, 1))
    ex, ey = field(f, k)
    electric = .5*j.mean(ex**2+ey**2)
    kinetic = .5*(12/m)**2*j.sum(mean*(v[:, None]**2+v**2))
    sq = j.mean(f*f, (0, 1))
    signal = 2*j.mean(rho*wave(n, Q[:1]))
    stats = j.stack([signal, rho.mean(), kinetic+electric, j.sqrt(144*sq.mean()), electric])
    return stats, rho, mean, sq


def classical(r):
    pilot = r['panel'] == 'pilot'
    split = 'pilot' if pilot else 'test'
    ids = range(2) if pilot else [int(r['panel'][-1])]
    r.update(width=None, ladder=LADDER if pilot else [], rows=[])
    for i in ids:
        a, k = cases(split)[i]
        row = dict(case=i, params=[a, k], scores={})
        d = dict(params=[a, k])
        # Host buffer keeps one reference trajectory out of the device workspace.
        truth = np.empty((FRAMES, REF[0], REF[0], REF[1], REF[1]))
        stats = [jax.device_get(diagnostics(initial(*REF, a), k))]
        for t, piece in enumerate(stream(REF, a, k, STEPS)):
            f = piece[0]
            truth[t] = np.asarray(f)
            stats.append(jax.device_get(diagnostics(f, k)))
        (sx, bx), (sv, bv) = jax.device_get(bands(f))
        row.update(bands=[bx, bv], stats=np.stack([s[0] for s in stats]))
        d.update(sx=sx, sv=sv, sample=truth[:, ::10, ::10, ::6, ::6])
        for key, vals in zip(('rho', 'mean', 'sq'), list(zip(*stats))[1:]):
            d[key] = np.stack(vals)
        del f, piece
        print('reference', i, row['bands'], flush=True)
        plan = [('fine', FINE, STEPS), ('half', REF, STEPS//2)]
        if pilot:
            plan += [(f'g{x}v{v}', (x, v), STEPS) for x, v in LADDER]
        for label, grid, steps in plan:
            up = label == 'fine'
            tables = maps(REF, grid) if up else maps(grid, REF)
            evidence = []
            for t, piece in enumerate(stream(grid, a, k, steps)):
                z, y = piece[0], j.asarray(truth[t])
                if up:
                    z, y = prolong(y, *tables), z
                elif grid != REF:
                    z = prolong(z, *tables)
                evidence.append(jax.device_get(score(z, y)))
                del z, y, piece
            row['scores'][label], d[label] = map(np.stack, zip(*evidence))
            print(i, label, max(row['scores'][label]), flush=True)
        if pilot:
            import linear
            linear.compare(row, d, truth, a, k)
        np.savez_compressed(OUT/f'case{i}.npz', **d)
        r['rows'].append(row)
        del truth


def smoke():
    from scipy.signal import resample
    assert jax.default_backend() == 'gpu'
    x = np.random.default_rng(7).normal(size=(8, 8, 12, 12))
    y = x
    for i, n in enumerate((12, 12, 16, 16)):
        y = resample(y, n, axis=i)
    np.testing.assert_allclose(prolong(x, *maps((8, 12), (12, 16))), y, atol=2e-14)
    a, k = .032, .5
    n, m = 16, 32
    f = initial(n, m, a)
    z = axes(n)[0]
    g = (1+a*j.cos(z[:, None])+j.zeros(n))[:, :, None, None]*eq(m)
    ex, ey = field(g, k)
    np.testing.assert_allclose(ex[4, 0], -a*K0/k*eq(m).sum()*(12/m)**2, atol=1e-13)
    assert abs(ey).max() < 1e-13
    u = list(next(stream((n, m), a, k, 576, frames=576, chunk=4)))
    g0, op = encode(n, m, a, k, 576)
    combined = evolve(g0, op, 2, 2)[1]
    np.testing.assert_allclose(combined, np.stack(u[1::2]), atol=1e-13)
    gr, o = encode(n, m, a, k, 576, real=True)
    np.testing.assert_allclose(evolve(gr,o,2,2)[1],combined,atol=2e-13)
    np.testing.assert_allclose(u[-1].mean(), f.mean(), atol=1e-14)
    assert float(score(u[0], f)[0]) > 0
    assert diagnostics(u[0], k)[0].shape == (5,)
    assert bands(u[0])[0][0].shape == (n,)
    print('GPU smoke passed', jax.devices(), f.dtype, 'sign, step grouping, mass, interpolation and scoring')


if __name__ == '__main__':
    smoke()
