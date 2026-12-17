"""Fully resolved 2x2v flows, with phase-space axes x,y,u,v."""
from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as j
import numpy as np

T = 3.2
SEEDS = dict(train=2026121701, test=2026121702)


def cases(split):
    return np.random.default_rng(SEEDS[split]).uniform([.025, .45], [.075, .55], (8, 2))


def axes(n):
    t = j.arange(n, dtype=j.float64) / n
    return 2*j.pi*t, 12*t-6


def initial(n, a):
    z, v = axes(n)
    g = j.exp(-v**2/2)
    return ((1 + a*(j.cos(z)[:, None]+j.cos(z)))[:, :, None, None]
            * (g[:, None]*g/(2*j.pi)))


def frequencies(n):
    return j.fft.fftfreq(n, d=1/n).at[n//2].set(0.)


def field(f, k):
    n = len(f)
    rho = j.sum(f, axis=(2, 3))*(12/n)**2
    h = frequencies(n)
    # Full Laplace symbol, zero gradient on unpaired Nyquist components.
    l = j.fft.fftfreq(n, d=1/n)**2
    c = 1j*j.fft.fft2(rho)/(k*(l[:, None]+l).at[0, 0].set(1.))
    return rho, j.fft.ifft2(c*h[:, None]).real, j.fft.ifft2(c*h).real


def drift(f, phase):
    return j.fft.ifft2(j.fft.fft2(f, axes=(0, 1))*phase, axes=(0, 1)).real


def phases(n, k, dt, fd):
    _, v = axes(n)
    h = frequencies(n)
    if fd:
        h = j.sin(2*j.pi*h/n)*n/(2*j.pi)
    # Factor the exponential to avoid transcendental calls on an N^4 array.
    p = j.exp(-.5j*dt*k*h[:, None]*v)
    return p[:, None, :, None]*p[None, :, None, :], 1j*dt*(2*j.pi/12)*h


def strang(f, k, op):
    p, b = op
    g = drift(f, p)
    _, ex, ey = field(g, k)
    px, py = j.exp(ex[..., None]*b), j.exp(ey[..., None]*b)
    g = j.fft.ifft2(j.fft.fft2(g)*px[..., :, None]*py[..., None, :]).real
    return drift(g, p)


@partial(jax.jit, static_argnames=('n', 'fd', 'frames'))
def solve(n, a, k, steps, fd=False, frames=4):
    op = phases(n, k, T/steps, fd)

    def block(f, _):
        f = jax.lax.fori_loop(0, steps//frames, lambda i, u: strang(u, k, op), f)
        return f, f
    return jax.lax.scan(block, initial(n, a), None, length=frames)[1]


def restrict(u):
    n = u.shape[-1]
    assert n % 16 == 0
    return u[..., ::n//8, ::n//8, ::n//16, ::n//16]


@jax.jit
def errors(u, ref, init):
    return j.linalg.norm((u-ref).reshape(len(u), -1), axis=1)/j.linalg.norm(init)


def observe(f, k):
    n = len(f)
    z, v = axes(n)
    rho, ex, ey = field(f, k)
    marginal = j.mean(f, (0, 1))
    kinetic = .5*(12/n)**2*j.sum(marginal*(v[:, None]**2 + v**2))
    stats = j.stack((2*j.mean(rho*j.cos(z)[:, None]), j.mean(rho),
                     kinetic + .5*j.mean(ex**2 + ey**2), j.sqrt(144*j.mean(f**2))))
    # Sufficient statistics for an independent CPU reduction.
    return stats, rho, marginal, j.mean(f**2, (0, 1))


@partial(jax.jit, static_argnames=('n', 'steps'))
def history(n, a, k, dt, steps):
    op = phases(n, k, dt, False)

    def advance(f, _):
        g = strang(f, k, op)
        return g, observe(g, k)
    f = initial(n, a)
    rest = jax.lax.scan(advance, f, None, length=steps)[1]
    return jax.tree.map(lambda x, y: j.concatenate([x[None], y]), observe(f, k), rest)


if __name__ == '__main__':
    assert jax.default_backend() == "gpu"
    for fd in (False, True):
        f = initial(8, .03)
        op = phases(8, .5, .1, fd)
        assert abs(float(field(f, .5)[1][2, 0]) + .06*float(field(f, .5)[0].mean())) < 1e-12
        g = solve(8, .03, .5, 4, fd)
        assert g.dtype == j.float64
        assert float(j.max(abs(g[0]-strang(f, .5, phases(8, .5, T/4, fd))))) < 1e-13
        assert float(j.max(abs(f-strang(strang(f, .5, op), .5, phases(8, .5, -.1, fd))))) < 1e-13
    s = history(8, .01, .5, .05, 8)[0]
    assert float(j.max(abs(s[:, [1,3]]/s[0, [1,3]]-1))) < 1e-12
    print('GPU smoke passed: field sign, reversal, scan, mass and norm')
