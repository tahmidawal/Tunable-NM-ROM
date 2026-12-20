"""Rotational CN/AB2 from unified-head-span/hard/ns3d/fd_fom.py, in d=2,3.

The centered divergence of the centered gradient connects only indices
two apart. Deinterleaving by parity gives 2**d ordinary periodic Poisson
equations on side N/2, each with a constant null vector.
"""
from functools import partial

import jax
import jax.numpy as j
import numpy as np


def parity(x, d, inverse=False):
    if not inverse:
        n = x.shape[-1] // 2
        y = x.reshape((n, 2)*d)
        return y.transpose((*range(1, 2*d, 2), *range(0, 2*d, 2))).reshape(2**d, *([n]*d))
    n = x.shape[-1]
    order = [i for axis in range(d) for i in (d+axis, axis)]
    return x.reshape((2,)*d+(n,)*d).transpose(order).reshape((2*n,)*d)


def apply(x, mass, beta, d):
    # mass I - beta Laplacian, on a unit torus.
    return mass*x + beta*x.shape[-1]**2*sum(
        2*x-j.roll(x, 1, axis)-j.roll(x, -1, axis) for axis in range(-d, 0))


def gauge(x, d):
    return x - x.mean(axis=tuple(range(-d, 0)), keepdims=True)


def direct(b, mass, beta, d):
    n = b.shape[-1]
    k = j.arange(n, dtype=j.float64)
    v = 4*n**2*j.sin(j.pi*k/n)**2
    den = mass + beta*sum(v.reshape((n,)+(1,)*i) for i in range(d))
    axes = tuple(range(-d, 0))
    return j.fft.ifftn(j.fft.fftn(b, axes=axes)/j.where(den == 0, j.inf, den), axes=axes).real


def restrict(x, d):
    for axis in range(-d, 0):
        x = j.moveaxis(x, axis, -1)
        odd = x[..., 1::2]
        x = .5*x[..., ::2]+.25*(odd+j.roll(odd, 1, -1))
        x = j.moveaxis(x, -1, axis)
    return x


def prolong(x, d):
    for axis in range(-d, 0):
        x = j.moveaxis(x, axis, -1)
        y = j.stack((x, .5*(x+j.roll(x, -1, -1))), axis=-1)
        x = j.moveaxis(y.reshape(*x.shape[:-1], -1), -1, axis)
    return x


def cycle(b, mass, beta, d):
    n = b.shape[-1]
    if n <= 8:
        return direct(b, mass, beta, d)
    assert n % 2 == 0
    weight = (2/3)/(mass+2*d*beta*n*n)

    def residual(x):
        return b-apply(x, mass, beta, d)

    # Two weighted Jacobi sweeps from zero, coarse correction, two post sweeps.
    x = weight*b
    x += weight*residual(x)
    x += prolong(cycle(restrict(residual(x), d), mass, beta, d), d)
    x += weight*residual(x)
    return x+weight*residual(x)


def solve(b, x, mass, beta, d, method, rtol=1e-8, limit=4000):
    if not mass:
        b, x = gauge(b, d), gauge(x, d)
    norm = j.maximum(j.linalg.norm(b), 1e-300)

    def A(y):
        return apply(y, mass, beta, d)

    def M(r):
        return cycle(r, mass, beta, d) if method == 'MGPCG' else r

    if method == 'FD-FFT':
        x, count = direct(b, mass, beta, d), j.int32(0)
    else:
        assert method in ('CG', 'MGPCG')
        r = b-A(x)
        # The first search direction is formed inside the loop. This charges
        # exactly one V-cycle per PCG iteration including zero-iteration solves.
        def step(state):
            x, r, p, rz, count, _ = state
            z = M(r)
            inner = j.vdot(r, z)
            p = z+(inner/rz)*p
            ap = A(p)
            alpha = inner/j.vdot(p, ap)
            r = r-alpha*ap
            return x+alpha*p, r, p, inner, count+1, j.vdot(r, r)

        target = (rtol*norm)**2
        state = (x, r, j.zeros_like(r), j.float64(1), j.int32(0), j.vdot(r, r))
        x, _, _, _, count, _ = jax.lax.while_loop(
            lambda s: (s[-1] > target) & (s[-2] < limit), step, state)
    if not mass:
        x = gauge(x, d)
    return x, count, j.linalg.norm(b-A(x))/norm


def build(d, steps, T, outputs, method):
    dt = T/steps
    assert steps % outputs == 0

    @jax.jit
    def run(u, nu):
        n = u.shape[-1]

        def D(f, i):
            return (j.roll(f, -1, i)-j.roll(f, 1, i))*(.5*n)

        def project(v, prev):
            rhs = -sum(D(v[i], i) for i in range(d))
            phi, count, err = solve(parity(rhs, d), prev, 0, 1., d, method)
            p = parity(phi, d, True)
            return v-j.stack([D(p, i) for i in range(d)]), phi, count, err

        def explicit(v):
            if d == 2:
                w = D(v[1], 0)-D(v[0], 1)
                return j.stack([v[1]*w, -v[0]*w])
            curl = j.stack([D(v[k], i)-D(v[i], k) for i,k in [(1,2),(2,0),(0,1)]])
            return j.cross(v, curl, axisa=0, axisb=0, axisc=0)

        def step(state, i):
            v, p, old = state
            e = explicit(v)
            rhs = apply(v, 1, -.5*dt*nu, d)+dt*j.where(i == 0, e, 1.5*e-.5*old)
            star, iv, rv = solve(rhs, v, 1, .5*dt*nu, d, method)
            new, p, ip, rp = project(star, p)
            return (new, p, e), (iv, ip, rv, rp)

        def block(state, ids):
            state, info = jax.lax.scan(step, state, ids)
            return state, (state[0], info)

        u, p, ic_it, ic_res = project(u, parity(j.zeros_like(u[0]), d))
        _, (out, info) = jax.lax.scan(block, (u,p,j.zeros_like(u)), j.arange(steps).reshape(outputs,-1))
        iv, ip, rv, rp = (a.ravel() for a in info)
        return j.concatenate([u[None],out]), dict(viscous=iv, pressure=ip, rvisc=rv,
                                                   rpress=rp, init_it=ic_it, init_res=ic_res)
    return run


def validate(d, old=None, small=False):
    m = 16 if small else 32
    rng = np.random.default_rng(20261211+d)
    x = j.asarray(rng.standard_normal((2,)+(m,)*d))
    q = j.asarray(rng.standard_normal((2,)+(m//2,)*d))
    np.testing.assert_allclose(j.vdot(prolong(q,d),x), 2**d*j.vdot(q,restrict(x,d)), atol=1e-10)
    evidence = {}
    for mass, beta in [(0,1.), (1,.002)]:
        exact = x if mass else gauge(x,d)
        rhs = apply(exact, mass, beta, d)
        r = rhs
        hist = [float(j.linalg.norm(rhs))]
        for _ in range(5):
            r = r-apply(cycle(r,mass,beta,d),mass,beta,d)
            hist.append(float(j.linalg.norm(r)))
        rate = (hist[-1]/hist[0])**.2
        assert rate < .8, hist
        errs = {}
        for name in ['CG','MGPCG','FD-FFT']:
            result, count, rel = jax.jit(partial(solve, mass=mass, beta=beta, d=d, method=name))(
                rhs, j.zeros_like(rhs))
            err = float(j.linalg.norm(result-exact)/j.linalg.norm(exact))
            assert err < 1e-6 and float(rel) < 1e-7, (name,err,rel)
            errs[name] = dict(error=err, residual=float(rel), count=int(count))
        evidence['viscous' if mass else 'pressure'] = dict(
            side=m, contraction=rate, factors=np.divide(hist[1:],hist[:-1]).tolist(), methods=errs)
    u = j.asarray(rng.normal(0,.01,(d,)+(m,)*d))
    np.testing.assert_array_equal(u[0],parity(parity(u[0], d),d,True))
    paths = {name: build(d, 4, .01, 2, name)(u,.002)[0] for name in ('FD-FFT','MGPCG','CG')}
    if old:
        paths['legacy'] = old.make_fd_solver(m, .0025, 4, 2)(u,.002)
    ref = paths['FD-FFT']
    errors = {k:float(j.linalg.norm(v-ref)/j.linalg.norm(ref)) for k,v in paths.items()}
    assert max(errors.values()) < 1e-5, errors
    evidence['trajectories'] = errors
    return evidence
