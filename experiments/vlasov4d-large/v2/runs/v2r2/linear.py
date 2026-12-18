"""Exact mode reduction of the linearized equation using only the prescribed IC."""
from functools import partial
import jax
import jax.numpy as j
import numpy as np
import physics as p

METHODS = [('linear', (8, 16, 32, 48)), ('fourth', (8, 16, 32, 48))]


def space(n):
    z = np.arange(n)*2*np.pi/n
    phases = np.stack([(x*z[:, None]+y*z).ravel() for x, y in p.Q], 1)
    return np.hstack([np.cos(phases), np.sin(phases)])*np.sqrt(2)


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
def project(y, X):
    n, m = len(y), y.shape[-1]
    g = (y-p.eq(m)).reshape(n*n, m*m)
    q = (X.T@g)/(n*n)
    return q, j.linalg.norm(g-X@q), j.linalg.norm(g)


def compare(row, d, truth, a, k):
    n, m = p.REF
    X = j.asarray(space(n))
    F = p.eq(m).reshape(-1)
    vals = [jax.device_get(project(j.asarray(y), X)) for y in truth]
    d['proj'], d['orth'], d['amp'] = map(np.stack, zip(*vals))
    for method, counts in METHODS:
        for s in counts:
            key = method+str(s)
            g, op = linear_encode(a, k, m, s, method == 'fourth')
            c = linear_solve(g, op, s//p.FRAMES, p.FRAMES, method == 'fourth')
            d[key+'_C'] = np.asarray(c)
            vals = []
            for ci, y in zip(c, truth):
                f = linear_decode(X, F, ci[None])[0].reshape(y.shape)
                vals.append(jax.device_get(p.score(f, j.asarray(y))))
            row['scores'][key], d[key] = map(np.stack, zip(*vals))
            print(key, max(row['scores'][key]), flush=True)


if __name__ == '__main__':
    a, k = .032, .49
    n, m = 32, 24
    X = j.asarray(space(n))
    for fourth in [False, True]:
        g, op = linear_encode(a, k, m, 48, fourth)
        c = linear_solve(g, op, 2, 2, fourth)
        _, back = linear_encode(a, k, m, -48, fourth)
        z = linear_solve(c[-1]*back[0], back, 2, 2, fourth)
        f = linear_decode(X, p.eq(m).ravel(), z)
        np.testing.assert_allclose(f[-1].reshape(n,n,m,m), p.initial(n,m,a), atol=1e-13)
    print('linearized reversal passed')
