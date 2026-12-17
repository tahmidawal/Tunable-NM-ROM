"""Separable Fourier–Hermite coordinate network and tested CN span solve.

The output layer learns ordered modes of the training fields. The weak form
uses the M=4R and thin QR convention of jcp-combined/c2common.py and t2core.py.
"""
import numpy as np
import scipy.linalg as la
import vp
import jax
import jax.numpy as j

WAVE = np.array([(1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (1, -1)])
DEG = np.array([(d-i, i) for d in range(12) for i in range(d+1)])
WIDTHS = (4, 8, 12, 16)
RULES = (14, 18, 22, 26, 30, 36)
STEPS = (16, 32, 64, 128, 256, 512)
TOLS = (1e-10, 1e-13)


def space(n, shift=0.):
    z = (np.arange(n)+shift)*2*np.pi/n
    Z = np.stack(np.meshgrid(z, z, indexing='ij'), -1).reshape(-1, 2)
    phase = Z @ WAVE.T
    X = np.column_stack([np.ones(n*n), np.sqrt(2)*np.cos(phase), np.sqrt(2)*np.sin(phase)])
    dX = np.stack([np.column_stack([np.zeros(n*n), -X[:, 7:]*w, X[:, 1:7]*w]) for w in WAVE.T])
    return X, dX


def velocity(v):
    f = [np.exp(-v*v/2)*np.pi**(-.25)]
    for d in range(1, 13):
        f.append(np.sqrt(2/d)*v*f[-1]-(np.sqrt((d-1)/d)*f[-2] if d>1 else 0))
    f = np.array(f).T
    df = f[:, :-1]*v[:, None]-np.sqrt(2*np.arange(1, 13))*f[:, 1:]
    u, w = DEG.T

    def product(a, b):
        return (a[:, None, u]*b[None, :, w]).reshape(len(v)**2, len(DEG))
    return product(f, f), np.stack([product(df, f), product(f, df)])


def tables(n, nv=None):
    nv = nv or n
    return space(n)[0], velocity(np.arange(nv)*12/nv-6)[0]


@jax.jit
def project(frames, x, v):
    return (x.T @ frames.reshape(len(frames), len(x), len(v))) @ v


def learn(projected, rx, rv, width):
    # Eckart–Young solution of structured output-weight regression in the
    # orthonormalized product features. Restore continuous feature coordinates.
    _, sigma, vt = la.svd(projected.reshape(len(projected), -1), full_matrices=False)
    raw = la.inv(rx) @ vt[:width].reshape(width, len(rx), len(rv)) @ la.inv(rv).T
    # Normalize using Lebesgue measure dv and spatial average.
    bank = la.qr(raw.reshape(width, -1).T, mode='economic')[0]
    return bank.reshape(len(rx), len(rv), width), sigma


def train(n=32, steps=128, frames=16, count=8):
    X, V = tables(n)
    x, rx = la.qr(X, mode='economic')
    v, rv = la.qr(V, mode='economic')
    data = []
    for a, k in vp.cases('train')[:count]:
        f = vp.solve(n, a, k, steps, frames=frames)
        data.append(np.asarray(project(j.concatenate((vp.initial(n, a)[None], f)), x, v)))
    return learn(np.concatenate(data), rx, rv, max(WIDTHS))


def tests(B):
    rows = B.reshape(-1, B.shape[-1])
    r = rows.shape[1]
    piv = la.qr(rows.T, pivoting=True, mode='economic')[2][:r]
    rest = [i for i in np.argsort(-np.sum(rows**2, axis=1), kind='stable') if i not in piv]
    return np.r_[piv, rest[:3*r]]


def operators(B, b):
    """Factor the tensor sums over x and v exactly, leaving only R-by-R operators."""
    t = tests(B)
    ix, iv = np.unravel_index(t, B.shape[:2])
    X, dX = space(7, .375)
    u, w = np.polynomial.legendre.leggauss(b)
    V, dV = velocity(6*u)
    weights = 36*np.outer(w, w).ravel()
    Xt, Vt = X[:, ix].T/len(X), V[:, iv].T*weights
    # Average in z, integral in v. The electron field is +grad(-Delta)^-1 rho.
    freq2 = np.r_[1, np.tile((WAVE**2).sum(1), 2)]
    density = np.einsum('v,xvr->xr', weights @ V, B)
    vbank = np.einsum('ij,xjr->ixr', V, B, optimize=True)
    A = np.einsum('mx,mv,xvr->mr', Xt@X, Vt@V, B, optimize=True)
    Q, R = la.qr(A, mode='economic')
    left = la.solve_triangular(R, Q.T)
    r = B.shape[-1]
    linear, quad = np.zeros_like(A), np.zeros((len(t), r, r))
    for i, vel in enumerate((np.repeat(6*u, b), np.tile(6*u, b))):
        dx = dX[i][:, ix].T/len(X)
        E = dX[i] @ (density/freq2[:, None])
        # Weak RHS = <grad_z psi, v f> k - <grad_v psi, E f> / k.
        linear += np.einsum('mx,mv,vxr->mr', dx@X, Vt*vel, vbank, optimize=True)
        dv = dV[i][:, iv].T*weights
        grad = (dv @ vbank.reshape(b*b, -1)).reshape(len(t), len(freq2), r)
        ex = np.einsum('mi,ix,ip->mxp', Xt, X, E, optimize=True)
        quad -= np.einsum('mxr,mxp->mrp', grad, ex, optimize=True)
    # Hyper-reduced input map applied online to [1, amplitude].
    g = V[:, 0]/(2*np.sqrt(np.pi))
    start = (Vt@g)[:, None]*(Xt @ np.column_stack([X[:, 0], X[:, 1:3].sum(1)/np.sqrt(2)]))
    return (left@start, left@linear, np.einsum('rm,mij->rij', left, quad)), dict(
        tests=t, M=len(t), m=49*b*b, condition=float(np.linalg.cond(R)))


@jax.jit
def evolve(ops, a, k, steps, tol):
    """Crank–Nicolson GAL root, with step residual checked at the returned iterate."""
    cold, linear, quad = ops
    h = .5*vp.T/steps
    L, H = h*k*linear, (h/k)*quad
    c0 = cold[:, 0]+a*cold[:, 1]

    def rhs(c):
        return L@c + (H @ c)@c

    def step(_, state):
        c, worst, total = state
        base = c+rhs(c)
        scale = j.linalg.norm(c)
        target = lambda x: base+rhs(x)

        def body(s):
            _, y, it = s
            return y, target(y), it+1

        def more(s):
            x, y, it = s
            return (j.linalg.norm(y-x) > tol*scale) & (it < 80)
        x, y, it = jax.lax.while_loop(more, body, (c, target(c), 0))
        return x, j.maximum(worst, j.linalg.norm(y-x)/scale), total+it

    def block(state, _):
        state = jax.lax.fori_loop(0, steps//4, step, state)
        return state, state[0]
    (_, worst, it), c = jax.lax.scan(block, (c0, 0., 0), None, length=4)
    return c, worst, it


@jax.jit
def decode(B, X, V, c):
    return X @ (B@c) @ V.T


def smoke():
    assert jax.default_backend() == 'gpu'
    X, V = tables(8, 16)
    B = np.zeros((X.shape[1], V.shape[1], 4))
    B[[0, 1, 2, 7], [0, 0, 0, 1], np.arange(4)] = 1.
    ops, meta = operators(B, 36)
    c = ops[0] @ np.array([1., .06])
    a = np.asarray(decode(B, X, V, c))
    np.testing.assert_allclose(a, vp.initial(16, .06)[::2, ::2].reshape(a.shape), atol=1e-13)
    assert meta['M'] == 16
    # The sin(z1)*v1 test sees both free drift and an electron kick.
    assert ops[1][3, 1] > 0 and ops[2][3, 0, 1] > 0
    one = (np.array([[1., 0.]]), np.array([[-1.]]), np.zeros((1, 1, 1)))
    W, residual, _ = evolve(one, .1, .5, 16, 1e-13)
    np.testing.assert_allclose(W[:, 0], ((1-.05)/(1+.05))**np.arange(4, 17, 4), atol=2e-12)
    assert residual <= 1e-13
    trained, _ = train(16, 16, 8, 2)
    assert np.isfinite(trained).all()
    print('PASS exact 4D field, kick, drift, manufactured CN, snapshot training')


if __name__ == '__main__':
    smoke()
