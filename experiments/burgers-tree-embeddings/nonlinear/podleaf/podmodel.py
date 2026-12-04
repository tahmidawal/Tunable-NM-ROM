"""A linear (POD) leaf with the interface of the trained decoder, so that nonlinear/adaptive/atsolve.py runs it unmodified.

Leaf field:  u(xi) = a + s * g(z, xi; c),   g(z, xi; c) = sum_j z_j Phi_j(xi; c)     (linear in z; the decoder's g is a network)

  hyper(p, z, c)  -> (H,)   H = sum_j z_j (coefficients of Phi_j), a (16, 16) matrix of tensor-Legendre coefficients (once per leaf)
  point(p, H, xi) -> g at one point of the leaf = phi(xi_x)^T H phi(xi_y)
  decode(p, z, c, xi)
  encode(enc, Y)  -> z: least-squares coefficients of normalised pixel leaves on the modes (the decoder's encoder is a trained CNN)

`c` is the decoder's leaf-size input, (log2(nu 2^level) + const) / 1.5. The per-level bases are indexed by the bin of c
(bin = level - 3 at viscosity 0.001, level - 5 at 0.00025: the same rule by which the decoder is reused at another viscosity);
the pooled basis has one bin. Derivatives in xi and z come from the same automatic differentiation calls atsolve.py makes
for the network; the Jacobian with respect to z is constant (the modes).

install(k, kind) returns a private copy of the atsolve module whose decoder functions are these and whose Adaptive defaults to K = k
and to double-precision evaluation, plus the matching `params` dictionary (dec = mode coefficients, enc = per-level least-squares maps).
"""
import os, sys, importlib.util, functools, types
import numpy as np, jax, jax.numpy as jnp
import podcommon as PC

D = PC.D


def legj(t):
    """Orthonormal Legendre values on [0, 1] at scalar t: (D + 1,)."""
    x = 2*t-1; P = [jnp.ones_like(x), x]
    for n in range(1, D): P.append(((2*n+1)*x*P[n]-n*P[n-1])/(n+1))
    return jnp.stack(P)*jnp.sqrt(2*jnp.arange(D+1)+1).astype(x.dtype)


def hyper(p, z, c):
    nb = p['coef'].shape[0]; b = jnp.clip(jnp.round(1.5*c+1.5), 0, nb-1).astype(jnp.int32)
    return (jnp.tensordot(p['coef'][b], z, axes=([0], [0])),)


def point(p, H, xi):
    return legj(xi[0])@H[0]@legj(xi[1])


def decode(p, z, c, xi):
    H = hyper(p, z, c); return jax.vmap(lambda x: point(p, H, x))(xi)


def encode(enc, Y):
    return Y.reshape(Y.shape[0], -1)@enc['P']


def make_params(k, kind, bases=None):
    """kind 'level' (one basis per level 3..6) or 'pooled'. dec['coef']: (bins, k, 16, 16); enc[str(level)]['P']: (m*m, k)."""
    B = np.load(f'{PC.HERE}/out/pod_bases.npz') if bases is None else bases
    coef = np.stack([B[f'level{l}'][:k] for l in PC.LEVELS]) if kind == 'level' else B['pooled'][None, :k]
    enc = {}
    for i, l in enumerate(PC.LEVELS):
        m = 1024 >> l; V = PC.leg(PC.pix(m)); Phi = np.einsum('xa,jab,yb->xyj', V, coef[i if kind == 'level' else 0], V).reshape(m*m, k)
        enc[str(l)] = dict(P=np.linalg.pinv(Phi).T.copy())                              # least-squares coefficients on the modes sampled at the pixels
    return dict(dec=dict(coef=coef), enc=enc, kind=kind, k=k)


def install(k, f32=False):
    """Load nonlinear/adaptive/atsolve.py (unmodified) as a private module with the POD leaf in place of the decoder."""
    AD = f'{PC.NL}/adaptive'
    for p in (PC.NL, AD):
        if p not in sys.path: sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location('atsolve_pod', f'{AD}/atsolve.py'); A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    M0 = A.M; A.SM = sys.modules[__name__]
    A.M = types.SimpleNamespace(cfeat=M0.cfeat, normalize=M0.normalize, encode=encode)
    orig = A.Adaptive
    class Adaptive(orig):
        def __init__(self, params, **kw):
            kw.setdefault('K', k); kw.setdefault('f32', f32); super().__init__(params, **kw)
    A.Adaptive = Adaptive
    return A
