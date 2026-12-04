"""Fit a decoder leaf to samples: Levenberg-Marquardt on (z, offsets, scale) from the encoder guess, as nonlinear/evaluate.py
(network inside the fit in single precision; normal equations and the reported residuals in double precision)."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)


def grid(m, st=1):
    x = (np.arange(m)+.5)/m; x = x[st//2::st]; X, Y = np.meshgrid(x, x, indexing='ij'); return jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1))


def make(decode, dec, K, nout, iters=20):
    """decode(p, z, c, x) -> (P, nout). Returns run(th0, c, xf, Yf, xa, Ya) -> (residual of th0, residual after the fit, th);
    th = (z, nout offsets, scale) in the leaf's normalized units; residuals = sum of squares over the samples xa and the components."""
    d32 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), dec); d64 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), dec)
    def model(p, th, c, x): return th[K:K+nout]+th[K+nout]*decode(p, th[:K], c, x)

    def fit1(th, c, xf, y):
        res = lambda t: (model(d32, t, c, xf)-y).ravel(); cost = lambda t: (res(t).astype(jnp.float64)**2).sum()
        def body(carry, _):
            t, lam, f = carry; r = res(t).astype(jnp.float64); J = jax.jacfwd(res)(t).astype(jnp.float64); A = J.T@J; g = J.T@r
            d = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -g); tn = t+d.astype(jnp.float32); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
            return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
        (t, _, _), _ = jax.lax.scan(body, (th, 1e-2, cost(th)), None, length=iters)
        return t

    @jax.jit
    def run(th0, c, xf, Yf, xa, Ya):
        f = jnp.float32; th = jax.vmap(fit1, (0, 0, None, 0))(th0.astype(f), c.astype(f), xf.astype(f), Yf.astype(f)).astype(jnp.float64)
        r = lambda t: ((jax.vmap(lambda tt, cc: model(d64, tt, cc, xa))(t, c)-Ya)**2).sum((1, 2))
        return r(th0), r(th), th
    return run
