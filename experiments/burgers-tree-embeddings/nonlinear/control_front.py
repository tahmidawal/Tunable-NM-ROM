"""LABELLED CONTROL, NOT THE METHOD: hand-made "low-degree polynomial + tanh front(s)" patch, fitted per leaf by variable projection.

It is an upper-bound reference for what a nonlinear patch could do; the user rejected hand-designed shapes as the method.
Per leaf: total-degree-`deg` polynomial plus J functions tanh((n.xi + kappa (t.xi)^2 - s)/w); (angle, offset, width, curvature)
are nonlinear latents (Adam, several starts), amplitudes are linear (least squares). Saves per-leaf squared residuals.
"""
import sys, json, time, itertools
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import optax

REFS = '/home/tahmid/Dev/patch-tree-refs/burgers2d'; N = 1024
def field(case, k):
    b = np.load(f'{REFS}/{case}_nu0.001.npz')['coefficients'][k]; x = (np.arange(N)+.5)/N; S = np.sin(np.pi*np.outer(x, np.arange(1, b.shape[-1]+1)))
    return S@b@S.T

def leg(x, p): return np.polynomial.legendre.legvander(2*x-1, p)

def patches(u, l):
    m = N >> l; n = 1 << l
    return u.reshape(n, m, n, m).transpose(0, 2, 1, 3).reshape(n*n, m, m)

def poly_fit(P, p):
    m = P.shape[-1]; x = (np.arange(m)+.5)/m; V = leg(x, p); Q, _ = np.linalg.qr(V)       # per-axis orthonormal on the pixels
    C = np.einsum('xa,nxy,yb->nab', Q, P, Q); R = np.einsum('xa,nab,yb->nxy', Q, C, Q)
    return ((P-R)**2).sum((1, 2))

def front_fit(P, deg, J, steps=300, starts=6, fitres=48, curv=True, seed=0):
    """Variable projection: nonlinear latents (angle, offset, log-width, curvature) by Adam, linear coefficients by least squares."""
    n, m, _ = P.shape; st = max(1, m//fitres); xs = (np.arange(m)+.5)/m; xf = xs[::st]; mf = len(xf)
    def cols(x):
        V = leg(x, deg); idx = [(a, b) for a in range(deg+1) for b in range(deg+1) if a+b <= deg]
        return np.stack([np.outer(V[:, a], V[:, b]).ravel() for a, b in idx], 1)
    Phi_f = jnp.asarray(cols(xf)); Phi = jnp.asarray(cols(xs)); X1f, X2f = map(lambda a: jnp.asarray(a.ravel()), np.meshgrid(xf, xf, indexing='ij')); X1, X2 = map(lambda a: jnp.asarray(a.ravel()), np.meshgrid(xs, xs, indexing='ij'))
    def ridges(psi, x1, x2):
        ang, s, lw, kap = psi[:, 0], psi[:, 1], psi[:, 2], psi[:, 3]
        d = jnp.cos(ang)[:, None]*(x1[None]-.5)+jnp.sin(ang)[:, None]*(x2[None]-.5); tt = -jnp.sin(ang)[:, None]*(x1[None]-.5)+jnp.cos(ang)[:, None]*(x2[None]-.5)
        return jnp.tanh((d+(kap[:, None]*tt**2 if curv else 0.)-s[:, None])/jnp.exp(lw)[:, None]).T
    def resid(psi, u, phi, x1, x2):
        A = jnp.concatenate([phi, ridges(psi, x1, x2)], 1); G = A.T@A+1e-10*jnp.eye(A.shape[1]); c = jnp.linalg.solve(G, A.T@u)
        return ((A@c-u)**2).sum()
    Pf = jnp.asarray(P[:, ::st, ::st].reshape(n, -1)); Pfull = jnp.asarray(P.reshape(n, -1))
    # initial guesses from the patch gradient
    gx, gy = np.gradient(P[:, ::st, ::st], axis=(1, 2)); g2 = gx**2+gy**2; rng = np.random.default_rng(seed); init = np.zeros((n, starts, J, 4))
    for i in range(n):
        w = g2[i].ravel(); order = np.argsort(-w)
        for s_ in range(starts):
            for j in range(J):
                q = order[min(len(order)-1, int(rng.integers(0, max(1, len(order)//20)))) if s_ else j*max(1, len(order)//50)]; a = np.arctan2(gy[i].ravel()[q], gx[i].ravel()[q])+(0 if s_ < 2 else rng.normal(0, .3))
                px, py = xf[q//mf]-.5, xf[q % mf]-.5; init[i, s_, j] = [a, np.cos(a)*px+np.sin(a)*py, np.log(.05*(1+s_ % 3)), 0.]
    opt = optax.adam(3e-2)
    @jax.jit
    def run(psi0, u):
        loss = lambda p: resid(p, u, Phi_f, X1f, X2f)
        def body(carry, _):
            p, st_ = carry; g = jax.grad(loss)(p); g = jnp.where(jnp.isfinite(g), g, 0.); up, st_ = opt.update(g, st_); p = optax.apply_updates(p, up); p = p.at[:, 2].set(jnp.clip(p[:, 2], jnp.log(2e-3), jnp.log(2.)))
            return (p, st_), None
        (p, _), _ = jax.lax.scan(body, (psi0, opt.init(psi0)), None, length=steps)
        return p, loss(p)
    vr = jax.jit(jax.vmap(jax.vmap(run, in_axes=(0, None)), in_axes=(0, 0))); out = np.zeros(n)
    full = jax.jit(jax.vmap(lambda p, u: resid(p, u, Phi, X1, X2)))
    for a in range(0, n, 512):
        p, l = vr(jnp.asarray(init[a:a+512]), Pf[a:a+512]); l = np.where(np.isfinite(np.asarray(l)), np.asarray(l), np.inf); best = np.argmin(l, 1)
        pb = jnp.asarray(np.asarray(p)[np.arange(len(best)), best]); out[a:a+512] = np.asarray(full(pb, Pfull[a:a+512]))
    return out


if __name__ == '__main__':
    import common as C
    out = {}; summ = {}
    reps = [('front_deg1_J1', 1, 1, 3+5), ('front_deg2_J2', 2, 2, 6+10)]
    for case in C.DEV_CASES[1:]:                      # B, C, D (A is a smooth control without fronts)
        for k, u in enumerate(C.dev_fields(case), 1):
            for l in [3, 4, 5]:
                for name, deg, J, lat in reps:
                    t0 = time.time(); r = front_fit(C.patches(u, l), deg, J); out[f'{case}|t{k}|L{l}|{name}'] = r
                    print(f'{case} t{k} L{l} {name} ({lat}/leaf) err {100*np.sqrt(r.sum()/(u**2).sum()):.3f}% {time.time()-t0:.0f}s', flush=True)
            np.savez_compressed(f'{C.HERE}/out/leaf_control.npz', **out)
