"""Stage 1: 2D Burgers on a fixed uniform tree whose leaves are trained decoder patches u = a + s g(z, xi; c).

Unknowns per leaf: theta = (z (k), a, s). Time derivative = per-leaf Galerkin projection of the discontinuous-Galerkin form onto
the decoder tangent space (no global system):

    (J^T W J) theta_dot = J^T W [ -u (u_x + u_y) + nu Lap u ]                     volume, strong form (derivatives by autodiff in xi)
                          + (1/h) sum_faces J_f^T W_f [ -(Fhat.n - F(u-).n)       local Lax-Friedrichs correction
                                                        + nu ( {du/dn} - du-/dn - (pen/h) (u- - u+) ) ]   interior penalty (IIPG)

J = d u / d theta at the quadrature points. Walls: mirrored outside state u+ = -u-. The constant is in the tangent space (column a),
so the scheme conserves the leaf integral up to quadrature. The z columns are scaled by s so flat leaves stay well conditioned;
`damp` adds a relative Tikhonov term. Explicit RK4.
"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import model as M, common as C


def point(pd, H, xi):
    """Decoder value at one point from the per-leaf hypernetwork outputs H."""
    W, b, g2, b2, g3, b3 = H
    h1 = jnp.tanh(W@(2*xi-1)+b); h2 = jax.nn.gelu(g2*(h1@pd['l2']['W']+pd['l2']['b'])+b2); h3 = jax.nn.gelu(g3*(h2@pd['l3']['W']+pd['l3']['b'])+b3)
    return (jnp.concatenate([h3, h1])@pd['out']['W']+pd['out']['b'])[0]


class Solver:
    def __init__(self, dec, level, nq, nu=C.NU, pen=10., damp=1e-10, sfloor=1e-6, K=8, dtype=jnp.float64, nf=None):
        self.level, self.n, self.h, self.K, self.nq, self.nf, self.dt_ = level, 1 << level, 2.**-level, K, nq, nf or nq, dtype
        n, h = self.n, self.h; pd = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype), dec); c = float(M.cfeat(level, nu)); self.pd = pd; self.c = c
        g, w = np.polynomial.legendre.leggauss(nq); x = (g+1)/2; w = w/2; X, Y = np.meshgrid(x, x, indexing='ij')
        vp = jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1), dtype); vw = jnp.asarray(np.outer(w, w).ravel(), dtype)
        g, w = np.polynomial.legendre.leggauss(self.nf); t = (g+1)/2; fw = jnp.asarray(w/2, dtype); o = np.ones_like(t); zz = np.zeros_like(t)
        fp = jnp.asarray(np.stack([np.stack([zz, t], -1), np.stack([o, t], -1), np.stack([t, zz], -1), np.stack([t, o], -1)]).reshape(-1, 2), dtype)   # faces: x-low, x-high, y-low, y-high
        hyp = lambda z: M.hyper(pd, z, c)

        def leaf(th):
            z, a, s = th[:K], th[K], th[K+1]; H = hyp(z); dH = jax.jacfwd(hyp)(z); se = jnp.where(jnp.abs(s) < sfloor, sfloor, s)
            def vg(xi):
                gv, (gH, gx) = jax.value_and_grad(lambda HH, x: point(pd, HH, x), argnums=(0, 1))(H, xi)
                return gv, gx, sum(jnp.tensordot(a_, b_, a_.ndim) for a_, b_ in zip(gH, dH))
            def lap(xi):
                d2 = lambda v: jax.jvp(lambda x: jax.jvp(lambda y: point(pd, H, y), (x,), (v,))[1], (xi,), (v,))[1]
                return d2(jnp.asarray([1., 0.], dtype))+d2(jnp.asarray([0., 1.], dtype))
            gv, gx, Jz = jax.vmap(vg)(vp); lp = jax.vmap(lap)(vp); gf, gxf, Jzf = jax.vmap(vg)(fp)
            col = lambda Jz_, g_: jnp.concatenate([Jz_*(s/se), jnp.ones_like(g_)[:, None], g_[:, None]], 1)
            return dict(u=a+s*gv, du=s*gx/h, lap=s*lp/h**2, J=col(Jz, gv), uf=(a+s*gf).reshape(4, -1), duf=(s*gxf/h).reshape(4, -1, 2), Jf=col(Jzf, gf).reshape(4, self.nf, K+2), se=se)

        def nb(A, own):
            """Neighbour traces. A, own: (n, n, 4, nf); returns the outside state for each of the 4 faces (walls: `own` rule applied by caller)."""
            return jnp.stack([jnp.roll(A[:, :, 1], 1, 0).at[0].set(own[0, :, 0]), jnp.roll(A[:, :, 0], -1, 0).at[-1].set(own[-1, :, 1]),
                              jnp.roll(A[:, :, 3], 1, 1).at[:, 0].set(own[:, 0, 2]), jnp.roll(A[:, :, 2], -1, 1).at[:, -1].set(own[:, -1, 3])], 2)

        sg = jnp.asarray([-1., 1., -1., 1.], dtype)[None, None, :, None]

        def system(th):
            L = jax.vmap(leaf)(th); r = -L['u']*(L['du'][..., 0]+L['du'][..., 1])+nu*L['lap']
            A = jnp.einsum('lqi,q,lqj->lij', L['J'], vw, L['J']); b = jnp.einsum('lqi,q,lq->li', L['J'], vw, r)
            um = L['uf'].reshape(n, n, 4, -1); dn = jnp.stack([L['duf'][:, 0, :, 0], L['duf'][:, 1, :, 0], L['duf'][:, 2, :, 1], L['duf'][:, 3, :, 1]], 1).reshape(n, n, 4, -1)
            up = nb(um, -um); dp = nb(dn, dn); al = jnp.maximum(jnp.abs(um), jnp.abs(up))
            fl = -(.5*sg*(.5*up*up-.5*um*um)-.5*al*(up-um))+nu*(.5*sg*(dp-dn)-pen/h*(um-up))
            b = b+jnp.einsum('lfqi,q,lfq->li', L['Jf'], fw, fl.reshape(n*n, 4, -1))/h
            return A, b, L['se'], jnp.max(jnp.abs(um))

        def rate(th):
            A, b, se, _ = system(th); d = jnp.diagonal(A, axis1=1, axis2=2); reg = damp*(d+d.mean(1, keepdims=True))
            w = jnp.linalg.solve((A+jax.vmap(jnp.diag)(reg)).astype(jnp.float64), b.astype(jnp.float64)[..., None])[..., 0].astype(dtype)
            return jnp.concatenate([w[:, :K]/se[:, None], w[:, K:]], 1)

        @jax.jit
        def advance(th, dt, nsteps):
            def step(i, th):
                k1 = rate(th); k2 = rate(th+.5*dt*k1); k3 = rate(th+.5*dt*k2); k4 = rate(th+dt*k3)
                return th+dt/6*(k1+2*k2+2*k3+k4)
            return jax.lax.fori_loop(0, nsteps, step, th)

        @jax.jit
        def diag(th):
            A, b, se, umax = system(th); d = jnp.sqrt(jnp.diagonal(A, axis1=1, axis2=2))+1e-300; ev = jnp.linalg.eigvalsh((A/(d[:, :, None]*d[:, None, :])).astype(jnp.float64))
            return jnp.sqrt(jnp.maximum(ev[:, -1], 0)/jnp.maximum(ev[:, 0], 1e-300)), umax

        self.advance, self.diag, self.rate = advance, diag, jax.jit(rate); self.points_per_leaf = nq*nq+4*self.nf

    def render(self, th):
        """Field on the 1024^2 cell-centre grid (double precision)."""
        l = self.level; m = C.N >> l; x = (np.arange(m)+.5)/m; X, Y = np.meshgrid(x, x, indexing='ij'); xi = jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1)); K = self.K
        pd = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), self.pd)
        if not hasattr(self, '_r'): self._r = jax.jit(jax.vmap(lambda t: t[K]+t[K+1]*M.decode(pd, t[:K], self.c, xi)))
        th = jnp.asarray(th, jnp.float64); G = np.concatenate([np.asarray(self._r(th[i:i+64])) for i in range(0, len(th), 64)])
        return C.unpatch(G.reshape(-1, m, m), l)


def make_fit(params, l, K=8, iters=20, FT=jnp.float32):
    """Encoder guess + per-leaf Levenberg-Marquardt fit of a 1024^2 field (as in stage 0); returns theta (n*n, K+2) in physical units."""
    m = C.N >> l; st = 2 if l == 3 else 1; c = float(M.cfeat(l)); pfit = jax.tree_util.tree_map(lambda x: jnp.asarray(x, FT), params['dec']); p64 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), params)
    x = (np.arange(m)+.5)/m; x = x[st//2::st]; X, Y = np.meshgrid(x, x, indexing='ij'); xf = jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1), FT)
    def model(th, x): return th[K]+th[K+1]*M.decode(pfit, th[:K], c, x)
    def fit1(th, y):
        res = lambda t: model(t, xf)-y; cost = lambda t: (res(t).astype(jnp.float64)**2).sum()
        def body(carry, _):
            t, lam, f = carry; r = res(t).astype(jnp.float64); J = jax.jacfwd(res)(t).astype(jnp.float64); A = J.T@J; g = J.T@r
            d = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -g); tn = t+d.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
            return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
        (t, _, _), _ = jax.lax.scan(body, (th, 1e-2, cost(th)), None, length=iters)
        return t
    @jax.jit
    def run(P, do_fit):
        Y, a, s = M.normalize(P); z = M.encode(p64['enc'][str(l)], Y); th0 = jnp.concatenate([z, jnp.zeros((len(P), 1)), jnp.ones((len(P), 1))], 1)
        Yf = Y[:, st//2::st, st//2::st].reshape(len(P), -1); th = jnp.where(do_fit, jax.vmap(fit1)(th0.astype(FT), Yf.astype(FT)).astype(jnp.float64), th0)
        return jnp.concatenate([th[:, :K], (a+s*th[:, K])[:, None], (s*th[:, K+1])[:, None]], 1)
    def fit(u, do_fit=True):
        P = C.patches(u, l); ch = {3: 32, 4: 128, 5: 256, 6: 512}[l]
        return np.concatenate([np.asarray(run(jnp.asarray(P[i:i+ch]), do_fit)) for i in range(0, len(P), ch)])
    return fit
