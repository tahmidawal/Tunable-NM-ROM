"""Stage 1b, attempt 3: mixed polynomial / decoder leaves on the fixed uniform tree, strong form (the stage 1 scheme of dsolve.py).

Every leaf supplies the same data at its nq x nq Gauss nodes and 4 x nq face nodes: u, grad u, Lap u, and face traces of u and of
its normal derivative. A polynomial leaf (degree `pdeg` orthonormal Legendre, as in the patch tree) gets them from small tables; a
decoder leaf gets them from the network (value, xi-gradient and latent tangent from one reverse pass, Laplacian by nested forward
mode), in single precision if asked. One formula then serves both kinds:

    test functions v_i (decoder: columns of J = du/d(z, a, s); polynomial: the basis functions, mass matrix = identity)
    M theta_dot = sum_q w v_i [ -u (u_x + u_y) + nu Lap u ] + (1/h) sum_faces w v_i [ Lax-Friedrichs correction + interior penalty ]

Only decoder leaves cost network evaluations. Switching (from the solver's own field, never the reference): polynomial -> decoder
when the highest-degree shell of the polynomial exceeds tol_up (the patch tree's sensor); decoder -> polynomial when the part of the
decoder leaf's nodal field that a degree-`pdeg` polynomial cannot hold falls below tol_dn.
"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import model as M, common as C, dsolve as D, nsolve as NS
from atree import dg, tree as T


class Strong(NS.Mixed):
    def __init__(self, params, level, nq, nu=C.NU, K=8, f32=True, pdeg=3, damp=1e-10, sfloor=1e-6, penalty=10., fit_iters=10, tol_up=3e-3, tol_dn=1e-3):
        self.level, self.n, self.K, self.nq, self.q, self.tol_up, self.tol_dn = level, 1 << level, K, nq, pdeg+1, tol_up, tol_dn
        FT = jnp.float32 if f32 else jnp.float64; self.FT = FT; q = self.q; n = self.n; h = 1./n; self.ref3 = ref3 = dg.Ref(pdeg)
        self.lev, self.idx = T.uniform(level, 2); self.L = L = n*n; self.Lp = L+1                       # row L is a dummy that absorbs padding
        g, w = np.polynomial.legendre.leggauss(nq); x = (g+1)/2; w = w/2; X, Y = np.meshgrid(x, x, indexing='ij'); vw = jnp.asarray(np.outer(w, w).ravel()); fw = jnp.asarray(w)
        vp = np.stack([X.ravel(), Y.ravel()], -1); o = np.ones_like(x); zz = np.zeros_like(x)
        fp = np.stack([np.stack([zz, x], -1), np.stack([o, x], -1), np.stack([x, zz], -1), np.stack([x, o], -1)]).reshape(-1, 2); pts = jnp.asarray(np.concatenate([vp, fp]), FT); nv = nq*nq
        # polynomial tables: values, first and second derivatives at the nodes and at the two ends
        sc = np.sqrt(2*np.arange(q)+1)[None]; V = lambda xx, k: (2.**k)*np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1-k)@np.polynomial.legendre.legder(np.eye(q), k, axis=0)*sc if k else np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1)*sc
        B0, B1, B2 = (jnp.asarray(V(x, k)) for k in range(3)); e = jnp.asarray(V([0., 1.], 0)); de = jnp.asarray(V([0., 1.], 1))
        pd = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), params['dec']); c = float(M.cfeat(level, nu)); self.c = c; hyp = lambda z: M.hyper(pd, z, c)
        self.pd64 = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), params['dec'])

        def leafnet(t):
            z = t[:K].astype(FT); H = hyp(z); dH = jax.jacfwd(hyp)(z)
            def vg(xp):
                gv, (gH, gx) = jax.value_and_grad(lambda HH, y: D.point(pd, HH, y), argnums=(0, 1))(H, xp)
                return gv, gx, sum(jnp.tensordot(a_, b_, a_.ndim) for a_, b_ in zip(gH, dH))
            def lap(xp):
                d2 = lambda v: jax.jvp(lambda a: jax.jvp(lambda y: D.point(pd, H, y), (a,), (v,))[1], (xp,), (v,))[1]
                return d2(jnp.asarray([1., 0.], FT))+d2(jnp.asarray([0., 1.], FT))
            gv, gx, Jz = jax.vmap(vg)(pts); lp = jax.vmap(lap)(pts[:nv])
            return tuple(a.astype(jnp.float64) for a in (gv, gx, Jz, lp))

        def poly(Cp):
            """Polynomial leaves: u, du (physical), Lap u at volume nodes; traces and normal derivatives on the 4 faces."""
            ev = lambda A, Bm: jnp.einsum('xa,nab,yb->nxy', A, Cp, Bm).reshape(Cp.shape[0], -1)
            u = ev(B0, B0); du = jnp.stack([ev(B1, B0), ev(B0, B1)], -1)/h; lp = (ev(B2, B0)+ev(B0, B2))/h**2
            uf = jnp.stack([jnp.einsum('a,nab,tb->nt', e[0], Cp, B0), jnp.einsum('a,nab,tb->nt', e[1], Cp, B0), jnp.einsum('ta,nab,b->nt', B0, Cp, e[0]), jnp.einsum('ta,nab,b->nt', B0, Cp, e[1])], 1)
            dn = jnp.stack([jnp.einsum('a,nab,tb->nt', de[0], Cp, B0), jnp.einsum('a,nab,tb->nt', de[1], Cp, B0), jnp.einsum('ta,nab,b->nt', B0, Cp, de[0]), jnp.einsum('ta,nab,b->nt', B0, Cp, de[1])], 1)/h
            return u, du, lp, uf, dn

        def nb(A, own):
            A = A[:L].reshape(n, n, 4, nq); own = own[:L].reshape(n, n, 4, nq)
            return jnp.stack([jnp.roll(A[:, :, 1], 1, 0).at[0].set(own[0, :, 0]), jnp.roll(A[:, :, 0], -1, 0).at[-1].set(own[-1, :, 1]),
                              jnp.roll(A[:, :, 3], 1, 1).at[:, 0].set(own[:, 0, 2]), jnp.roll(A[:, :, 2], -1, 1).at[:, -1].set(own[:, -1, 3])], 2).reshape(L, 4, nq)

        sg = jnp.asarray([-1., 1., -1., 1.])[None, :, None]

        def fields(th, Cp, act):
            gv, gx, Jz, lp = jax.vmap(leafnet)(th); a = th[:, K, None]; s = th[:, K+1, None]
            u, du, lap_, uf, dn = poly(Cp); ud = a+s*gv; dd = s[..., None]*gx/h
            u = u.at[act].set(ud[:, :nv]); du = du.at[act].set(dd[:, :nv]); lap_ = lap_.at[act].set(s*lp/h**2)
            uf = uf.at[act].set(ud[:, nv:].reshape(-1, 4, nq)); ddf = dd[:, nv:].reshape(-1, 4, nq, 2)
            dn = dn.at[act].set(jnp.stack([ddf[:, 0, :, 0], ddf[:, 1, :, 0], ddf[:, 2, :, 1], ddf[:, 3, :, 1]], 1))
            return u, du, lap_, uf, dn, gv, Jz

        def rate(th, Cp, act, valid):
            u, du, lap_, uf, dn, gv, Jz = fields(th, Cp, act); r = -u*(du[..., 0]+du[..., 1])+nu*lap_
            um = uf[:L]; up = nb(uf, -uf); dp = nb(dn, dn); al = jnp.maximum(jnp.abs(um), jnp.abs(up))
            fl = -(.5*sg*(.5*up*up-.5*um*um)-.5*al*(up-um))+nu*(.5*sg*(dp-dn[:L])-penalty/h*(um-up)); fl = jnp.concatenate([fl, jnp.zeros((1, 4, nq))])
            # polynomial leaves (mass = identity)
            rv = (r*vw).reshape(-1, nq, nq); wf = fl*fw
            dC = jnp.einsum('xa,nxy,yb->nab', B0, rv, B0)+(jnp.einsum('a,nt,tb->nab', e[0], wf[:, 0], B0)+jnp.einsum('a,nt,tb->nab', e[1], wf[:, 1], B0)
                                                           + jnp.einsum('ta,nt,b->nab', B0, wf[:, 2], e[0])+jnp.einsum('ta,nt,b->nab', B0, wf[:, 3], e[1]))/h
            pm = jnp.ones(L+1).at[act].set(0.).at[L].set(0.)
            # decoder leaves: projection onto the tangent space
            s = th[:, K+1]; se = jnp.where(jnp.abs(s) < sfloor, sfloor, s)
            J = jnp.concatenate([Jz*(s/se)[:, None, None], jnp.ones_like(gv)[..., None], gv[..., None]], -1); Jv = J[:, :nv]; Jf = J[:, nv:].reshape(-1, 4, nq, K+2)
            A = jnp.einsum('nqi,q,nqj->nij', Jv, vw, Jv); bv = jnp.einsum('nqi,q,nq->ni', Jv, vw, r[act]); b = bv+jnp.einsum('nfti,nft->ni', Jf, wf[act])/h; d = jnp.diagonal(A, axis1=1, axis2=2)
            wv = jnp.linalg.solve(A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))), b[..., None])[..., 0]
            res = jnp.sqrt((vw*(r[act]-jnp.einsum('nqi,ni->nq', Jv, jnp.linalg.solve(A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))), bv[..., None])[..., 0]))**2).sum(1)/((vw*r[act]**2).sum(1)+1e-300))
            dnm = jnp.sqrt(d)+1e-300; ev = jnp.linalg.eigvalsh(A/(dnm[:, :, None]*dnm[:, None, :]))
            return jnp.concatenate([wv[:, :K]/se[:, None], wv[:, K:]], 1)*valid[:, None], dC*pm[:, None, None], res, jnp.sqrt(jnp.maximum(ev[:, -1], 0)/jnp.maximum(ev[:, 0], 1e-300))

        @jax.jit
        def advance(th, Cp, act, valid, dt, nsteps):
            f = lambda a, b: rate(a, b, act, valid)[:2]
            def step(i, s):
                th, Cp = s; k1 = f(th, Cp); k2 = f(th+.5*dt*k1[0], Cp+.5*dt*k1[1]); k3 = f(th+.5*dt*k2[0], Cp+.5*dt*k2[1]); k4 = f(th+dt*k3[0], Cp+dt*k3[1])
                return th+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), Cp+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            return jax.lax.fori_loop(0, nsteps, step, (th, Cp))

        @jax.jit
        def sense(th, Cp, act):
            u = fields(th, Cp, act)[0]; low = jnp.einsum('xa,nxy,yb->nab', B0, (u*vw).reshape(-1, nq, nq), B0)       # degree-pdeg projection of every leaf's nodal field
            top = jnp.sqrt((Cp**2*jnp.asarray(np.indices((q, q)).max(0) == q-1)).sum((1, 2)))
            hi = jnp.sqrt((vw*(u-jnp.einsum('xa,nab,yb->nxy', B0, low, B0).reshape(u.shape))**2).sum(1))
            return top, hi, jnp.max(jnp.abs(u[:L])), low

        self.fields = jax.jit(fields); self.nodes = x; self.vw = np.outer(w, w).ravel()
        self.advance, self.rate, self.sense = advance, jax.jit(rate), sense; self.points_per_decoder_leaf = nv+4*nq
        self._setup_fit(params, pd, c, FT, fit_iters, int(round(np.log2(C.NU/nu))))
