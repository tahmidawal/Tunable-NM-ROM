"""Stage C (i): weakly compressible Navier-Stokes on a FIXED periodic uniform tree with mixed leaves.

Unknown fields [r, m_x, m_y] (as atree.solver.weakly_compressible):
    r_t + div(m) = nu Lap r,      m_t + div(m m / r) + c^2 grad r = nu Lap m,      velocity = m / r.
Every leaf holds r as a degree-3 polynomial (16 numbers). The momentum pair of a leaf is either
  polynomial : two degree-3 polynomials (32 numbers), or
  reduced    : m = (a_x, a_y) + s g(z, xi; c)  (trained vector decoder, k + 3 numbers), or m = Phi(xi) z (linear POD control).
Scheme = nonlinear/msolve.py (class Strong) generalised to three coupled fields and periodic faces: strong form at nq x nq Gauss nodes,
Lax-Friedrichs face correction with speed |u_n| + c, interior penalty for the viscous terms; a polynomial field is projected on its
orthonormal basis, a reduced momentum leaf on its tangent space ((k+3) x (k+3) solve per leaf); explicit RK4, one global step.
Switching polynomial <-> reduced momentum uses the solver's own state only (tol_up, tol_dn as in msolve.py).
"""
import os, pickle, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import nscommon as C, nsmodel as M
from atree import dg, tree as T


def load_model(tag):
    for p in (f'{C.SHARED}/models/model_{tag}.pkl', f'{C.LANE}/results/nsdt{tag}/output/model_{tag}.pkl'):
        if os.path.exists(p): return pickle.load(open(p, 'rb'))
    raise FileNotFoundError(tag)


class Fixed:
    def __init__(self, model, level, nu, cs, nq=16, f32=True, pdeg=3, damp=1e-10, sfloor=1e-6, penalty=10., tol_up=3e-3, tol_dn=1e-3, fit_iters=10, pod=None, cfl=.7):
        """model: dict(params, k) from job_train.py. cs: artificial sound speed. pod: (m, m, 2, nmodes) array -> linear control leaves instead of the decoder."""
        self.level, self.n, self.nq, self.q, self.nu, self.cs, self.tol_up, self.tol_dn, self.cfl, self.penalty = level, 1 << level, nq, pdeg+1, nu, cs, tol_up, tol_dn, cfl, penalty
        FT = jnp.float32 if f32 else jnp.float64; self.FT = FT; q = self.q; n = self.n; h = 1./n; self.h = h; self.ref3 = ref3 = dg.Ref(pdeg); c2 = cs*cs
        self.lev, self.idx = T.uniform(level, 2); self.L = L = n*n; self.Lp = L+1
        g, w = np.polynomial.legendre.leggauss(nq); x = (g+1)/2; w = w/2; X, Y = np.meshgrid(x, x, indexing='ij'); vw = jnp.asarray(np.outer(w, w).ravel()); fw = jnp.asarray(w); nv = nq*nq; self.x, self.vw_np = x, np.outer(w, w).ravel()
        vp = np.stack([X.ravel(), Y.ravel()], -1); o = np.ones_like(x); zz = np.zeros_like(x)
        fp = np.stack([np.stack([zz, x], -1), np.stack([o, x], -1), np.stack([x, zz], -1), np.stack([x, o], -1)]).reshape(-1, 2); pts_np = np.concatenate([vp, fp]); pts = jnp.asarray(pts_np, FT)
        sc = np.sqrt(2*np.arange(q)+1)[None]
        V = lambda xx, k: (2.**k)*np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1-k)@np.polynomial.legendre.legder(np.eye(q), k, axis=0)*sc if k else np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1)*sc
        B0, B1, B2 = (jnp.asarray(V(x, k)) for k in range(3)); e = jnp.asarray(V([0., 1.], 0)); de = jnp.asarray(V([0., 1.], 1)); self.B0 = np.asarray(B0)
        self.linear = pod is not None; self.cf = cf = float(C.cfeat(level, nu))
        if self.linear:
            # POD modes (given on m x m cell centres) are represented by their degree-(nq-1) tensor Legendre projection, so that derivatives exist
            m = pod.shape[0]; xm = (np.arange(m)+.5)/m; Lg = lambda xx, k=0: (2.**k)*np.polynomial.legendre.legvander(2*np.asarray(xx)-1, nq-1-k)@np.polynomial.legendre.legder(np.eye(nq), k, axis=0) if k else np.polynomial.legendre.legvander(2*np.asarray(xx)-1, nq-1)
            Pm = np.linalg.pinv(Lg(xm)); co = np.einsum('ax,xycj,by->abcj', Pm, pod, Pm); cst = np.zeros((nq, nq, 2, 2)); cst[0, 0, 0, 0] = cst[0, 0, 1, 1] = 1.; co = np.concatenate([co, cst], -1)
            ev2 = lambda A, Bm: np.einsum('pa,abcj,pb->pcj', A, co, Bm)        # tables at point lists (paired x, y)
            px, py = pts_np[:, 0], pts_np[:, 1]; Phi = ev2(Lg(px), Lg(py)); dPhi = np.stack([ev2(Lg(px, 1), Lg(py)), ev2(Lg(px), Lg(py, 1))], -2); lPhi = (ev2(Lg(px, 2), Lg(py))+ev2(Lg(px), Lg(py, 2)))[:nv]
            Phi, dPhi, lPhi = map(jnp.asarray, (Phi, dPhi, lPhi)); self.K = K = co.shape[-1]-3; self.NT = NT = co.shape[-1]; self.pod_coef = co
            def leafnet(t): return Phi@t, dPhi@t, lPhi@t                          # (npts, 2), (npts, 2, 2), (nv, 2)
        else:
            self.K = K = model['k']; self.NT = NT = K+3; pd = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), model['params']['dec'])
            self.pd64 = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), model['params']['dec']); hyp = lambda z: M.hyper(pd, z, jnp.asarray(cf, FT)); f = lambda HH, y: M.point(pd, HH, y)
            def leafnet(t):
                z = t[:K].astype(FT); H = hyp(z); dH = jax.jacfwd(hyp)(z)
                def vg(xp):
                    gH, gx = jax.jacrev(f, argnums=(0, 1))(H, xp)
                    return f(H, xp), gx, sum(jnp.tensordot(a_, b_, a_.ndim-1) for a_, b_ in zip(gH, dH))
                def lap(xp):
                    d2 = lambda v: jax.jvp(lambda a: jax.jvp(lambda y: f(H, y), (a,), (v,))[1], (xp,), (v,))[1]
                    return d2(jnp.asarray([1., 0.], FT))+d2(jnp.asarray([0., 1.], FT))
                gv, gx, Jz = jax.vmap(vg)(pts); lp = jax.vmap(lap)(pts[:nv])
                return tuple(a.astype(jnp.float64) for a in (gv, gx, Jz, lp))

        def poly(Cf):
            """Polynomial fields (Lp, F, q, q): values, gradients, Laplacian at the volume nodes; traces and normal-axis derivatives on the 4 faces."""
            ev = lambda A, Bm: jnp.einsum('xa,nfab,yb->nfxy', A, Cf, Bm).reshape(Cf.shape[0], Cf.shape[1], -1)
            u = ev(B0, B0); du = jnp.stack([ev(B1, B0), ev(B0, B1)], -1)/h; lp = (ev(B2, B0)+ev(B0, B2))/h**2
            fc = lambda E: jnp.stack([jnp.einsum('a,nfab,tb->nft', E[0], Cf, B0), jnp.einsum('a,nfab,tb->nft', E[1], Cf, B0), jnp.einsum('ta,nfab,b->nft', B0, Cf, E[0]), jnp.einsum('ta,nfab,b->nft', B0, Cf, E[1])], 2)
            return u, du, lp, fc(e), fc(de)/h

        def nb(A):
            A = A[:L].reshape((n, n)+A.shape[1:])                                # (n, n, F, 4, nq), periodic
            return jnp.stack([jnp.roll(A[:, :, :, 1], 1, 0), jnp.roll(A[:, :, :, 0], -1, 0), jnp.roll(A[:, :, :, 3], 1, 1), jnp.roll(A[:, :, :, 2], -1, 1)], 3).reshape((L,)+A.shape[2:])

        def fields(th, Cf, act):
            u, du, lap_, uf, dn = poly(Cf); mv = jnp.moveaxis
            if self.linear:
                md, dd, ld = jax.vmap(leafnet)(th); dd = dd/h; ld = ld/h**2; gv = Jz = None
            else:
                gv, gx, Jz, lp = jax.vmap(leafnet)(th); a = th[:, None, K:K+2]; s = th[:, K+2, None, None]; md = a+s*gv; dd = s[..., None]*gx/h; ld = s*lp/h**2
            u = u.at[act, 1:].set(mv(md[:, :nv], 2, 1)); du = du.at[act, 1:].set(mv(dd[:, :nv], 2, 1)); lap_ = lap_.at[act, 1:].set(mv(ld, 2, 1))
            uf = uf.at[act, 1:].set(mv(md[:, nv:].reshape(-1, 4, nq, 2), 3, 1)); ddf = dd[:, nv:].reshape(-1, 4, nq, 2, 2)
            dn = dn.at[act, 1:].set(mv(jnp.stack([ddf[:, 0, :, :, 0], ddf[:, 1, :, :, 0], ddf[:, 2, :, :, 1], ddf[:, 3, :, :, 1]], 1), 3, 1))
            return u, du, lap_, uf, dn, gv, Jz

        sg = jnp.asarray([-1., 1., -1., 1.]); kax = (0, 0, 1, 1)
        def Fk(U, k):
            r = U[:, 0]; mk = U[:, 1+k]
            return jnp.stack([mk, U[:, 1]*mk/r+(c2*r if k == 0 else 0.), U[:, 2]*mk/r+(c2*r if k == 1 else 0.)], 1)

        def rate(th, Cf, act, valid):
            u, du, lap_, uf, dn, gv, Jz = fields(th, Cf, act); r = u[:, 0]; ir = 1./r; m = u[:, 1:]; dr = du[:, 0]; dm = du[:, 1:]; div = dm[:, 0, :, 0]+dm[:, 1, :, 1]
            R = [-div+nu*lap_[:, 0]]
            for c_ in (0, 1): R.append(-((dm[:, c_, :, 0]*m[:, 0]+dm[:, c_, :, 1]*m[:, 1])*ir+m[:, c_]*div*ir-m[:, c_]*(m[:, 0]*dr[..., 0]+m[:, 1]*dr[..., 1])*ir*ir)-c2*dr[..., c_]+nu*lap_[:, 1+c_])
            R = jnp.stack(R, 1); um = uf[:L]; up = nb(uf); dp = nb(dn); fl = []
            for f_ in range(4):
                k = kax[f_]; a_, b_ = um[:, :, f_], up[:, :, f_]; al = jnp.maximum(jnp.abs(a_[:, 1+k]/a_[:, 0]), jnp.abs(b_[:, 1+k]/b_[:, 0]))+cs
                fl.append(-(.5*sg[f_]*(Fk(b_, k)-Fk(a_, k))-.5*al[:, None]*(b_-a_))+nu*(.5*sg[f_]*(dp[:, :, f_]-dn[:L, :, f_])-penalty/h*(a_-b_)))
            fl = jnp.concatenate([jnp.stack(fl, 2), jnp.zeros((1, 3, 4, nq))]); wf = fl*fw; rv = (R*vw).reshape(R.shape[0], 3, nq, nq)
            dC = jnp.einsum('xa,nfxy,yb->nfab', B0, rv, B0)+(jnp.einsum('a,nft,tb->nfab', e[0], wf[:, :, 0], B0)+jnp.einsum('a,nft,tb->nfab', e[1], wf[:, :, 1], B0)
                                                             + jnp.einsum('ta,nft,b->nfab', B0, wf[:, :, 2], e[0])+jnp.einsum('ta,nft,b->nfab', B0, wf[:, :, 3], e[1]))/h
            pm = jnp.ones((L+1, 3)).at[act, 1:].set(0.).at[L].set(0.); Rm = jnp.moveaxis(R[act, 1:], 1, 2); wfa = wf[act, 1:]                # Rm (na, nv, 2); wfa (na, 2, 4, nq)
            if self.linear:
                J = jnp.broadcast_to(Phi[None], (th.shape[0],)+Phi.shape); se = jnp.ones(th.shape[0])
            else:
                s = th[:, K+2]; se = jnp.where(jnp.abs(s) < sfloor, sfloor, s)
                J = jnp.concatenate([Jz*(s/se)[:, None, None, None], jnp.broadcast_to(jnp.eye(2)[None, None], gv.shape[:2]+(2, 2)), gv[..., None]], -1)
            Jv = J[:, :nv]; Jf = J[:, nv:].reshape(-1, 4, nq, 2, NT)
            A = jnp.einsum('nqci,q,nqcj->nij', Jv, vw, Jv); bv = jnp.einsum('nqci,q,nqc->ni', Jv, vw, Rm); b = bv+jnp.einsum('nftci,ncft->ni', Jf, wfa)/h; d = jnp.diagonal(A, axis1=1, axis2=2)
            Ad = A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))); wv = jnp.linalg.solve(Ad, b[..., None])[..., 0]
            eta = jnp.sqrt((vw[:, None]*(Rm-jnp.einsum('nqci,ni->nqc', Jv, jnp.linalg.solve(Ad, bv[..., None])[..., 0]))**2).sum((1, 2))/((vw[:, None]*Rm**2).sum((1, 2))+1e-300))
            thd = wv if self.linear else jnp.concatenate([wv[:, :K]/se[:, None], wv[:, K:]], 1)
            return jnp.where(valid[:, None] > 0, thd, 0.), jnp.where(pm[:, :, None, None] > 0, dC, 0.), eta

        @jax.jit
        def advance(th, Cf, act, valid, dt, nsteps):
            f = lambda a, b: rate(a, b, act, valid)[:2]
            def step(i, s):
                th, Cf = s; k1 = f(th, Cf); k2 = f(th+.5*dt*k1[0], Cf+.5*dt*k1[1]); k3 = f(th+.5*dt*k2[0], Cf+.5*dt*k2[1]); k4 = f(th+dt*k3[0], Cf+dt*k3[1])
                return th+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), Cf+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            return jax.lax.fori_loop(0, nsteps, step, (th, Cf))

        shell = jnp.asarray(np.indices((q, q)).max(0) == q-1)
        @jax.jit
        def sense(th, Cf, act):
            u = fields(th, Cf, act)[0][:, 1:]; low = jnp.einsum('xa,nfxy,yb->nfab', B0, (u*vw).reshape(-1, 2, nq, nq), B0)        # degree-pdeg projection of every leaf's nodal momentum
            top = jnp.sqrt((Cf[:, 1:]**2*shell).sum((1, 2, 3))); hi = jnp.sqrt((vw*(u-jnp.einsum('xa,nfab,yb->nfxy', B0, low, B0).reshape(u.shape))**2).sum((1, 2)))
            return top, hi, jnp.max(jnp.abs(u[:L])), low

        self.fields = jax.jit(fields); self.advance, self.rate, self.sense = advance, jax.jit(rate), sense; self.points_per_reduced_leaf = nv+4*nq
        # ---- fits and rendering (host side helpers) -----------------------------------------------------------------------------------
        self.m = C.N >> level; self.mfit = mf = C.PX[level] if level in C.PX else self.m; xs = (np.arange(mf)+.5)/mf; xsc = (np.arange(self.m)+.5)/self.m
        self.tab = ref3.phi(xsc); self.tab_fit = ref3.phi(xs); xa = jnp.asarray(np.stack([a_.ravel() for a_ in np.meshgrid(xsc, xsc, indexing='ij')], -1)); xf = jnp.asarray(np.stack([a_.ravel() for a_ in np.meshgrid(xs, xs, indexing='ij')], -1), FT)
        if self.linear:
            Lx = np.polynomial.legendre.legvander(2*xs-1, nq-1); Ff = np.einsum('xa,abcj,yb->xycj', Lx, co, Lx).reshape(-1, NT); Fp = np.linalg.pinv(Ff)
            self._fit = lambda Pb, it: np.asarray(Pb).reshape(len(Pb), -1)@Fp.T
            La = np.polynomial.legendre.legvander(2*xsc-1, nq-1); Fa = np.einsum('xa,abcj,yb->xycj', La, co, La); self._render = lambda t: np.einsum('xycj,nj->nxyc', Fa, np.asarray(t))
        else:
            enc = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), model['params']['enc'][str(level)]); cfT = jnp.asarray(cf, FT)
            def mdl(t, xx): return t[K:K+2]+t[K+2]*M.decode(pd, t[:K], cfT, xx)
            def fit1(t0, y, iters):
                resf = lambda t: (mdl(t, xf)-y).ravel(); cost = lambda t: (resf(t).astype(jnp.float64)**2).sum()
                def body(carry, _):
                    t, lam, fv = carry; r_ = resf(t).astype(jnp.float64); J = jax.jacfwd(resf)(t).astype(jnp.float64); A = J.T@J
                    dd = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -(J.T@r_)); tn = t+dd.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < fv)
                    return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, fv)), None
                return jax.lax.scan(body, (t0, 1e-2, cost(t0)), None, length=iters)[0][0]
            def fitb(Pb, iters):
                Yn, a, s = M.normalize(Pb); z = M.encode(enc, Yn.astype(FT), jnp.full(len(Pb), cf, FT)); t0 = jnp.concatenate([z, jnp.zeros((len(Pb), 2), FT), jnp.ones((len(Pb), 1), FT)], 1)
                t = jax.vmap(lambda a_, b_: fit1(a_, b_, iters))(t0, Yn.reshape(len(Pb), -1, 2).astype(FT)).astype(jnp.float64)
                return jnp.concatenate([t[:, :K], a+s[:, None]*t[:, K:K+2], (s*t[:, K+2])[:, None]], 1)
            self._fit = jax.jit(fitb, static_argnums=1); self.fit_iters = fit_iters
            self._render = jax.jit(jax.vmap(lambda t: t[K:K+2]+t[K+2]*M.decode(self.pd64, t[:K], cf, xa).reshape(self.m, self.m, 2)))

    # ---------------------------------------------------------------- host side
    def fit(self, Pl, iters=None):
        """Momentum leaves on the fit grid (k, mf, mf, 2) -> theta (k, NT)."""
        out = []; nb = 16
        for i in range(0, len(Pl), nb):
            b = Pl[i:i+nb]; pad = np.concatenate([b, np.repeat(b[:1], nb-len(b), 0)]) if len(b) < nb else b
            out.append(np.asarray(self._fit(jnp.asarray(pad), iters or getattr(self, 'fit_iters', 0)))[:len(b)])
        return np.concatenate(out) if out else np.zeros((0, self.NT))

    def poly_pixels(self, Cl, fit=False):
        t = self.tab_fit if fit else self.tab; return np.einsum('xa,nfab,yb->nxyf', t, Cl, t)

    def pack(self, act, th):
        na = max(8, 8*int(np.ceil(len(act)/8))); a = np.full(na, self.L, np.int32); a[:len(act)] = act; t = np.zeros((na, self.NT)); t[:len(act)] = th
        if not self.linear: t[len(act):, self.K+2] = 1.
        v = np.zeros(na); v[:len(act)] = 1.
        return jnp.asarray(a), jnp.asarray(t), jnp.asarray(v)

    def render(self, state):
        """(r, u, v) on the 1024^2 cell-centre grid."""
        act, th, Cf = state; P = self.poly_pixels(np.asarray(Cf)[:self.L])                                    # (L, m, m, 3)
        if len(act): P[np.asarray(act), :, :, 1:] = np.concatenate([np.asarray(self._render(jnp.asarray(th[i:i+8]))) for i in range(0, len(act), 8)])
        n, m = self.n, self.m; G = P.reshape(n, n, m, m, 3).transpose(0, 2, 1, 3, 4).reshape(C.N, C.N, 3)
        return G[..., 0], G[..., 1]/G[..., 0], G[..., 2]/G[..., 0]

    def timestep(self, umax):
        P2 = self.q**2; lam = 1.2*P2*(umax+2*self.cs)/self.h+2.1*self.nu*2*P2*P2/self.h**2*max(self.penalty, .5)**.5
        return self.cfl*2.78/lam

    def initial(self, q0, mode):
        """q0(points (n, 2)) -> (3, n). mode: 'poly' (no reduced leaf), 'all' (every leaf reduced), 'mixed' (sensor)."""
        Cf = np.zeros((self.Lp, 3, self.q, self.q)); Cf[self.L, 0, 0, 0] = 1.; Cf[:self.L] = dg.project(self.ref3, 2, self.lev, self.idx, q0, 3)
        top = np.sqrt((Cf[:self.L, 1:]**2*(np.indices((self.q, self.q)).max(0) == self.q-1)).sum((1, 2, 3)))
        act = np.zeros(0, np.int64) if mode == 'poly' else np.arange(self.L) if mode == 'all' else np.flatnonzero(top > self.tol_up)
        xs = (np.arange(self.mfit)+.5)/self.mfit; X, Y = np.meshgrid(xs, xs, indexing='ij'); pts = ((self.idx[act][:, None, None, :]+np.stack([X, Y], -1)[None])*self.h).reshape(-1, 2)
        th = self.fit(np.moveaxis(np.asarray(q0(pts))[1:].reshape(2, len(act), self.mfit, self.mfit), 0, -1)) if len(act) else np.zeros((0, self.NT)); Cf[act, 1:] = 0.
        return act, th, Cf

    def run(self, q0, outputs, mode='mixed', check=5, dwell=4, dt=None, max_seconds=1e9):
        t0 = time.perf_counter(); act, th, Cf = self.initial(q0, mode); t_fit = time.perf_counter()-t0; saved = [(act.copy(), th.copy(), Cf.copy())]; mixed = mode == 'mixed'
        hist = []; t_sw = 0.; nsw = [0, 0]; ok = True; shapes = set(); born = np.full(self.L, -10**6); nchk = 0; umax = 1.2; t = 0.; why = ''
        for t_out in outputs:
            while t < t_out-1e-12:
                dtl = dt or self.timestep(umax); n = int(np.ceil((t_out-t)/dtl-1e-9)); chunk = check if mixed else 50
                if n <= chunk: dtl = (t_out-t)/n
                else: n = chunk
                a, tt, v = self.pack(act, th); shapes.add(len(a)); tn, Cn = self.advance(tt, jnp.asarray(Cf), a, v, dtl, n); th = np.array(tn)[:len(act)]; Cf = np.array(Cn); t += dtl*n; hist.append((len(act), n, dtl))
                if not (np.isfinite(th).all() and np.isfinite(Cf).all()): ok = False; why = f'non-finite at t={t:.4f}'; break
                if time.perf_counter()-t0 > max_seconds: ok = False; why = f'time limit at t={t:.4f}'; break
                if mixed:
                    s0 = time.perf_counter(); a, tt, v = self.pack(act, th); top, hi, um, low = (np.array(o) for o in self.sense(tt, jnp.asarray(Cf), a)); umax = float(um)
                    isd = np.zeros(self.L, bool); isd[act] = True
                    up = np.flatnonzero((~isd) & (top[:self.L] > self.tol_up)); dn = np.flatnonzero(isd & (hi[:self.L] < self.tol_dn) & (nchk-born >= dwell)); nchk += 1; born[up] = nchk
                    if len(dn):
                        Cf[dn, 1:] = low[dn]; keep = ~np.isin(act, dn); act, th = act[keep], th[keep]; nsw[1] += len(dn)
                    if len(up):
                        th = np.concatenate([th, self.fit(self.poly_pixels(Cf[up], fit=True)[..., 1:], 4)]); act = np.concatenate([act, up]); Cf[up, 1:] = 0.; nsw[0] += len(up)
                    t_sw += time.perf_counter()-s0
            if not ok: break
            t = t_out; saved.append((act.copy(), th.copy(), Cf.copy()))
        wall = time.perf_counter()-t0; steps = sum(h[1] for h in hist); ma = sum(h[0]*h[1] for h in hist)/max(steps, 1); L = self.L
        return saved, dict(ok=ok, why=why, wall=wall, fit_seconds=t_fit, switch_seconds=t_sw, steps=steps, dt_min=min(h[2] for h in hist), dt_max=max(h[2] for h in hist), mean_reduced_leaves=ma, max_reduced_leaves=max(h[0] for h in hist),
                           to_reduced=nsw[0], to_polynomial=nsw[1], kernel_shapes=len(shapes), leaves=L, mean_velocity_unknowns=ma*self.NT+(L-ma)*2*self.q**2, mean_total_unknowns=ma*self.NT+(L-ma)*2*self.q**2+L*self.q**2,
                           network_points_per_rhs=ma*self.points_per_reduced_leaf)


def case_setup(name, mach, balanced=True):
    """Initial state function, reference velocity fields and norms of a development case, exactly as scripts/run_ns.py."""
    from scipy.ndimage import map_coordinates
    from bench import ns_cases as NSC, ns_spectral as NR
    case = next(c for c in NSC.CASES if name in c['case']); z = np.load(f"{C.NS_REFS}/{case['case']}.npz"); K = int(z['store']); p0 = z['pressure0']; Mg = p0.shape[0]; cs = 1./mach
    ref = [NR.velocity_grid(w, K, C.N) for w in z['vorticity_hat']]; norm = [float(np.sqrt((f[0]**2+f[1]**2).mean())) for f in ref]
    def q0(pts):
        u, v = NSC.velocity(pts[:, 0], pts[:, 1], case); r = 1.+(map_coordinates(p0, pts.T*Mg, order=3, mode='grid-wrap')/cs**2 if balanced else 0.)
        return np.stack([r+0*u, r*u, r*v])
    return case, cs, q0, ref, norm


def score(sv, saved, ref, norm):
    out = []
    for k, st in enumerate(saved):
        r, u, v = sv.render(st); out.append(float(np.sqrt(((u-ref[k][0])**2+(v-ref[k][1])**2).mean())/norm[k]))
    return out


def pod_basis(level, nmodes=17):
    """Principal vector modes of the training leaves of one level (with their symmetry copies), as in job_eval0.py: (m, m, 2, nmodes), orthonormal over the samples. Cached under SHARED/pod."""
    import scipy.linalg
    f = f'{C.SHARED}/pod/pod_L{level}.npy'
    if not os.path.exists(f):
        rng = np.random.default_rng(0)
        for l in C.LEVELS:                                               # the same random draws, level by level, as the stage-0 evaluation
            P = np.load(f'{C.SHARED}/data/train_L{l}.npy', mmap_mode='r'); i = np.sort(rng.choice(len(P), min(len(P), 40000), replace=False))
            if l != level: continue
            P = np.asarray(P[i]); D = P[0].size; cov = jnp.zeros((D, D)); key = jax.random.PRNGKey(l)
            for s in range(0, len(P), 2000):
                X = jnp.asarray(P[s:s+2000], jnp.float64); key, sk = jax.random.split(key); X = jnp.concatenate([X, M.augment(X, sk)]); X = (X-X.mean((1, 2), keepdims=True)).reshape(len(X), D); cov = cov+X.T@X
            ev, Vv = scipy.linalg.eigh(np.asarray(cov), subset_by_index=[D-30, D-1]); os.makedirs(os.path.dirname(f), exist_ok=True); np.save(f, Vv[:, ::-1].reshape(P.shape[1:]+(30,)))
    return np.load(f)[..., :nmodes]
