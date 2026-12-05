"""Stage C (ii): weakly compressible Navier-Stokes on a periodic 2:1-balanced quadtree that splits and merges, with mixed leaves.

Fields [r, m_x, m_y]. r is a degree-3 polynomial on every leaf. The momentum pair of a leaf is two degree-3 polynomials (32 numbers) or a
reduced leaf: trained vector decoder m = a + s g(z, xi; c) (k + 3 numbers) or, as the control, a linear POD leaf m = Phi_level(xi) z.
Scheme of nsfix.py (strong form, Lax-Friedrichs with speed |u_n| + c, interior penalty, tangent-space projection, RK4), generalised to leaves of
different sizes as in nonlinear/adaptive/atsolve.py: every leaf supplies traces on the whole face and on its two halves; across a level jump the
flux is integrated on the fine leaf's face and the coarse leaf is evaluated on the matching half; both sides use the same numerical flux.

Tree changes (host side, from the solver's own state only):
  polynomial momentum leaf whose top-degree shell exceeds tol_up -> reduced leaf of the same size if its level is in [dlo, dhi] and the fit is
      accurate (tol_fit), otherwise it is split;
  reduced leaf whose momentum jump over its boundary is too large (jump > tol_split) -> split; each child is a polynomial leaf (L2 projection)
      or, when the parent's field on it is not polynomial (tol_dn), a reduced leaf (fit). (The 2D Burgers code split on the part of the rate
      outside the tangent space; here that quantity is dominated by the pressure gradient the reduced leaf cannot follow, see SUMMARY.md.)
  reduced leaf whose field a polynomial holds (hi < tol_dn) -> polynomial leaf of the same size;
  four quiet polynomial siblings -> merged (L2 projection). Reduced leaves are not merged into reduced parents (a limit of this code).
Every transfer keeps the leaf means of r and m (offsets / mean coefficients corrected with the solver's quadrature).
"""
import time
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import nscommon as C, nsmodel as M
from atree import dg, tree as T


def dbucket(n):
    b = 8
    while b < n: b = b*3//2 if (b & (b-1)) == 0 else b*4//3          # 8, 12, 16, 24, 32, 48, 64, ...
    return b


class Adaptive:
    def __init__(self, model, nu, cs, nq=16, nqp=6, f32=True, pdeg=3, damp=1e-10, sfloor=1e-6, penalty=10., lmin=2, lmax=7, dlo=2, dhi=5, dsplit_max=None,
                 tol_up=3e-3, tol_dn=1e-3, tol_split=np.inf, tol_fit=np.inf, coarsen=None, check=5, dwell=4, cfl=.7, cfl_red=.28, wexp=1., pivot=3, fit_iters=10, sw_iters=4,
                 pod=None, buffer=1, split_growth=1., reduced=True):
        """pod: {level: (m, m, 2, nmodes)} -> linear control leaves. reduced=False: polynomial leaves only (the scheme check against the release)."""
        self.nu, self.cs, self.nq, self.q, self.penalty = nu, cs, nq, pdeg+1, penalty; self.lmin, self.lmax, self.dlo, self.dhi = lmin, lmax, dlo, dhi; self.dsplit_max = dhi if dsplit_max is None else dsplit_max
        self.tol_up, self.tol_dn, self.tol_split, self.tol_fit = tol_up, tol_dn, tol_split, tol_fit; self.coarsen = .8*2.**-(pdeg+wexp) if coarsen is None else coarsen
        self.check, self.dwell, self.cfl, self.cfl_red, self.wexp, self.pivot, self.fit_iters, self.sw_iters, self.buffer, self.split_growth, self.reduced = check, dwell, cfl, cfl_red, wexp, pivot, fit_iters, sw_iters, buffer, split_growth, reduced
        FT = jnp.float32 if f32 else jnp.float64; self.FT = FT; q = self.q; self.ref3 = dg.Ref(pdeg); c2 = cs*cs; self.linear = pod is not None; self.model = model
        g, w = np.polynomial.legendre.leggauss(nq); x = (g+1)/2; w = w/2; X, Y = np.meshgrid(x, x, indexing='ij'); self.x, self.w = x, w; self.vw_np = np.outer(w, w).ravel(); vw = jnp.asarray(self.vw_np); fw = jnp.asarray(w); nv = nq*nq; self.nv = nv
        vp = np.stack([X.ravel(), Y.ravel()], -1); self.vp = vp; sx = np.stack([x, x/2, .5+x/2])                 # face node sets: whole, low half, high half
        fp = np.zeros((4, 3, nq, 2)); fp[0, :, :, 1] = sx; fp[1, :, :, 0] = 1.; fp[1, :, :, 1] = sx; fp[2, :, :, 0] = sx; fp[3, :, :, 0] = sx; fp[3, :, :, 1] = 1.
        pts_np = np.concatenate([vp, fp.reshape(-1, 2)]); pts = jnp.asarray(pts_np, FT); self.npts = len(pts_np)
        sc = np.sqrt(2*np.arange(q)+1)[None]
        V = lambda xx, k: (2.**k)*np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1-k)@np.polynomial.legendre.legder(np.eye(q), k, axis=0)*sc if k else np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1)*sc
        gp, wp = np.polynomial.legendre.leggauss(nqp); xp = (gp+1)/2; wp = wp/2; vwp = jnp.asarray(np.outer(wp, wp).ravel())
        B0p, B1p, B2p = (jnp.asarray(V(xp, k)) for k in range(3)); B0, B1, B2 = (jnp.asarray(V(x, k)) for k in range(3)); self.B0 = np.asarray(B0)
        e = jnp.asarray(V([0., 1.], 0)); de = jnp.asarray(V([0., 1.], 1)); T0 = jnp.asarray(np.stack([V(s_, 0) for s_ in sx])); shell = jnp.asarray(np.indices((q, q)).max(0) == q-1)
        if self.linear:
            Lg = lambda xx, k=0: (2.**k)*np.polynomial.legendre.legvander(2*np.asarray(xx)-1, nq-1-k)@np.polynomial.legendre.legder(np.eye(nq), k, axis=0) if k else np.polynomial.legendre.legvander(2*np.asarray(xx)-1, nq-1)
            self.Lg = Lg; self.pco = {}; tabs = []; px, py = pts_np[:, 0], pts_np[:, 1]; self.plev = sorted(pod)
            for l in self.plev:
                B = pod[l]; m = B.shape[0]; Pm = np.linalg.pinv(Lg((np.arange(m)+.5)/m)); co = np.einsum('ax,xycj,by->abcj', Pm, B, Pm); cst = np.zeros((nq, nq, 2, 2)); cst[0, 0, 0, 0] = cst[0, 0, 1, 1] = 1.; co = np.concatenate([co, cst], -1); self.pco[l] = co
                ev2 = lambda A, Bm: np.einsum('pa,abcj,pb->pcj', A, co, Bm)
                tabs.append((ev2(Lg(px), Lg(py)), np.stack([ev2(Lg(px, 1), Lg(py)), ev2(Lg(px), Lg(py, 1))], -2), (ev2(Lg(px, 2), Lg(py))+ev2(Lg(px), Lg(py, 2)))[:nv]))
            Phi, dPhi, lPhi = (jnp.asarray(np.stack([t[i] for t in tabs])) for i in range(3)); self.NT = NT = Phi.shape[-1]; self.K = K = NT-2
            def leafnet(t, c):
                li = c.astype(jnp.int32); return Phi[li]@t, dPhi[li]@t, lPhi[li]@t, Phi[li]
        else:
            self.K = K = model['k']; self.NT = NT = K+3; pd = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), model['params']['dec']); self.pd = pd
            self.pd64 = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), model['params']['dec']); f = lambda HH, y: M.point(pd, HH, y)
            def leafnet(t, c):
                z = t[:K].astype(FT); hyp = lambda zz: M.hyper(pd, zz, c.astype(FT)); H = hyp(z); dH = jax.jacfwd(hyp)(z)
                def vg(xp_):
                    gH, gx = jax.jacrev(f, argnums=(0, 1))(H, xp_)
                    return f(H, xp_), gx, sum(jnp.tensordot(a_, b_, a_.ndim-1) for a_, b_ in zip(gH, dH))
                def lap(xp_):
                    d2 = lambda v: jax.jvp(lambda a: jax.jvp(lambda y: f(H, y), (a,), (v,))[1], (xp_,), (v,))[1]
                    return d2(jnp.asarray([1., 0.], FT))+d2(jnp.asarray([0., 1.], FT))
                gv, gx, Jz = jax.vmap(vg)(pts); lp = jax.vmap(lap)(pts[:nv]); gv, gx, Jz, lp = (a.astype(jnp.float64) for a in (gv, gx, Jz, lp))
                s = t[K+2]; se = jnp.where(jnp.abs(s) < sfloor, sfloor, s)
                J = jnp.concatenate([Jz*(s/se), jnp.broadcast_to(jnp.eye(2)[None], (gv.shape[0], 2, 2)), gv[..., None]], -1)
                return t[K:K+2]+s*gv, s*gx, s*lp, J

        def resid(u, du, lap_):
            """Strong-form volume right-hand side of the three fields. u (n, 3, P), du (n, 3, P, 2), lap_ (n, 3, P)."""
            ir = 1./u[:, 0]; m = u[:, 1:]; dr = du[:, 0]; dm = du[:, 1:]; div = dm[:, 0, :, 0]+dm[:, 1, :, 1]; R = [-div+nu*lap_[:, 0]]
            for c_ in (0, 1): R.append(-((dm[:, c_, :, 0]*m[:, 0]+dm[:, c_, :, 1]*m[:, 1])*ir+m[:, c_]*div*ir-m[:, c_]*(m[:, 0]*dr[..., 0]+m[:, 1]*dr[..., 1])*ir*ir)-c2*dr[..., c_]+nu*lap_[:, 1+c_])
            return jnp.stack(R, 1)

        def vol(Cf, A0, A1, A2, ih):
            ev = lambda A, Bm: jnp.einsum('xa,nfab,yb->nfxy', A, Cf, Bm).reshape(Cf.shape[0], Cf.shape[1], -1)
            return ev(A0, A0), jnp.stack([ev(A1, A0), ev(A0, A1)], -1)*ih[:, None, None, None], (ev(A2, A0)+ev(A0, A2))*(ih**2)[:, None, None]

        sg = jnp.asarray([-1., 1., -1., 1.]); kax = (0, 0, 1, 1); mv = jnp.moveaxis
        def Fk(U, k):
            r = U[:, 0]; mk = U[:, 1+k]
            return jnp.stack([mk, U[:, 1]*mk/r+(c2*r if k == 0 else 0.), U[:, 2]*mk/r+(c2*r if k == 1 else 0.)], 1)

        def core(th, Cf, m):
            act, invh = m['act'], m['invh']; Lp = Cf.shape[0]; na = th.shape[0]; iha = invh[act]
            up_, dup, lpp = vol(Cf, B0p, B1p, B2p, invh); Rp = resid(up_, dup, lpp)                                  # polynomial leaves, nqp x nqp nodes
            md, dd, ld, J = jax.vmap(leafnet)(th, m['cd']); dd = dd*iha[:, None, None, None]; ld = ld*(iha**2)[:, None, None]
            ur, dur, lr = vol(Cf[act, :1], B0, B1, B2, iha)                                                          # r of the reduced leaves at their nq x nq nodes
            ud = jnp.concatenate([ur, mv(md[:, :nv], 2, 1)], 1); Rd = resid(ud, jnp.concatenate([dur, mv(dd[:, :nv], 2, 1)], 1), jnp.concatenate([lr, mv(ld, 2, 1)], 1))
            fc = lambda E: jnp.stack([jnp.einsum('a,nfab,stb->nfst', E[0], Cf, T0), jnp.einsum('a,nfab,stb->nfst', E[1], Cf, T0), jnp.einsum('sta,nfab,b->nfst', T0, Cf, E[0]), jnp.einsum('sta,nfab,b->nfst', T0, Cf, E[1])], 2)
            uf = fc(e); dn = fc(de)*invh[:, None, None, None, None]                                                  # (Lp, 3, 4, 3, nq)
            mf = md[:, nv:].reshape(na, 4, 3, nq, 2); df = dd[:, nv:].reshape(na, 4, 3, nq, 2, 2)
            uf = uf.at[act, 1:].set(mv(mf, 4, 1)); dn = dn.at[act, 1:].set(mv(jnp.stack([df[:, 0, ..., 0], df[:, 1, ..., 0], df[:, 2, ..., 1], df[:, 3, ..., 1]], 1), 4, 1))
            gat = lambda X: mv(mv(X, 1, 3).reshape(Lp*12, 3, nq)[m['nbi']].reshape(Lp, 4, 3, 3, nq), 3, 1)
            return Rp, Rd, ud, J, uf, gat(uf), dn, gat(dn)

        def rate(th, Cf, m):
            act, invh = m['act'], m['invh']; Lp = Cf.shape[0]; na = th.shape[0]; Rp, Rd, ud, J, uf, up, dn, dp = core(th, Cf, m); fl = []
            for f_ in range(4):
                k = kax[f_]; a_, b_ = uf[:, :, f_], up[:, :, f_]; al = jnp.maximum(jnp.abs(a_[:, 1+k]/a_[:, 0]), jnp.abs(b_[:, 1+k]/b_[:, 0]))+cs
                fl.append(-(.5*sg[f_]*(Fk(b_, k)-Fk(a_, k))-.5*al[:, None]*(b_-a_))+nu*(.5*sg[f_]*(dp[:, :, f_]-dn[:, :, f_])-penalty*m['tau'][:, None, f_, :, None]*(a_-b_)))
            wf = jnp.stack(fl, 2)*fw*m['wsl'][:, None, :, :, None]
            vo = jnp.einsum('xa,nfxy,yb->nfab', B0p, (Rp*vwp).reshape(Lp, 3, nqp, nqp), B0p); vo = vo.at[act, 0].set(jnp.einsum('xa,nxy,yb->nab', B0, (Rd[:, 0]*vw).reshape(na, nq, nq), B0))
            dC = vo+invh[:, None, None, None]*(jnp.einsum('a,nfst,stb->nfab', e[0], wf[:, :, 0], T0)+jnp.einsum('a,nfst,stb->nfab', e[1], wf[:, :, 1], T0)
                                               + jnp.einsum('sta,nfst,b->nfab', T0, wf[:, :, 2], e[0])+jnp.einsum('sta,nfst,b->nfab', T0, wf[:, :, 3], e[1]))
            Jv = J[:, :nv]; Jf = J[:, nv:].reshape(na, 4, 3, nq, 2, NT); Rm = mv(Rd[:, 1:], 1, 2)
            A = jnp.einsum('nqci,q,nqcj->nij', Jv, vw, Jv); b = jnp.einsum('nqci,q,nqc->ni', Jv, vw, Rm)+invh[act][:, None]*jnp.einsum('nfstci,ncfst->ni', Jf, wf[act, 1:])
            d = jnp.diagonal(A, axis1=1, axis2=2); wv = jnp.linalg.solve(A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))), b[..., None])[..., 0]
            if not self.linear:
                s = th[:, K+2]; se = jnp.where(jnp.abs(s) < sfloor, sfloor, s); wv = jnp.concatenate([wv[:, :K]/se[:, None], wv[:, K:]], 1)
            return jnp.where(m['valid'][:, None] > 0, wv, 0.), jnp.where(m['pm'][:, :, None, None] > 0, dC, 0.)

        def advance_(th, Cf, m, dt, nsteps):
            f = lambda a, b: rate(a, b, m)
            def step(i, s):
                th, Cf = s; k1 = f(th, Cf); k2 = f(th+.5*dt*k1[0], Cf+.5*dt*k1[1]); k3 = f(th+.5*dt*k2[0], Cf+.5*dt*k2[1]); k4 = f(th+dt*k3[0], Cf+dt*k3[1])
                return th+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), Cf+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            return jax.lax.fori_loop(0, nsteps, step, (th, Cf))

        def sense_(th, Cf, m):
            """Polynomial momentum leaves: top-shell size. Reduced leaves: degree-3 projection `low`, what it misses `hi`, size of the volume
            momentum rate `rn` and the fraction of it outside the tangent space `res`. Also the largest velocity component."""
            Rp, Rd, ud, J, uf, up, dn, dp = core(th, Cf, m); na = th.shape[0]; um = ud[:, 1:]; Jv = J[:, :nv]; Rm = mv(Rd[:, 1:], 1, 2)
            low = jnp.einsum('xa,nfxy,yb->nfab', B0, (um*vw).reshape(na, 2, nq, nq), B0); hi = jnp.sqrt((vw*(um-jnp.einsum('xa,nfab,yb->nfxy', B0, low, B0).reshape(um.shape))**2).sum((1, 2)))
            A = jnp.einsum('nqci,q,nqcj->nij', Jv, vw, Jv); bv = jnp.einsum('nqci,q,nqc->ni', Jv, vw, Rm); d = jnp.diagonal(A, axis1=1, axis2=2)
            wv = jnp.linalg.solve(A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))), bv[..., None])[..., 0]
            rn = jnp.sqrt((vw[:, None]*Rm**2).sum((1, 2))); out = jnp.sqrt((vw[:, None]*(Rm-jnp.einsum('nqci,ni->nqc', Jv, wv))**2).sum((1, 2)))
            top = jnp.sqrt((Cf[:, 1:]**2*shell).sum((1, 2, 3)))*m['pm'][:, 1]
            u_ = jnp.einsum('xa,nfab,yb->nfxy', B0p, Cf, B0p); umax = jnp.maximum((jnp.abs(u_[:, 1:]).max((1, 2, 3))*m['pm'][:, 1]).max(), (jnp.abs(um).max((1, 2))*m['valid']).max())
            jmp = jnp.sqrt((((uf[:, 1:]-up[:, 1:])**2*fw).sum(-1)*m['wsl'][:, None]).sum((1, 2, 3)))                    # L2 size of the momentum jump over the leaf's boundary
            return top, umax, low, hi, rn, out/(rn+1e-300), jnp.einsum('q,nqc->nc', vw, mv(um, 1, 2)), jmp

        @jax.jit
        def flux_debug(th, Cf, m):
            Rp, Rd, ud, J, uf, up, dn, dp = core(th, Cf, m); Fn = []
            for f_ in range(4):
                k = kax[f_]; a_, b_ = uf[:, :, f_], up[:, :, f_]; al = jnp.maximum(jnp.abs(a_[:, 1+k]/a_[:, 0]), jnp.abs(b_[:, 1+k]/b_[:, 0]))+cs
                Fn.append(sg[f_]*.5*(Fk(b_, k)+Fk(a_, k))-.5*al[:, None]*(b_-a_)-nu*(sg[f_]*.5*(dp[:, :, f_]+dn[:, :, f_])-penalty*m['tau'][:, None, f_, :, None]*(a_-b_)))
            return uf, up, jnp.stack(Fn, 2)                                # total numerical flux through each face piece, along the outward normal

        self.advance = jax.jit(advance_); self.rate = jax.jit(rate); self.sense = jax.jit(sense_); self.flux_debug = flux_debug
        self._R = {}; self._fits = {}; self.shapes = set()

    # ------------------------------------------------------------------ reduced-leaf evaluation and fitting (host wrappers)
    def cf(self, lev): return np.asarray([self.plev.index(int(l)) if int(l) in self.plev else 0 for l in np.atleast_1d(lev)], float) if self.linear else np.asarray(C.cfeat(np.atleast_1d(np.asarray(lev, np.float64)), self.nu))

    def grid(self, m):
        x = (np.arange(m)+.5)/m; return np.stack([a.ravel() for a in np.meshgrid(x, x, indexing='ij')], -1)

    def red_eval(self, th, lev, pts, nb=16):
        """Reduced leaves (n, NT) at levels lev at reference points (P, 2): (n, P, 2), double precision."""
        P = len(pts); K = self.K; out = np.zeros((len(th), P, 2)); lev = np.asarray(lev)
        if self.linear:
            A, Bm = self.Lg(pts[:, 0]), self.Lg(pts[:, 1])
            for l in np.unique(lev): s = lev == l; out[s] = np.einsum('pa,abcj,pb,nj->npc', A, self.pco[int(l)], Bm, th[s])
            return out
        if P not in self._R: self._R[P] = jax.jit(jax.vmap(lambda tc, p_: tc[K:K+2]+tc[K+2]*M.decode(self.pd64, tc[:K], tc[K+3], p_), in_axes=(0, None)))
        cs_ = self.cf(lev); pj = jnp.asarray(pts)
        for i in range(0, len(th), nb):
            t = np.zeros((nb, K+4)); k = len(th[i:i+nb]); t[:k, :K+3] = th[i:i+nb]; t[:k, K+3] = cs_[i:i+nb]; out[i:i+k] = np.asarray(self._R[P](jnp.asarray(t), pj))[:k]
        return out

    def qmean(self, th, lev):
        return np.einsum('q,nqc->nc', self.vw_np, self.red_eval(th, lev, self.vp)) if len(th) else np.zeros((0, 2))

    def _fit_kernel(self, level, iters):
        key = (int(level), iters)
        if key in self._fits: return self._fits[key]
        K, FT, pd = self.K, self.FT, self.pd; m = C.PX[int(level)]; xf = jnp.asarray(self.grid(m), FT); enc = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), self.model['params']['enc'][str(int(level))]); c = float(C.cfeat(level, self.nu)); cT = jnp.asarray(c, FT)
        def mdl(t, xx): return t[K:K+2]+t[K+2]*M.decode(pd, t[:K], cT, xx)
        def fit1(t0, y):
            resf = lambda t: (mdl(t, xf)-y).ravel(); cost = lambda t: (resf(t).astype(jnp.float64)**2).sum()
            def body(carry, _):
                t, lam, fv = carry; r_ = resf(t).astype(jnp.float64); J = jax.jacfwd(resf)(t).astype(jnp.float64); A = J.T@J
                dd = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -(J.T@r_)); tn = t+dd.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < fv)
                return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, fv)), None
            t, _, fv = jax.lax.scan(body, (t0, 1e-2, cost(t0)), None, length=iters)[0]
            return t, fv
        @jax.jit
        def fitb(Pb):
            Yn, a, s = M.normalize(Pb); z = M.encode(enc, Yn.astype(FT), jnp.full(len(Pb), c, FT)); t0 = jnp.concatenate([z, jnp.zeros((len(Pb), 2), FT), jnp.ones((len(Pb), 1), FT)], 1)
            t, fv = jax.vmap(fit1)(t0, Yn.reshape(len(Pb), -1, 2).astype(FT)); t = t.astype(jnp.float64)
            return jnp.concatenate([t[:, :K], a+s[:, None]*t[:, K:K+2], (s*t[:, K+2])[:, None]], 1), jnp.sqrt(fv/xf.shape[0])*s
        self._fits[key] = fitb; return fitb

    def fit(self, pix, lev, tmean, iters):
        """Momentum leaves on their fit grids (list of (m, m, 2)) at levels lev -> theta (n, NT) whose quadrature mean is exactly tmean (n, 2), and the rms fit error."""
        n = len(pix); th = np.zeros((n, self.NT)); err = np.zeros(n); lev = np.asarray(lev); nb = 16
        for l in np.unique(lev):
            rows = np.flatnonzero(lev == l); m = C.PX[int(l)]
            if self.linear:
                Lx = self.Lg((np.arange(m)+.5)/m); Ff = np.einsum('xa,abcj,yb->xycj', Lx, self.pco[int(l)], Lx).reshape(-1, self.NT); Y = np.stack([pix[k] for k in rows]).reshape(len(rows), -1)
                th[rows] = Y@np.linalg.pinv(Ff).T; err[rows] = np.sqrt(((Y-th[rows]@Ff.T)**2).mean(1)); continue
            fn = self._fit_kernel(l, iters)
            for i in range(0, len(rows), nb):
                r = rows[i:i+nb]; P = np.zeros((nb, m, m, 2))
                for j, k in enumerate(r): P[j] = pix[k]
                P[len(r):] = P[0]; t, e_ = fn(jnp.asarray(P)); th[r] = np.asarray(t)[:len(r)]; err[r] = np.asarray(e_)[:len(r)]
        if n: th[:, self.K:self.K+2] += np.asarray(tmean)-self.qmean(th, lev)
        return th, err

    def poly_pixels(self, Cl, m):
        t = self.ref3.phi((np.arange(m)+.5)/m); return np.einsum('xa,nfab,yb->nxyf', t, Cl, t)

    def render(self, st):
        """(r, u, v) on the 1024^2 cell-centre grid (scoring only)."""
        N = C.N; out = np.zeros((N, N, 3)); lev, idx, isd = st['lev'], st['idx'], st['isd']
        for l in np.unique(lev):
            m = N >> int(l); sel = np.flatnonzero(lev == l); P = self.poly_pixels(st['Cf'][sel], m); d = isd[sel]
            if d.any(): P[d, :, :, 1:] = self.red_eval(st['th'][sel[d]], np.full(d.sum(), l), self.grid(m), nb=8 if m > 64 else 16).reshape(-1, m, m, 2)
            for j, i in enumerate(sel): out[idx[i, 0]*m:(idx[i, 0]+1)*m, idx[i, 1]*m:(idx[i, 1]+1)*m] = P[j]
        return out[..., 0], out[..., 1]/out[..., 0], out[..., 2]/out[..., 0]

    def integrals(self, st):
        """Integrals of r, m_x, m_y as the solver holds them."""
        mean = st['Cf'][:, :, 0, 0].copy(); d = st['isd']
        if d.any(): mean[d, 1:] = self.qmean(st['th'][d], st['lev'][d])
        return (mean*4.**-st['lev'][:, None]).sum(0)

    # ------------------------------------------------------------------ device packing
    def tables(self, lev, idx):
        L = len(lev); Lp = dg.bucket(L); fc = T.faces(lev, idx, True); nbi = np.arange(Lp*12, dtype=np.int32).reshape(Lp, 4, 3)
        wsl = np.zeros((Lp, 4, 3)); tau = np.zeros((Lp, 4, 3)); invh = np.ones(Lp); invh[:L] = 2.**lev
        for k in range(2):
            f = fc[k]; m_, p_, cm, cp, ls = f['m'], f['p'], f['cm'][:, 0], f['cp'][:, 0], f['ls']
            nbi[m_, 2*k+1, cm] = (p_*4+2*k)*3+cp; nbi[p_, 2*k, cp] = (m_*4+2*k+1)*3+cm
            wsl[m_, 2*k+1, cm] = np.where(cm == 0, 1., .5); wsl[p_, 2*k, cp] = np.where(cp == 0, 1., .5); tau[m_, 2*k+1, cm] = 2.**ls; tau[p_, 2*k, cp] = 2.**ls
        return dict(Lp=Lp, nbi=jnp.asarray(nbi.reshape(Lp, 12)), invh=jnp.asarray(invh), wsl=jnp.asarray(wsl), tau=jnp.asarray(tau), np=dict(nbi=nbi, wsl=wsl, tau=tau))

    def pack(self, st):
        if st.get('tab') is None: st['tab'] = self.tables(st['lev'], st['idx'])
        tb = st['tab']; L = len(st['lev']); Lp = tb['Lp']; K = self.K; act = np.flatnonzero(st['isd']); na = dbucket(len(act))
        a = np.full(na, Lp-1, np.int32); a[:len(act)] = act; th = np.zeros((na, self.NT)); th[:len(act)] = st['th'][act]
        if not self.linear: th[len(act):, K+2] = 1.
        v = np.zeros(na); v[:len(act)] = 1.; cd = np.full(na, float(self.cf(self.dlo)[0])); cd[:len(act)] = self.cf(st['lev'][act])
        Cf = np.zeros((Lp, 3, self.q, self.q)); Cf[:, 0, 0, 0] = 1.; Cf[:L] = st['Cf']; Cf[act, 1:] = 0.; pm = np.zeros((Lp, 3)); pm[:L, 0] = 1.; pm[:L, 1:] = (~st['isd'])[:, None]
        m = dict(act=jnp.asarray(a), valid=jnp.asarray(v), cd=jnp.asarray(cd), pm=jnp.asarray(pm), invh=tb['invh'], nbi=tb['nbi'], wsl=tb['wsl'], tau=tb['tau'])
        return jnp.asarray(th), jnp.asarray(Cf), m, act, (Lp, na)

    def unpack(self, st, th, Cf, act):
        L = len(st['lev']); st['Cf'] = np.array(Cf)[:L]; t = st['th'].copy(); t[act] = np.asarray(th)[:len(act)]; st['th'] = t; return st

    def measure(self, st):
        th, Cf, m, act, key = self.pack(st); lev = st['lev']; L = len(lev); n = len(act)
        top, umax, low, hi, rn, res, qm, jmp = (np.asarray(o) for o in self.sense(th, Cf, m)); umax = max(float(umax), 1e-300); w = 2.**(-(lev-self.pivot)*self.wexp); h = 2.**-lev
        S = dict(umax=umax, ind=top[:L]*w, hi=np.zeros(L), res=np.zeros(L), rn=np.zeros(L), eta=np.zeros(L), low=np.zeros((L, 2, self.q, self.q)), qm=np.zeros((L, 2)))
        S['hi'][act] = hi[:n]*w[act]; S['res'][act] = res[:n]; S['rn'][act] = rn[:n]; S['low'][act] = low[:n]; S['qm'][act] = qm[:n]
        S['jump'] = jmp[:L]*w
        S['eta'][act] = res[:n]*rn[:n]*h[act]/umax**2*w[act]              # out-of-tangent momentum rate x advective crossing time, relative to the velocity scale
        return S

    def new_state(self, lev, idx, Cf=None):
        L = len(lev); th = np.zeros((L, self.NT))
        if not self.linear: th[:, self.K+2] = 1.
        return dict(lev=lev, idx=idx, isd=np.zeros(L, bool), Cf=np.zeros((L, 3, self.q, self.q)) if Cf is None else Cf, th=th, born=np.full(L, -10**6), tab=None)

    # ------------------------------------------------------------------ transfers
    def split_reduced(self, th, lev):
        """Reduced leaves -> degree-3 momentum coefficients of their 4 children (L2 projection, nq Gauss nodes per child axis), child means corrected
        so that they add up to the parent's quadrature mean. Returns (n, 2, 2, 2, q, q) [child x, child y, component] and the non-polynomial part per child."""
        n = len(th); pts = np.concatenate([(np.asarray([cx, cy])[None]+self.vp)/2 for cx in (0, 1) for cy in (0, 1)]); nq = self.nq
        U = self.red_eval(th, lev, pts).reshape(n, 2, 2, nq, nq, 2); W = self.vw_np.reshape(nq, nq)
        Cc = np.einsum('xa,ncdxyf,yb->ncdfab', self.B0, U*W[..., None], self.B0); rec = np.einsum('xa,ncdfab,yb->ncdxyf', self.B0, Cc, self.B0)
        hi = np.sqrt((W[..., None]*(U-rec)**2).sum((3, 4, 5))); Cc[..., 0, 0] += (self.qmean(th, lev)-Cc[..., 0, 0].mean((1, 2)))[:, None, None]
        return Cc, hi

    def regrid(self, st, refine, coarsen, S, nchk):
        lev, idx, isd = st['lev'], st['idx'], st['isd']; nl, ni, kind, src = T.regrid(lev, idx, refine, coarsen, True)
        if len(nl) == len(lev) and (kind == 0).all(): return st, False
        Cn = dg.transfer(self.ref3, 2, st['Cf'], kind, src, ni); new = self.new_state(nl, ni, Cn); k0 = kind == 0; s0 = src[:, 0]      # reduced leaves hold zero momentum coefficients; they are never merged
        new['isd'][k0] = isd[s0[k0]]; new['th'][k0] = st['th'][s0[k0]]; new['born'][k0] = st['born'][s0[k0]]; new['born'][~k0] = nchk
        assert not isd[src[kind == 2]].any(), 'a reduced leaf was merged'
        ch = np.flatnonzero((kind == 1) & isd[s0])
        if len(ch):
            par = np.unique(s0[ch]); Cc, hi = self.split_reduced(st['th'][par], lev[par]); pos = np.searchsorted(par, s0[ch]); cx, cy = ni[ch, 0] & 1, ni[ch, 1] & 1
            new['Cf'][ch, 1:] = Cc[pos, cx, cy]; w = 2.**(-(nl[ch]-self.pivot)*self.wexp); mk = (hi[pos, cx, cy]*w >= self.tol_dn) & (nl[ch] <= self.dsplit_max)
            if mk.any():                                                  # children that stay reduced: fit of the parent's field on the child
                rows = ch[mk]; pix = [None]*len(rows)
                for l in np.unique(nl[rows]):
                    sel = np.flatnonzero(nl[rows] == l); m = C.PX[int(l)]; g = self.grid(m)
                    for a_ in (0, 1):
                        for b_ in (0, 1):
                            s2 = sel[((ni[rows[sel], 0] & 1) == a_) & ((ni[rows[sel], 1] & 1) == b_)]
                            if len(s2):
                                P = self.red_eval(st['th'][s0[rows[s2]]], lev[s0[rows[s2]]], (np.asarray([a_, b_])[None]+g)/2).reshape(-1, m, m, 2)
                                for j, k in enumerate(s2): pix[k] = P[j]
                t0 = time.perf_counter(); th, _ = self.fit(pix, nl[rows], new['Cf'][rows, 1:, 0, 0], self.sw_iters); self.t_fit += time.perf_counter()-t0; self.n_fit += len(rows)
                new['th'][rows] = th; new['isd'][rows] = True; new['Cf'][rows, 1:] = 0.
        return new, True

    def to_reduced(self, st, rows, iters=None):
        rows = np.asarray(rows)
        if not len(rows): return st
        t0 = time.perf_counter(); lev = st['lev'][rows]; pix = [None]*len(rows)
        for l in np.unique(lev):
            sel = np.flatnonzero(lev == l)
            for j, P in zip(sel, self.poly_pixels(st['Cf'][rows[sel]], C.PX[int(l)])[..., 1:]): pix[j] = P
        th, err = self.fit(pix, lev, st['Cf'][rows, 1:, 0, 0], iters or self.sw_iters); st['th'][rows] = th; st['isd'][rows] = True; st['Cf'][rows, 1:] = 0.
        self.t_fit += time.perf_counter()-t0; self.n_fit += len(rows); return st

    def adapt(self, st, nchk, S):
        lev, idx, isd = st['lev'], st['idx'], st['isd']; L = len(lev); age = nchk-st['born']; inr = (lev >= self.dlo) & (lev <= self.dhi) & self.reduced
        fire = ~isd & (S['ind'] > self.tol_up); up = fire & inr
        psplit = T.neighbours(lev, idx, fire & ~inr & (lev < self.lmax), self.buffer, self.lmax, True) & ~isd & ~up
        split = psplit | (isd & (S['jump'] > self.tol_split*self.split_growth**(lev-self.dlo)) & (age >= self.dwell) & (lev < self.lmax)) | (lev < self.lmin)
        dn = isd & (S['hi'] < self.tol_dn) & (age >= self.dwell) & ~split
        protect = T.neighbours(lev, idx, isd | fire, 1, 99, True)
        coarsen = ~isd & (S['ind'] < self.coarsen*self.tol_up) & (lev > self.lmin) & ~protect & ~split & ~up
        if dn.any():
            st['Cf'][dn, 1:] = S['low'][dn]; st['Cf'][dn, 1:, 0, 0] = S['qm'][dn]; st['isd'] = isd & ~dn; self.n_dn += int(dn.sum()); isd = st['isd']
        changed = False; t1 = time.perf_counter()
        if split.any() or coarsen.any():
            nsd = int((split & isd).sum()); st2, changed = self.regrid(st, split, coarsen, S, nchk)
            if changed:
                keep = T.Index(st2['lev'], st2['idx']).find(lev[up], idx[up]); up_rows = keep[keep >= 0]; self.n_split_d += nsd; self.n_regrid += 1; st = st2
        if not changed: up_rows = np.flatnonzero(up)
        self.t_regrid += time.perf_counter()-t1
        if len(up_rows): st = self.to_reduced(st, up_rows); st['born'][up_rows] = nchk; self.n_up += len(up_rows)
        return st

    # ------------------------------------------------------------------ initial state and time loop
    def initial(self, q0):
        lev, idx = T.uniform(self.lmin, 2); forced = set(); done = {}; shellm = np.indices((self.q, self.q)).max(0) == self.q-1
        for _ in range(40):
            Cf = dg.project(self.ref3, 2, lev, idx, q0, 3); top = np.sqrt((Cf[:, 1:]**2*shellm).sum((1, 2, 3))); w = 2.**(-(lev-self.pivot)*self.wexp)
            fire = top*w > self.tol_up; inr = (lev >= self.dlo) & (lev <= self.dhi) & self.reduced; kk = T.key(lev, idx)
            split = T.neighbours(lev, idx, fire & ~inr & (lev < self.lmax), self.buffer, self.lmax, True) & ~(fire & inr) | np.isin(kk, list(forced)) | (lev < self.lmin)
            if split.any(): lev, idx = T.regrid(lev, idx, split, np.zeros(len(lev), bool), True)[:2]; continue
            cand = np.flatnonzero(fire & inr & ~np.isin(kk, list(done)))
            if len(cand):
                pix = []
                for r in cand:
                    m = C.PX[int(lev[r])]; pix.append(np.moveaxis(np.asarray(q0((idx[r][None]+self.grid(m))*2.**-lev[r]))[1:].reshape(2, m, m), 0, -1))
                th, err = self.fit(pix, lev[cand], Cf[cand, 1:, 0, 0], self.fit_iters); self.n_fit += len(cand); bad = (err*w[cand] > self.tol_fit) & (lev[cand] < self.dsplit_max)
                for r, t_, b in zip(cand, th, bad):
                    if b: forced.add(int(kk[r]))
                    else: done[int(kk[r])] = t_
                if bad.any(): continue
            break
        st = self.new_state(lev, idx, Cf); kk = T.key(lev, idx)
        for r in np.flatnonzero(np.isin(kk, list(done))): st['th'][r] = done[int(kk[r])]; st['isd'][r] = True; st['Cf'][r, 1:] = 0.
        return st

    def timestep(self, st, umax):
        lev, isd = st['lev'], st['isd']; P2 = self.q**2
        lam = lambda h: 1.2*P2*(umax+2*self.cs)/h+2.1*self.nu*2*P2*P2/h**2*max(self.penalty, .5)**.5
        dt = self.cfl*2.78/lam(2.**-lev.max())
        if isd.any(): dt = min(dt, self.cfl_red*2.78/lam(2.**-lev[isd].max()))
        return dt

    def counts(self, st):
        lev, isd = st['lev'], st['isd']
        return dict(poly={int(l): int(((lev == l) & ~isd).sum()) for l in np.unique(lev[~isd])}, red={int(l): int(((lev == l) & isd).sum()) for l in np.unique(lev[isd])})

    def run(self, q0, outputs, adapt=True, state=None, log=None, max_seconds=1e9):
        t0 = time.perf_counter(); self.t_fit = self.t_sense = self.t_regrid = self.t_loop = 0.; self.n_fit = self.n_up = self.n_dn = self.n_split_d = self.n_regrid = 0; new_shapes = 0
        st = self.initial(q0) if state is None else state; t_init = time.perf_counter()-t0; self.t_fit = 0.
        copy = lambda s: {k: (v.copy() if isinstance(v, np.ndarray) else None) for k, v in s.items()}
        saved = [copy(st)]; hist = []; t = 0.; nchk = 0; ok = True; why = ''; umax = self.measure(st)['umax']
        for t_out in outputs:
            while t < t_out-1e-13 and ok:
                dt = self.timestep(st, umax); n = int(np.ceil((t_out-t)/dt-1e-9))
                if n <= self.check: dt = (t_out-t)/n
                else: n = self.check
                a = time.perf_counter(); th, Cf, m, act, key = self.pack(st)
                if key not in self.shapes: self.shapes.add(key); new_shapes += 1
                tn, Cn = self.advance(th, Cf, m, dt, n); st = self.unpack(st, tn, Cn, act); t += dt*n; self.t_loop += time.perf_counter()-a
                lev, isd = st['lev'], st['isd']; hist.append(dict(n=n, dt=dt, L=len(lev), nd=int(isd.sum()), vel=int(isd.sum()*self.NT+(~isd).sum()*2*self.q**2), hmin=2.**-int(lev.max()), **self.counts(st)))
                if not (np.isfinite(st['th'][isd]).all() and np.isfinite(st['Cf']).all()): ok = False; why = f'non-finite at t={t:.4f}'; break
                if time.perf_counter()-t0 > max_seconds: ok = False; why = f'time limit at t={t:.4f}'; break
                a = time.perf_counter(); S = self.measure(st); umax = S['umax']; self.t_sense += time.perf_counter()-a
                if adapt: st = self.adapt(st, nchk, S); nchk += 1
                if log and len(hist) % 100 == 0: print(log, 't', round(t, 4), 'dt', dt, 'leaves', len(st['lev']), 'reduced', int(st['isd'].sum()), self.counts(st), 'eta', round(float(S['eta'].max()), 5), round(time.perf_counter()-t0, 1), flush=True)
            if not ok: break
            t = t_out; saved.append(copy(st))
        wall = time.perf_counter()-t0; steps = sum(h['n'] for h in hist); wt = lambda k: float(sum(h[k]*h['n'] for h in hist)/max(steps, 1)); levels = sorted({l for h in hist for l in list(h['poly'])+list(h['red'])})
        info = dict(ok=ok, why=why, wall=wall, init_seconds=t_init, loop_seconds=self.t_loop, fit_seconds=self.t_fit, sense_seconds=self.t_sense, regrid_seconds=self.t_regrid, steps=steps,
                    dt_min=min(h['dt'] for h in hist), dt_max=max(h['dt'] for h in hist), mean_velocity_unknowns=wt('vel'), mean_total_unknowns=wt('vel')+self.q**2*wt('L'), max_velocity_unknowns=max(h['vel'] for h in hist),
                    mean_leaves=wt('L'), max_leaves=max(h['L'] for h in hist), mean_reduced_leaves=wt('nd'), max_reduced_leaves=max(h['nd'] for h in hist), smallest_leaf=min(h['hmin'] for h in hist),
                    mean_by_level={kind: {str(l): float(sum(h[kind].get(l, 0)*h['n'] for h in hist)/max(steps, 1)) for l in levels} for kind in ('poly', 'red')},
                    to_reduced=self.n_up, to_polynomial=self.n_dn, reduced_splits=self.n_split_d, tree_changes=self.n_regrid, fits=self.n_fit, new_advance_shapes=new_shapes, numbers_per_reduced_leaf=self.NT)
        return saved, info
