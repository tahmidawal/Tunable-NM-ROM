"""3D Burgers on a 2:1-balanced octree whose leaves are polynomial (degree 3, 64 numbers) or reduced leaves (18 numbers).

Generalises nonlinear/msolve.py (class Strong) and nonlinear/adaptive/atsolve.py to three dimensions. Tree bookkeeping is
release/adaptive-patch-tree/atree/tree.py. Reduced leaves are one of
  kind='decoder' : u = a + s g(z, xi; c), the trained network of model3.py (k latents + offset + scale), tangent J = du/d(z, a, s)
  kind='pod'     : u = Phi_l(xi) theta, a fixed linear basis per level (pod3.py): the same interface with a constant Jacobian (control)
  kind='none'    : polynomial leaves only.

Scheme (strong form, per leaf, no global system; explicit RK4):
  M theta_dot = sum_q w v_i [ -u (u_x + u_y + u_z) + nu Lap u ] + (1/h) sum_faces w v_i [ Lax-Friedrichs correction + interior penalty ]
  polynomial leaf: v_i = orthonormal Legendre basis (M = identity), volume quadrature nqp^3;
  reduced leaf   : v_i = columns of J at nq^3 Gauss nodes, (J^T W J + damping) theta_dot = J^T W rhs.
Faces: every leaf supplies traces of u and of the face-normal derivative on each of its 6 faces at 5 node sets (the whole face and
its four quarters, nf x nf Gauss nodes each). Equal neighbours use whole/whole; across a level jump the flux is integrated on the
fine leaf's whole face and the coarse leaf is evaluated on the matching quarter. A reduced leaf is evaluated by the network at the
whole-face nodes only; its quarter-face traces are the tensor polynomial interpolant of those values. Both sides of a face use the
same numerical flux, so the scheme is conservative across jumps. Walls: mirrored outside state.

Tree changes (host side, from the solver's own state only): see Tree3.adapt. Every transfer keeps the integral over the region.
"""
import itertools, os, pickle, time
import numpy as np, jax, jax.numpy as jnp
import common3 as C, model3 as M
from atree import dg, tree as T

SETS = [(0, 0), (1, 1), (1, 2), (2, 1), (2, 2)]; SIDX = {c: i for i, c in enumerate(SETS)}; NS = 5; NF = 6
OFF8 = list(itertools.product((0, 1), repeat=3))


def dbucket(n):
    """Padded number of reduced leaves: 4, 8, 12, 16, 24, 32, 48, 64, 96, ... (few distinct compiled shapes)."""
    b = 4
    while b < n: b = b+4 if b < 16 else (b*3//2 if (b & (b-1)) == 0 else b*4//3)
    return b


HOST = dict(lmin=2, lmax=6, dlo=2, dhi=5, tol_up=3e-3, tol_dn=1e-3, tol_split=np.inf, tol_fit=np.inf, tol_merge=0., coarsen=None, check=5, dwell=4, cfl=.7, cdec=.02, wexp=1., pivot=3,
            fit_iters=10, sw_iters=4, fit_pts=16, sw_pts=8, merge_screen=.25, cooldown=6, max_merge_fits=4, dsplit_max=None, split_growth=1., tree=True, fixed_dt=None, buffer=1)
KERNEL = ('nq', 'nf', 'nqp', 'f32', 'pdeg', 'damp', 'sfloor', 'penalty')


def load_model(path):
    m = pickle.load(open(path, 'rb')); return m


class Tree3:
    def __init__(self, model=None, nu=C.NU, kind='decoder', pod=None, nq=12, nf=None, nqp=6, f32=True, pdeg=3, damp=1e-10, sfloor=1e-6, penalty=10.,
                 lmin=2, lmax=6, dlo=2, dhi=5, tol_up=3e-3, tol_dn=1e-3, tol_split=np.inf, tol_fit=np.inf, tol_merge=0., coarsen=None, check=5, dwell=4,
                 cfl=.7, cdec=.02, wexp=1., pivot=3, fit_iters=10, sw_iters=4, fit_pts=16, sw_pts=8, merge_screen=.25, cooldown=6, max_merge_fits=4, dsplit_max=None,
                 split_growth=1., tree=True, fixed_dt=None, buffer=1):
        self.nu, self.kind, self.nq, self.nqp, self.q, self.penalty = nu, kind, nq, nqp, pdeg+1, penalty; nf = nf or nq; self.nf = nf
        self.lmin, self.lmax, self.dlo, self.dhi, self.tol_up, self.tol_dn, self.tol_split, self.tol_fit, self.tol_merge = lmin, lmax, dlo, dhi, tol_up, tol_dn, tol_split, tol_fit, tol_merge
        self.coarsen = .8*2.**-(pdeg+wexp) if coarsen is None else coarsen; self.dsplit_max = dhi if dsplit_max is None else dsplit_max
        self.check, self.dwell, self.cfl, self.cdec, self.wexp, self.pivot, self.fit_iters, self.sw_iters, self.fit_pts, self.sw_pts = check, dwell, cfl, cdec, wexp, pivot, fit_iters, sw_iters, fit_pts, sw_pts
        self.merge_screen, self.cooldown, self.max_merge_fits, self.split_growth, self.tree, self.fixed_dt, self.buffer = merge_screen, cooldown, max_merge_fits, split_growth, tree, fixed_dt, buffer
        FT = jnp.float32 if f32 else jnp.float64; self.FT = FT; q = self.q; self.ref3 = dg.Ref(pdeg)
        if kind == 'decoder': self.K = K = model['cfg']['k']; self.nun = nun = K+2; self.sizes = {int(l): int(m) for l, m in model['sizes'].items()}; self.params = model['params']
        elif kind == 'pod': self.nun = nun = pod['coef_2'].shape[0]; self.K = K = nun-2; self.sizes = {l: int(pod[f'm_{l}']) for l in range(2, 6)}
        else: self.K = K = 0; self.nun = nun = 2; self.sizes = {}; self.tol_up = np.inf
        g, w = np.polynomial.legendre.leggauss(nq); x = (g+1)/2; w = w/2; self.x, self.w = x, w
        self.vp = vp = np.stack([a.ravel() for a in np.meshgrid(x, x, x, indexing='ij')], -1); self.vw_np = np.einsum('i,j,k->ijk', w, w, w).ravel(); vw = jnp.asarray(self.vw_np); nv = nq**3; self.nv = nv
        gf, wf_ = np.polynomial.legendre.leggauss(nf); xf = (gf+1)/2; wf_ = wf_/2; self.xf = xf; fw2 = jnp.asarray(np.outer(wf_, wf_)); sx = np.stack([xf, xf/2, .5+xf/2])
        fp = np.zeros((NF, nf, nf, 3))                                    # whole-face nodes: face f = 2*axis + side
        for k in range(3):
            t1, t2 = [a for a in range(3) if a != k]
            for side in (0, 1): fp[2*k+side, :, :, k] = side; fp[2*k+side, :, :, t1] = xf[:, None]; fp[2*k+side, :, :, t2] = xf[None, :]
        self.fp = fp; nfp = NF*nf*nf; pts = jnp.asarray(np.concatenate([vp, fp.reshape(-1, 3)]), FT)
        Vn = np.polynomial.legendre.legvander(2*xf-1, nf-1); Ei = jnp.asarray(np.stack([np.polynomial.legendre.legvander(2*s_-1, nf-1)@np.linalg.inv(Vn) for s_ in sx]))   # (3, nf out, nf in)
        self.points_per_reduced_leaf = dict(value_gradient_tangent=nv+nfp, laplacian=nv)
        sc = np.sqrt(2*np.arange(q)+1)[None]
        V = lambda xx, k: (2.**k)*np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1-k)@np.polynomial.legendre.legder(np.eye(q), k, axis=0)*sc if k else np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1)*sc
        gp, wp = np.polynomial.legendre.leggauss(nqp); xp = (gp+1)/2; wp = wp/2; vwp = jnp.asarray(np.einsum('i,j,k->ijk', wp, wp, wp))
        B0p, B1p, B2p = (jnp.asarray(V(xp, k)) for k in range(3)); e = jnp.asarray(V([0., 1.], 0)); de = jnp.asarray(V([0., 1.], 1))
        T0 = jnp.asarray(np.stack([V(s_, 0) for s_ in sx])); self.B0 = V(x, 0); B0 = jnp.asarray(self.B0)                  # (3, nf, q); (nq, q)
        shell = jnp.asarray(np.indices((q, q, q)).max(0) == q-1); sg = jnp.asarray([-1., 1.]*3)[None, :, None, None, None]; eye3 = jnp.eye(3, dtype=FT)
        if kind == 'decoder':
            pd = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), self.params['dec']); self.pd = pd
            self.pd64 = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), self.params['dec'])

            def leafnet(t, c):
                z = t[:K].astype(FT); hyp = lambda zz: M.hyper(pd, zz, c.astype(FT)); H = hyp(z); dH = jax.jacfwd(hyp)(z)
                def vg(xp_):
                    gv, (gH, gx) = jax.value_and_grad(lambda HH, y: M.point(pd, HH, y), argnums=(0, 1))(H, xp_)
                    return gv, gx, sum(jnp.tensordot(a_, b_, a_.ndim) for a_, b_ in zip(gH, dH))
                def lap(xp_):
                    d2 = lambda v: jax.jvp(lambda a: jax.jvp(lambda y: M.point(pd, H, y), (a,), (v,))[1], (xp_,), (v,))[1]
                    return d2(eye3[0])+d2(eye3[1])+d2(eye3[2])
                gv, gx, Jz = jax.vmap(vg)(pts); lp = jax.vmap(lap)(pts[:nv])
                return tuple(a.astype(jnp.float64) for a in (gv, gx, Jz, lp))

            def active(th, m):
                """Reduced leaves -> value (na, P), reference gradient (na, P, 3), reference Laplacian (na, nv), tangent (na, P, nun), scaling of the solve."""
                gv, gx, Jz, lp = jax.vmap(leafnet)(th, m['cd']); a = th[:, K, None]; s = th[:, K+1, None]; sv = th[:, K+1]; se = jnp.where(jnp.abs(sv) < sfloor, sfloor, sv)
                J = jnp.concatenate([Jz*(sv/se)[:, None, None], jnp.ones_like(gv)[..., None], gv[..., None]], -1)
                return a+s*gv, s[..., None]*gx, s*lp, J, jnp.concatenate([jnp.broadcast_to(1./se[:, None], (th.shape[0], K)), jnp.ones((th.shape[0], 2))], 1)
        elif kind == 'pod':
            self._pod_setup(pod, V); PV, PG, PL = (jnp.asarray(a) for a in self.pod_tabs)

            def active(th, m):
                li = m['cd'].astype(jnp.int32); Jv = PV[li]
                return jnp.einsum('npi,ni->np', Jv, th), jnp.einsum('npdi,ni->npd', PG[li], th), jnp.einsum('npi,ni->np', PL[li], th), Jv, jnp.ones_like(th)
        else:
            def active(th, m):
                na = th.shape[0]; J = jnp.zeros((nv+nfp, nun)).at[jnp.arange(nun), jnp.arange(nun)].set(1./jnp.sqrt(vw[:nun]))
                return jnp.zeros((na, nv+nfp)), jnp.zeros((na, nv+nfp, 3)), jnp.zeros((na, nv)), jnp.broadcast_to(J, (na,)+J.shape), jnp.ones((na, nun))

        def quarter(X):
            """(na, 6, nf, nf, ...) whole-face nodal values -> (na, 6, 5, nf, nf, ...) on the five node sets."""
            return jnp.stack([X if c == (0, 0) else jnp.einsum('iu,jv,nfuv...->nfij...', Ei[c[0]], Ei[c[1]], X) for c in SETS], 2)

        def ptrace(Cp, E):
            out = []
            for k in range(3):
                Ck = jnp.moveaxis(Cp, 1+k, 1)
                for side in (0, 1):
                    tr = jnp.einsum('a,nabc->nbc', E[side], Ck); out.append(jnp.stack([jnp.einsum('ib,jc,nbc->nij', T0[c1], T0[c2], tr) for c1, c2 in SETS], 1))
            return jnp.stack(out, 1)                                      # (Lp, 6, 5, nf, nf)

        def plift(wf):
            R = 0.
            for k in range(3):
                for side in (0, 1):
                    G = sum(jnp.einsum('nij,ib,jc->nbc', wf[:, 2*k+side, s], T0[c1], T0[c2]) for s, (c1, c2) in enumerate(SETS))
                    R = R+jnp.moveaxis(e[side][None, :, None, None]*G[:, None], 1, 1+k)
            return R

        def traces(th, Cp, m):
            act, invh = m['act'], m['invh']; Lp = Cp.shape[0]; na = th.shape[0]; ih = invh[:, None]; iha = invh[act][:, None]
            ud, gr, lp, J, scl = active(th, m); gr = gr*iha[..., None]
            rd = -ud[:, :nv]*gr[:, :nv].sum(-1)+nu*lp*iha**2
            ev = lambda A, B, Cm: jnp.einsum('xa,yb,zc,nabc->nxyz', A, B, Cm, Cp)
            u = ev(B0p, B0p, B0p); r = -u*(ev(B1p, B0p, B0p)+ev(B0p, B1p, B0p)+ev(B0p, B0p, B1p))*invh[:, None, None, None]+nu*(ev(B2p, B0p, B0p)+ev(B0p, B2p, B0p)+ev(B0p, B0p, B2p))*(invh**2)[:, None, None, None]
            uf = ptrace(Cp, e); dn = ptrace(Cp, de)*invh[:, None, None, None, None]
            uq = quarter(ud[:, nv:].reshape(na, NF, nf, nf)); gf_ = gr[:, nv:].reshape(na, NF, nf, nf, 3); dq = quarter(jnp.stack([gf_[:, f, :, :, f//2] for f in range(NF)], 1))
            uf = uf.at[act].set(uq); dn = dn.at[act].set(dq)
            up = uf.reshape(-1, nf, nf)[m['nbi']].reshape(Lp, NF, NS, nf, nf); dp = dn.reshape(-1, nf, nf)[m['nbi']].reshape(Lp, NF, NS, nf, nf)
            wl = m['wall'][..., None, None] > 0; up = jnp.where(wl, -uf, up); dp = jnp.where(wl, dn, dp)
            return uf, up, dn, dp, u, r, ud, J, rd, scl

        def rate(th, Cp, m):
            act, invh = m['act'], m['invh']; na = th.shape[0]
            uf, up, dn, dp, u, r, ud, J, rd, scl = traces(th, Cp, m)
            al = jnp.maximum(jnp.abs(uf), jnp.abs(up))
            fl = -(.5*sg*(.5*up*up-.5*uf*uf)-.5*al*(up-uf))+nu*(.5*sg*(dp-dn)-penalty*m['tau'][..., None, None]*(uf-up))
            wf = fl*fw2*m['wsl'][..., None, None]
            dC = jnp.einsum('xa,yb,zc,nxyz->nabc', B0p, B0p, B0p, r*vwp)+invh[:, None, None, None]*plift(wf)
            Jv = J[:, :nv]; Jf = quarter(J[:, nv:].reshape(na, NF, nf, nf, nun))
            A = jnp.einsum('nqi,q,nqj->nij', Jv, vw, Jv); b = jnp.einsum('nqi,q,nq->ni', Jv, vw, rd)+invh[act][:, None]*jnp.einsum('nfsuvi,nfsuv->ni', Jf, wf[act])
            d = jnp.diagonal(A, axis1=1, axis2=2); wv = jnp.linalg.solve(A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))), b[..., None])[..., 0]
            return jnp.where(m['valid'][:, None] > 0, wv*scl, 0.), dC*m['pm'][:, None, None, None]

        def advance_(th, Cp, m, dt, nsteps):
            f = lambda a, b: rate(a, b, m)
            def step(i, s):
                th, Cp = s; k1 = f(th, Cp); k2 = f(th+.5*dt*k1[0], Cp+.5*dt*k1[1]); k3 = f(th+.5*dt*k2[0], Cp+.5*dt*k2[1]); k4 = f(th+dt*k3[0], Cp+dt*k3[1])
                return th+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), Cp+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            return jax.lax.fori_loop(0, nsteps, step, (th, Cp))

        def sense_(th, Cp, m):
            """Polynomial leaves: size of the top shell. Reduced leaves: degree-3 projection `low`, what it misses `hi`, size of the volume
            right-hand side `rn` and the fraction of it outside the tangent space `res`."""
            na = th.shape[0]; iha = m['invh'][m['act']][:, None]; ud, gr, lp, J, scl = active(th, m); un = ud[:, :nv]; rd = -un*(gr[:, :nv].sum(-1)*iha)+nu*lp*iha**2
            low = jnp.einsum('xa,yb,zc,nxyz->nabc', B0, B0, B0, (un*vw).reshape(na, nq, nq, nq))
            hi = jnp.sqrt((vw*(un-jnp.einsum('xa,yb,zc,nabc->nxyz', B0, B0, B0, low).reshape(un.shape))**2).sum(1))
            Jv = J[:, :nv]; A = jnp.einsum('nqi,q,nqj->nij', Jv, vw, Jv); bv = jnp.einsum('nqi,q,nq->ni', Jv, vw, rd); d = jnp.diagonal(A, axis1=1, axis2=2)
            wv = jnp.linalg.solve(A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))), bv[..., None])[..., 0]
            rn = jnp.sqrt((vw*rd**2).sum(1)); out = jnp.sqrt((vw*(rd-jnp.einsum('nqi,ni->nq', Jv, wv))**2).sum(1))
            top = jnp.sqrt((Cp**2*shell).sum((1, 2, 3)))*m['pm']
            up_ = jnp.abs(jnp.einsum('xa,yb,zc,nabc->nxyz', B0p, B0p, B0p, Cp)).max((1, 2, 3))*m['pm']
            umax = jnp.maximum(up_.max(), (jnp.abs(un).max(1)*m['valid']).max())
            return top, umax, low, hi, rn, out/(rn+1e-300)

        @jax.jit
        def step_sense(th, Cp, m, dt, nsteps):
            th, Cp = advance_(th, Cp, m, dt, nsteps); return th, Cp, sense_(th, Cp, m)

        @jax.jit
        def flux_debug(th, Cp, m):
            uf, up, dn, dp = traces(th, Cp, m)[:4]; al = jnp.maximum(jnp.abs(uf), jnp.abs(up))
            return uf, up, dn, dp, sg*.25*(up*up+uf*uf)-.5*al*(up-uf), nu*(sg*.5*(dp+dn)-penalty*m['tau'][..., None, None]*(uf-up))

        self.advance, self.rate, self.sense, self.step_sense, self.flux_debug = jax.jit(advance_), jax.jit(rate), jax.jit(sense_), step_sense, flux_debug
        self._R = {}; self._fits = {}; self.shapes = set(); self.reset_stats()

    def configure(self, **kw):
        """Set the host-side parameters (thresholds, levels, fit settings) without rebuilding the compiled kernels."""
        d = dict(HOST); d.update(kw)
        for k, v in d.items(): setattr(self, k, v)
        if self.coarsen is None: self.coarsen = .8*2.**-(self.q-1+self.wexp)
        if self.dsplit_max is None: self.dsplit_max = self.dhi
        if self.kind == 'none': self.tol_up = np.inf
        fk = (self.fit_iters, self.sw_iters, self.fit_pts, self.sw_pts)
        if getattr(self, '_fk', None) != fk: self._fits = {}; self._fk = fk
        return self

    # ------------------------------------------------------------------ linear (POD) leaves
    def _pod_setup(self, pod, V):
        """pod: {'coef_l': (nun, P, P, P) coefficients in the orthonormal Legendre basis of degree P-1, mode 0 = the constant}."""
        self.pod = {l: np.asarray(pod[f'coef_{l}'], np.float64) for l in range(2, 6)}; x = self.x; tabs = [[], [], []]
        def leg(xx, P, k):
            sc = np.sqrt(2*np.arange(P)+1)[None]
            return (2.**k)*np.polynomial.legendre.legvander(2*np.asarray(xx)-1, P-1-k)@np.polynomial.legendre.legder(np.eye(P), k, axis=0)*sc if k else np.polynomial.legendre.legvander(2*np.asarray(xx)-1, P-1)*sc
        self._leg = leg
        for l in range(2, 6):
            Cf = self.pod[l]; P = Cf.shape[1]; pts = np.concatenate([self.vp, self.fp.reshape(-1, 3)])
            L0, L1, L2 = ([leg(pts[:, a], P, k) for a in range(3)] for k in range(3)); ev = lambda A, B, Cm: np.einsum('pa,pb,pc,iabc->pi', A, B, Cm, Cf)
            tabs[0].append(ev(L0[0], L0[1], L0[2])); tabs[1].append(np.stack([ev(L1[0], L0[1], L0[2]), ev(L0[0], L1[1], L0[2]), ev(L0[0], L0[1], L1[2])], 1))
            tabs[2].append((ev(L2[0], L0[1], L0[2])+ev(L0[0], L2[1], L0[2])+ev(L0[0], L0[1], L2[2]))[:self.nv])
        self.pod_tabs = [np.stack(t) for t in tabs]; self._podpix = {}

    def pod_eval(self, th, lev, pts):
        out = np.zeros((len(th), len(pts)))
        for l in np.unique(lev):
            Cf = self.pod[int(l)]; P = Cf.shape[1]; L = [self._leg(pts[:, a], P, 0) for a in range(3)]; s = lev == l
            out[s] = th[s]@np.einsum('pa,pb,pc,iabc->ip', L[0], L[1], L[2], Cf)
        return out

    # ------------------------------------------------------------------ evaluation and fitting of reduced leaves (host wrappers)
    def cf(self, lev):
        return np.asarray(lev, np.float64)-2 if self.kind == 'pod' else np.asarray(C.cfeat(np.asarray(lev, np.float64), self.nu))

    def dec_eval(self, th, lev, pts, single=False):
        """Reduced leaves (n, nun) at levels lev, at reference points (P, 3): (n, P)."""
        if self.kind == 'pod': return self.pod_eval(np.asarray(th), np.asarray(lev), np.asarray(pts))
        P = len(pts); K = self.K; nb = 16 if P <= 5000 else (4 if P <= 40000 else 1); key = (P, bool(single), nb)
        if key not in self._R:
            pd_ = self.pd if single else self.pd64; FT_ = self.FT if single else jnp.float64
            self._R[key] = jax.jit(jax.vmap(lambda tc, p_: (tc[K]+tc[K+1]*M.decode(pd_, tc[:K].astype(FT_), tc[K+2].astype(FT_), p_.astype(FT_))).astype(jnp.float64), in_axes=(0, None)))
        out = np.zeros((len(th), P)); cs = self.cf(lev); pj = jnp.asarray(pts)
        for i in range(0, len(th), nb):
            t = np.zeros((nb, K+3)); k = len(th[i:i+nb]); t[:k, :K+2] = th[i:i+nb]; t[:k, K+2] = cs[i:i+nb]; out[i:i+k] = np.asarray(self._R[key](t, pj))[:k]
        return out

    def qmean(self, th, lev):
        return self.dec_eval(th, lev, self.vp)@self.vw_np if len(th) else np.zeros(0)

    def _fit_kernel(self, level, switch):
        key = (int(level), bool(switch))
        if key in self._fits: return self._fits[key]
        K, FT = self.K, self.FT; m = self.sizes[int(level)]; st = max(1, m//(self.sw_pts if switch else self.fit_pts)); iters = self.sw_iters if switch else self.fit_iters
        if self.kind == 'pod':
            A = self.pod_eval(np.eye(self.nun), np.full(self.nun, level), M.grid(m)).T; Ap = jnp.asarray(np.linalg.pinv(A)); Aj = jnp.asarray(A)
            @jax.jit
            def fitb(Pb, tmean):
                y = Pb.reshape(len(Pb), -1); t = y@Ap.T; e_ = jnp.sqrt(((t@Aj.T-y)**2).mean(1)); return t.at[:, 0].set(tmean), e_
            self._fits[key] = fitb; return fitb
        pd, pd64 = self.pd, self.pd64; xf = jnp.asarray(M.grid(m, st), FT); enc = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), self.params['enc'][str(int(level))]); c = float(C.cfeat(level, self.nu))
        vp = jnp.asarray(self.vp); vw = jnp.asarray(self.vw_np)
        def model(t, xx): return t[K]+t[K+1]*M.decode(pd, t[:K], c, xx)
        def fit1(t0, y):
            resf = lambda t: model(t, xf)-y; cost = lambda t: (resf(t).astype(jnp.float64)**2).sum()
            def body(carry, _):
                t, lam, f = carry; r = resf(t).astype(jnp.float64); J = jax.jacfwd(resf)(t).astype(jnp.float64); A = J.T@J
                dd = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -(J.T@r)); tn = t+dd.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
                return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
            t, _, f = jax.lax.scan(body, (t0, 1e-2, cost(t0)), None, length=iters)[0]
            return t, f
        @jax.jit
        def fitb(Pb, tmean):
            Yn, a, s = M.normalize(Pb); z = M.encode(enc, Yn.astype(jnp.float32)).astype(FT); t0 = jnp.concatenate([z, jnp.zeros((len(Pb), 1), FT), jnp.ones((len(Pb), 1), FT)], 1)
            t, f = jax.vmap(fit1)(t0, Yn[:, st//2::st, st//2::st, st//2::st].reshape(len(Pb), -1).astype(FT)); t = t.astype(jnp.float64); sp = s*t[:, K+1]
            gm = jax.vmap(lambda z_: (vw*M.decode(pd64, z_, c, vp)).sum())(t[:, :K])
            return jnp.concatenate([t[:, :K], (tmean-sp*gm)[:, None], sp[:, None]], 1), jnp.sqrt(f/xf.shape[0])*s      # offset fixed by the leaf mean (conservative)
        self._fits[key] = fitb; return fitb

    def fit(self, pix, lev, tmean, switch=True):
        """Pixel leaves (list of (m, m, m), m = self.sizes[level]) -> theta (n, nun) whose quadrature mean is tmean, and rms fit error."""
        th = np.zeros((len(pix), self.nun)); err = np.zeros(len(th)); lev = np.asarray(lev); t0 = time.perf_counter()
        for l in np.unique(lev):
            rows = np.flatnonzero(lev == l); fn = self._fit_kernel(l, switch); m = self.sizes[int(l)]; nb = 4 if len(rows) <= 4 else 16
            for i in range(0, len(rows), nb):
                r = rows[i:i+nb]; P = np.zeros((nb, m, m, m)); tm = np.zeros(nb)
                for j, k in enumerate(r): P[j] = pix[k]; tm[j] = tmean[k]
                P[len(r):] = P[0]; t, e_ = fn(jnp.asarray(P), jnp.asarray(tm)); th[r] = np.asarray(t)[:len(r)]; err[r] = np.asarray(e_)[:len(r)]
        self.t_fit += time.perf_counter()-t0; self.n_fit += len(th); return th, err

    def poly_pixels(self, Cl, m):
        t = self.ref3.phi((np.arange(m)+.5)/m); return np.einsum('xa,yb,zc,nabc->nxyz', t, t, t, Cl)

    def leaf_pixels(self, st, rows, mof, single=True):
        """Voxel blocks of the given leaves, mof(level) voxels across: list of (m, m, m)."""
        out = [None]*len(rows); rows = np.asarray(rows); lev = st['lev'][rows]
        for l in np.unique(lev):
            m = mof(int(l)); sel = np.flatnonzero(lev == l); d = st['isd'][rows[sel]]
            if (~d).any():
                for j, P in zip(sel[~d], self.poly_pixels(st['Cp'][rows[sel[~d]]], m)): out[j] = P
            if d.any():
                for j, P in zip(sel[d], self.dec_eval(st['th'][rows[sel[d]]], np.full(d.sum(), l), M.grid(m), single=single).reshape(-1, m, m, m)): out[j] = P
        return out

    def render(self, st, N=256):
        """Field on the N^3 cell-centre grid (scoring only)."""
        out = np.zeros((N, N, N)); lev, idx = st['lev'], st['idx']; pix = self.leaf_pixels(st, np.arange(len(lev)), lambda l: N >> l, single=False)
        for i in range(len(lev)):
            m = N >> int(lev[i]); a, b, c = idx[i]*m; out[a:a+m, b:b+m, c:c+m] = pix[i]
        return out

    def integral(self, st):
        d = st['isd']; mean = st['Cp'][:, 0, 0, 0].copy()
        if d.any(): mean[d] = self.qmean(st['th'][d], st['lev'][d])
        return float((mean*8.**-st['lev']).sum())

    # ------------------------------------------------------------------ device packing
    def tables(self, lev, idx):
        L = len(lev); Lp = dg.bucket(L); fc = T.faces(lev, idx); nbi = np.arange(Lp*NF*NS, dtype=np.int32).reshape(Lp, NF, NS)
        wall = np.zeros((Lp, NF, NS)); wsl = np.zeros((Lp, NF, NS)); tau = np.zeros((Lp, NF, NS)); invh = np.ones(Lp); invh[:L] = 2.**lev
        cs = lambda c: np.where(c[:, 0] == 0, 0, 1+(c[:, 0]-1)*2+(c[:, 1]-1))
        for k in range(3):
            f = fc[k]; m_, p_, sm, sp, ls = f['m'], f['p'], cs(f['cm']), cs(f['cp']), f['ls']
            assert ((f['cm'] == 0).all(1) | (f['cm'] > 0).all(1)).all() and ((f['cp'] == 0).all(1) | (f['cp'] > 0).all(1)).all()
            nbi[m_, 2*k+1, sm] = (p_*NF+2*k)*NS+sp; nbi[p_, 2*k, sp] = (m_*NF+2*k+1)*NS+sm
            wsl[m_, 2*k+1, sm] = np.where(sm == 0, 1., .25); wsl[p_, 2*k, sp] = np.where(sp == 0, 1., .25); tau[m_, 2*k+1, sm] = 2.**ls; tau[p_, 2*k, sp] = 2.**ls
            for side, rows in ((0, f['lo']), (1, f['hi'])): wall[rows, 2*k+side, 0] = 1.; wsl[rows, 2*k+side, 0] = 1.; tau[rows, 2*k+side, 0] = 2.**lev[rows]
        return dict(Lp=Lp, nbi=jnp.asarray(nbi.reshape(Lp, NF*NS)), wall=jnp.asarray(wall), wsl=jnp.asarray(wsl), tau=jnp.asarray(tau), invh=jnp.asarray(invh), np=dict(nbi=nbi, wall=wall, wsl=wsl, tau=tau))

    def pack(self, st):
        if st.get('tab') is None: st['tab'] = self.tables(st['lev'], st['idx'])
        tb = st['tab']; L = len(st['lev']); Lp = tb['Lp']; act = np.flatnonzero(st['isd']); na = dbucket(len(act)); q = self.q
        a = np.full(na, Lp-1, np.int32); a[:len(act)] = act; th = np.zeros((na, self.nun)); th[:, -1 if self.kind != 'pod' else 0] = 1.; th[:len(act)] = st['th'][act]
        v = np.zeros(na); v[:len(act)] = 1.; cd = np.full(na, float(self.cf(self.dlo))); cd[:len(act)] = self.cf(st['lev'][act])
        Cp = np.zeros((Lp, q, q, q)); Cp[:L] = st['Cp']; Cp[act] = 0.; pm = np.zeros(Lp); pm[:L] = ~st['isd']
        m = dict(act=jnp.asarray(a), valid=jnp.asarray(v), cd=jnp.asarray(cd), pm=jnp.asarray(pm), invh=tb['invh'], nbi=tb['nbi'], wall=tb['wall'], wsl=tb['wsl'], tau=tb['tau'])
        return jnp.asarray(th), jnp.asarray(Cp), m, act, (Lp, na)

    def _indic(self, lev, act, top, umax, low, hi, rn, res):
        L = len(lev); w = 2.**(-(lev-self.pivot)*self.wexp); h = 2.**-lev; q = self.q
        S = dict(umax=umax, ind=top/umax*w, hi=np.zeros(L), res=np.zeros(L), rn=np.zeros(L), eta=np.zeros(L), low=np.zeros((L, q, q, q)))
        S['hi'][act] = hi/umax*w[act]; S['res'][act] = res; S['rn'][act] = rn; S['low'][act] = low
        S['eta'][act] = res*rn*h[act]/umax**2*w[act]                      # out-of-tangent rate x crossing time, as a share of the L2 norm
        return S

    def indicators(self, st, sens, act):
        top, umax, low, hi, rn, res = (np.asarray(o) for o in sens); n = len(act); L = len(st['lev'])
        return self._indic(st['lev'], act, top[:L], max(float(umax), 1e-300), low[:n], hi[:n], rn[:n], res[:n])

    def measure(self, st):
        th, Cp, m, act, key = self.pack(st); return self.indicators(st, self.sense(th, Cp, m), act)

    def unpack(self, st, th, Cp, act):
        L = len(st['lev']); st['Cp'] = np.array(Cp)[:L]; t = st['th'].copy(); t[act] = np.asarray(th)[:len(act)]; st['th'] = t; return st

    def new_state(self, lev, idx, Cp=None):
        L = len(lev); q = self.q; th = np.zeros((L, self.nun)); th[:, -1 if self.kind != 'pod' else 0] = 1.
        return dict(lev=lev, idx=idx, isd=np.zeros(L, bool), Cp=np.zeros((L, q, q, q)) if Cp is None else Cp, th=th, born=np.full(L, -10**6), tab=None)

    # ------------------------------------------------------------------ transfers
    def split_decoder(self, th, lev):
        """Reduced leaves -> degree-3 coefficients of their 8 children (L2 projection, nq Gauss nodes per child axis), mean coefficients
        corrected so the child integrals add up to the parent's quadrature integral. Returns (n, 2, 2, 2, q, q, q) and the non-polynomial part per child."""
        n = len(th); nq = self.nq; pts = np.concatenate([(np.asarray(o)[None]+self.vp)/2 for o in OFF8])
        U = self.dec_eval(th, lev, pts).reshape(n, 2, 2, 2, nq, nq, nq); W = self.vw_np.reshape(nq, nq, nq); B = self.B0
        Cc = np.einsum('xa,yb,zc,nijkxyz->nijkabc', B, B, B, U*W); rec = np.einsum('xa,yb,zc,nijkabc->nijkxyz', B, B, B, Cc)
        hi = np.sqrt((W*(U-rec)**2).sum((4, 5, 6))); Cc[..., 0, 0, 0] += (self.qmean(th, lev)-Cc[..., 0, 0, 0].mean((1, 2, 3)))[:, None, None, None]
        return Cc, hi

    def regrid(self, st, refine, coarsen, S=None, prefit=None, nchk=0, umax=1., allow_dec_children=True):
        lev, idx, isd = st['lev'], st['idx'], st['isd']; nl, ni, kind, src = T.regrid(lev, idx, refine, coarsen)
        if len(nl) == len(lev) and (kind == 0).all(): return st, False
        if S is None: S = self.measure(st) if isd.any() else dict(low=np.zeros_like(st['Cp']))
        low = S['low'].copy(); dsrc = np.unique(src[kind == 2].ravel()) if (kind == 2).any() else np.zeros(0, np.int64); dsrc = dsrc[isd[dsrc]]
        if len(dsrc): low[dsrc, 0, 0, 0] = self.qmean(st['th'][dsrc], lev[dsrc])               # reduced children of a merge: exact mean
        Cview = np.where(isd[:, None, None, None], low, st['Cp']); Cn = dg.transfer(self.ref3, 3, Cview[:, None], kind, src, ni)[:, 0]
        new = self.new_state(nl, ni, Cn); k0 = kind == 0; s0 = src[:, 0]
        new['isd'][k0] = isd[s0[k0]]; new['th'][k0] = st['th'][s0[k0]]; new['Cp'][k0] = st['Cp'][s0[k0]]; new['born'][k0] = st['born'][s0[k0]]; new['born'][~k0] = nchk
        ch = np.flatnonzero((kind == 1) & isd[s0])                          # children of reduced leaves
        if len(ch):
            par = np.unique(s0[ch]); Cc, hi = self.split_decoder(st['th'][par], lev[par]); pos = np.searchsorted(par, s0[ch]); o = ni[ch] & 1
            new['Cp'][ch] = Cc[pos, o[:, 0], o[:, 1], o[:, 2]]; w = 2.**(-(nl[ch]-self.pivot)*self.wexp)
            mk = (hi[pos, o[:, 0], o[:, 1], o[:, 2]]/umax*w >= self.tol_dn) & (nl[ch] <= self.dsplit_max) & allow_dec_children   # children that stay reduced: fit of the parent's field on the child
            if mk.any():
                rows = ch[mk]; pp = np.unique(s0[rows]); pixp = dict(zip(pp.tolist(), self.leaf_pixels(st, pp, lambda l: 2*self.sizes[l+1]))); pix = []
                for r_ in rows:
                    P = pixp[int(s0[r_])]; h = P.shape[0]//2; a, b, c = (ni[r_] & 1)*h; pix.append(P[a:a+h, b:b+h, c:c+h])
                th, _ = self.fit(pix, nl[rows], new['Cp'][rows, 0, 0, 0]); new['th'][rows] = th; new['isd'][rows] = True; new['Cp'][rows] = 0.
        if prefit:                                                          # validated reduced parents
            kk = T.key(nl, ni)
            for r_ in np.flatnonzero(kind == 2):
                if int(kk[r_]) in prefit: new['th'][r_] = prefit[int(kk[r_])]; new['isd'][r_] = True; new['Cp'][r_] = 0.
        return new, True

    def to_decoder(self, st, rows, switch=True, pix=None):
        """Switch polynomial leaves to reduced leaves of the same size (fit, mean kept)."""
        rows = np.asarray(rows)
        if not len(rows): return st, np.zeros(0)
        pix = self.leaf_pixels(st, rows, lambda l: self.sizes[l]) if pix is None else pix; th, err = self.fit(pix, st['lev'][rows], st['Cp'][rows, 0, 0, 0], switch)
        st['th'][rows] = th; st['isd'][rows] = True; st['Cp'][rows] = 0.; return st, err

    def _front_buffer(self, lev, idx, front, split, protect):
        """Leaves coarser than a neighbouring front leaf are split when they could not become reduced leaves themselves; nothing next to a front merges."""
        if not front.any() or not self.buffer: return split & (lev < self.lmax), protect
        look = T.Index(lev, idx); off = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int64)
        fl, fi = lev[front], idx[front]; nb = (fi[:, None, :]+off[None]).reshape(-1, 3); ll = np.repeat(fl, 27); ok = ((nb >= 0) & (nb < (1 << ll)[:, None])).all(1); nb, ll = nb[ok], ll[ok]
        f = look.find(ll, nb); protect[f[f >= 0]] = True
        s = ll >= 1; f = look.find(ll[s]-1, nb[s] >> 1); f = f[f >= 0]; protect[f] = True
        split[f[(lev[f] < self.dlo) | (lev[f] >= self.dhi)]] = True
        return split & (lev < self.lmax), protect

    def adapt(self, st, nchk, S):
        """polynomial sensor fires -> reduced leaf of the same size if its level is in [dlo, dhi], otherwise split;
        reduced leaf: eta > tol_split -> split (children polynomial, or reduced where a polynomial does not hold the field);
        reduced leaf that a polynomial holds (hi < tol_dn) -> polynomial; quiet polynomial siblings merge; a sibling group with a
        reduced member merges to a reduced parent when a fit of the union is accurate (tol_merge)."""
        lev, idx, isd = st['lev'], st['idx'], st['isd']; L = len(lev); umax = S['umax']; age = nchk-st['born']; inr = (lev >= self.dlo) & (lev <= self.dhi) & (self.kind != 'none')
        fire = ~isd & (S['ind'] > self.tol_up); up = fire & inr
        if not self.tree: split = np.zeros(L, bool); coarsen = np.zeros(L, bool); protect = np.zeros(L, bool)
        else:
            split = (fire & ~inr & (lev < self.lmax)) | (isd & (S['eta'] > self.tol_split*self.split_growth**(lev-self.dlo)) & (age >= self.dwell) & (lev < min(self.lmax, self.dsplit_max))) | (lev < self.lmin)
        dn = isd & (S['hi'] < self.tol_dn) & (age >= self.dwell) & ~split
        prefit = {}
        if self.tree:
            split, protect = self._front_buffer(lev, idx, isd | fire, split, np.zeros(L, bool))
            coarsen = ~isd & (S['ind'] < self.coarsen*self.tol_up) & (lev > self.lmin) & ~protect & ~split & ~up
            if self.tol_merge > 0 and isd.any():
                calm = np.where(isd, (S['eta'] < self.merge_screen*self.tol_split) & ~dn, S['ind'] < self.tol_up) & (age >= self.dwell) & ~split & ~up & (lev-1 >= self.dlo)
                pk = T.key(lev-1, idx >> 1); uk, inv, cnt = np.unique(pk, return_inverse=True, return_counts=True)
                good = (cnt == 8) & (np.bincount(inv, weights=calm) == 8) & (np.bincount(inv, weights=isd) >= 1)
                good &= np.asarray([nchk-self.rejected.get(int(k), -10**6) >= self.cooldown*2**(self.nrej.get(int(k), 1)-1) for k in uk]); cand = np.flatnonzero(good)[:self.max_merge_fits]
                if len(cand):
                    means = st['Cp'][:, 0, 0, 0].copy(); d_ = np.flatnonzero(isd & np.isin(inv, cand)); means[d_] = self.qmean(st['th'][d_], lev[d_])
                    groups = [np.flatnonzero(inv == c) for c in cand]; pix = []; tm = []
                    for g in groups:
                        P8 = self.leaf_pixels(st, g, lambda l: self.sizes[l-1]//2); h = P8[0].shape[0]; P = np.zeros((2*h,)*3)
                        for r_, Pc in zip(g, P8): a, b, c = (idx[r_] & 1)*h; P[a:a+h, b:b+h, c:c+h] = Pc
                        pix.append(P); tm.append(means[g].mean())
                    pl = np.asarray([lev[g[0]]-1 for g in groups]); wl = 2.**(-(pl-self.pivot)*self.wexp); th, err = self.fit(pix, pl, np.asarray(tm)); ok = err/umax*wl < self.tol_merge; self.n_merge_try += len(pl)
                    for c, g, t_, o in zip(cand, groups, th, ok):
                        if o: prefit[int(uk[c])] = t_; coarsen[g] = True
                        else: self.rejected[int(uk[c])] = nchk; self.nrej[int(uk[c])] = self.nrej.get(int(uk[c]), 0)+1
        if dn.any():                                                        # same-size switch back to a polynomial
            st['Cp'][dn] = S['low'][dn]; st['Cp'][dn, 0, 0, 0] = self.qmean(st['th'][dn], lev[dn]); st['isd'] = isd & ~dn; self.n_dn += int(dn.sum()); isd = st['isd']
        t1 = time.perf_counter(); changed = False
        if split.any() or coarsen.any():
            nsplit_d = int((split & isd).sum()); st2, changed = self.regrid(st, split, coarsen, S, prefit, nchk, umax)
            if changed:
                kk = T.key(st2['lev'], st2['idx']); keep = T.Index(st2['lev'], st2['idx']).find(lev[up], idx[up]); up_rows = keep[keep >= 0]
                self.n_split_d += nsplit_d; self.n_merge_d += int(sum(int(k) in prefit for k in kk[st2['isd']])) if prefit else 0; self.n_regrid += 1; st = st2
        if not changed: up_rows = np.flatnonzero(up)
        self.t_regrid += time.perf_counter()-t1
        if len(up_rows): st, _ = self.to_decoder(st, up_rows); st['born'][up_rows] = nchk; self.n_up += len(up_rows)
        return st

    # ------------------------------------------------------------------ initial state and time loop
    def u0_pixels(self, u0fn, lev, idx):
        """Initial field on the fit grid of each leaf: list of (m, m, m)."""
        out = []
        for l, i in zip(lev, idx):
            m = self.sizes[int(l)]; g = (i[None]+M.grid(m))*2.**-l; out.append(np.asarray(u0fn(g)).reshape(m, m, m))
        return out

    def initial(self, u0fn, level=None):
        """level given: fixed uniform tree at that level. Otherwise the tree is grown from lmin by the sensor (and by the fit error, tol_fit)."""
        q = self.q; lev, idx = T.uniform(self.lmin if level is None else level, 3); forced = set(); done = {}; shell = np.indices((q, q, q)).max(0) == q-1
        for _ in range(40):
            Cp = dg.project(self.ref3, 3, lev, idx, u0fn, 1)[:, 0]; top = np.sqrt((Cp**2*shell).sum((1, 2, 3))); umax = float(np.abs(np.einsum('xa,yb,zc,nabc->nxyz', self.B0, self.B0, self.B0, Cp)).max())
            fire = top/umax*2.**(-(lev-self.pivot)*self.wexp) > self.tol_up; inr = (lev >= self.dlo) & (lev <= self.dhi) & (self.kind != 'none'); kk = T.key(lev, idx)
            if level is None and self.tree:
                split = (fire & ~inr & (lev < self.lmax)) | np.isin(kk, list(forced)) | (lev < self.lmin)
                split, _ = self._front_buffer(lev, idx, fire, split, np.zeros(len(lev), bool))
                if split.any(): lev, idx = T.regrid(lev, idx, split, np.zeros(len(lev), bool))[:2]; continue
            cand = np.flatnonzero(fire & inr & ~np.isin(kk, list(done)))
            if len(cand):
                pix = self.u0_pixels(u0fn, lev[cand], idx[cand]); th, err = self.fit(pix, lev[cand], Cp[cand, 0, 0, 0], switch=False)
                bad = (err/umax*2.**(-(lev[cand]-self.pivot)*self.wexp) > self.tol_fit) & (lev[cand] < self.dsplit_max) & (level is None) & self.tree
                for r, t_, b in zip(cand, th, bad):
                    if b: forced.add(int(kk[r]))
                    else: done[int(kk[r])] = t_
                if bad.any(): continue
            break
        st = self.new_state(lev, idx, Cp); kk = T.key(lev, idx)
        for r in np.flatnonzero(np.isin(kk, list(done))): st['th'][r] = done[int(kk[r])]; st['isd'][r] = True; st['Cp'][r] = 0.
        return st

    def timestep(self, st, umax):
        lev, isd = st['lev'], st['isd']; dt = np.inf; P2 = self.q**2
        if self.fixed_dt: return self.fixed_dt
        if (~isd).any():
            h = 2.**-lev[~isd].max(); dt = self.cfl*2.78/(1.2*P2*3*umax/h+2.1*self.nu*3*P2*P2/h**2*max(self.penalty, .5)**.5)
        if isd.any(): dt = min(dt, self.cdec*2.**-lev[isd].max()/max(umax, 1e-12))
        return dt

    def counts(self, st):
        lev, isd = st['lev'], st['isd']
        return dict(poly={int(l): int(((lev == l) & ~isd).sum()) for l in np.unique(lev[~isd])}, dec={int(l): int(((lev == l) & isd).sum()) for l in np.unique(lev[isd])})

    def reset_stats(self):
        self.t_fit = self.t_regrid = self.t_loop = 0.; self.n_fit = self.n_up = self.n_dn = self.n_split_d = self.n_merge_d = self.n_merge_try = self.n_regrid = 0; self.rejected = {}; self.nrej = {}

    def run(self, u0fn, outputs, adapt=True, level=None, log=None):
        t0 = time.perf_counter(); self.reset_stats(); new_shapes = 0; st = self.initial(u0fn, level); t_init = time.perf_counter()-t0; self.t_fit = 0.
        copy = lambda s: {k: (v.copy() if isinstance(v, np.ndarray) else None) for k, v in s.items()}
        saved = [copy(st)]; hist = []; t = 0.; nchk = 0; ok = True; umax = self.measure(st)['umax']
        for t_out in outputs:
            while t < t_out-1e-13 and ok:
                dt = self.timestep(st, umax); n = int(np.ceil((t_out-t)/dt-1e-9))
                if n <= self.check: dt = (t_out-t)/n
                else: n = self.check
                a = time.perf_counter(); th, Cp, m, act, key = self.pack(st)
                if key not in self.shapes: self.shapes.add(key); new_shapes += 1
                tn, Cn, sens = self.step_sense(th, Cp, m, dt, n); st = self.unpack(st, tn, Cn, act); S = self.indicators(st, sens, act); t += dt*n; self.t_loop += time.perf_counter()-a
                lev, isd = st['lev'], st['isd']; hist.append(dict(t=t, n=n, dt=dt, L=len(lev), nd=int(isd.sum()), unk=int(isd.sum()*self.nun+(~isd).sum()*self.q**3), hmin=2.**-int(lev.max()), **self.counts(st)))
                if not (np.isfinite(st['th'][isd]).all() and np.isfinite(st['Cp']).all()): ok = False; break
                umax = S['umax']
                if adapt: st = self.adapt(st, nchk, S); nchk += 1
                if log and len(hist) % 10 == 0: print(log, 't', round(t, 4), 'dt', round(dt, 5), 'leaves', len(st['lev']), 'reduced', int(st['isd'].sum()), self.counts(st), 'eta', round(float(S['eta'].max()), 5), f'{time.perf_counter()-t0:.1f}s', flush=True)
            if not ok: break
            t = t_out; saved.append(copy(st))
        wall = time.perf_counter()-t0; steps = sum(h['n'] for h in hist); wt = lambda k: float(sum(h[k]*h['n'] for h in hist)/max(steps, 1)); levels = sorted({l for h in hist for l in list(h['poly'])+list(h['dec'])})
        info = dict(ok=ok, wall=wall, init_seconds=t_init, loop_seconds=self.t_loop, fit_seconds=self.t_fit, regrid_seconds=self.t_regrid, steps=steps,
                    dt_min=min(h['dt'] for h in hist), dt_max=max(h['dt'] for h in hist), mean_unknowns=wt('unk'), max_unknowns=max(h['unk'] for h in hist), mean_leaves=wt('L'), max_leaves=max(h['L'] for h in hist),
                    mean_reduced_leaves=wt('nd'), max_reduced_leaves=max(h['nd'] for h in hist), smallest_leaf=min(h['hmin'] for h in hist),
                    mean_by_level={kind: {str(l): float(sum(h[kind].get(l, 0)*h['n'] for h in hist)/max(steps, 1)) for l in levels} for kind in ('poly', 'dec')},
                    to_reduced=self.n_up, to_polynomial=self.n_dn, reduced_splits=self.n_split_d, reduced_merges=self.n_merge_d, merge_fits_tried=self.n_merge_try,
                    points_per_reduced_leaf=self.points_per_reduced_leaf, tree_changes=self.n_regrid, fits=self.n_fit, new_shapes=new_shapes)
        return saved, info
