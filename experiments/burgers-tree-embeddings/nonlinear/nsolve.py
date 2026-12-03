"""Stage 1b: cheaper right-hand side and mixed leaves on a fixed uniform tree.

Every leaf carries a nodal field on an nq x nq Gauss grid, i.e. a polynomial of degree nq-1 per axis. The discontinuous-Galerkin
right-hand side (volume, Lax-Friedrichs faces, LDG diffusion, walls) is the EXISTING sum-factorised operator of
release/adaptive-patch-tree/atree/dg.py applied to that polynomial; no derivative of the network is taken.

  decoder leaf : nodal values u = a + s g(z, xi_nodes); only the VALUE and the tangent J = du/d(z, a, s) are evaluated by the
                 network (one reverse pass per node, contracted with the per-leaf hypernetwork Jacobian). The nodal du/dt from the
                 DG operator is projected onto the tangent space:  (J^T W J) theta_dot = J^T W du/dt.
  polynomial leaf (mixed mode): degree-`pdeg` tensor Legendre coefficients; its du/dt is the DG right-hand side truncated to
                 those modes (identical to the patch tree's scheme on that leaf).

Mixed mode switches a leaf to the decoder when the polynomial's highest-degree shell exceeds `tol_up` (the patch tree's sensor,
from the solver's own field) and back to the polynomial when the decoder leaf's content above degree `pdeg` falls below `tol_dn`.
Network evaluations may run in single precision (`f32`); state, DG operator and the small solves stay in double precision.
"""
import sys, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import model as M, common as C, dsolve as D
sys.path.insert(0, f'{C.LANE}/release/adaptive-patch-tree')
from atree import dg, tree as T


class Mixed:
    def __init__(self, params, level, nq, nu=C.NU, K=8, f32=True, pdeg=3, damp=1e-10, sfloor=1e-6, penalty=1., fit_iters=10, tol_up=3e-3, tol_dn=1e-3):
        self.level, self.n, self.K, self.nq, self.q, self.tol_up, self.tol_dn = level, 1 << level, K, nq, pdeg+1, tol_up, tol_dn
        FT = jnp.float32 if f32 else jnp.float64; self.FT = FT; q = self.q; n = self.n
        ref = dg.Ref(nq-1); self.ref3 = ref3 = dg.Ref(pdeg); lev, idx = T.uniform(level, 2); self.lev, self.idx = lev, idx
        mesh = dg.Mesh(ref, lev, idx, 2); self.L = L = len(lev); self.Lp = Lp = mesh.Lp; P = nq
        rhs, _ = dg.make_rhs(ref, 2, 1, lambda u: jnp.stack([.5*u*u]*2), lambda u, k: jnp.abs(u[:, 0]), nu, penalty)
        g, w = np.polynomial.legendre.leggauss(nq); x = (g+1)/2; w = w/2; Bn = jnp.asarray(ref.phi(x)); Btn = jnp.asarray((ref.phi(x)*w[:, None]).T)
        X, Y = np.meshgrid(x, x, indexing='ij'); xi = jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1), FT); vw = jnp.asarray(np.outer(w, w).ravel())
        pd = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), params['dec']); c = float(M.cfeat(level, nu)); self.c = c; hyp = lambda z: M.hyper(pd, z, c)
        self.pd64 = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), params['dec']); real = jnp.asarray((np.arange(Lp) < L).astype(np.float64))

        def leafnet(t):
            z = t[:K].astype(FT); H = hyp(z); dH = jax.jacfwd(hyp)(z)
            def vg(xp):
                gv, gH = jax.value_and_grad(lambda HH: D.point(pd, HH, xp))(H)
                return gv, sum(jnp.tensordot(a_, b_, a_.ndim) for a_, b_ in zip(gH, dH))
            gv, Jz = jax.vmap(vg)(xi); return gv.astype(jnp.float64), Jz.astype(jnp.float64)

        def compose(th, Cp, act):
            gv, Jz = jax.vmap(leafnet)(th); un = th[:, K, None]+th[:, K+1, None]*gv
            mod = jnp.einsum('pa,nab,qb->npq', Btn, un.reshape(-1, nq, nq), Btn)
            U = jnp.zeros((Lp, 1, P, P)).at[:, 0, :q, :q].set(Cp).at[act, 0].set(mod)
            return U, gv, Jz

        def rate(th, Cp, act, valid):
            U, gv, Jz = compose(th, Cp, act); s = th[:, K+1]; se = jnp.where(jnp.abs(s) < sfloor, sfloor, s)
            R = rhs(U, mesh.invh, mesh.geo, mesh.chi)[:, 0]; pm = real.at[act].set(0.)
            Rn = jnp.einsum('pa,nab,qb->npq', Bn, R[act], Bn).reshape(th.shape[0], -1)
            J = jnp.concatenate([Jz*(s/se)[:, None, None], jnp.ones_like(gv)[..., None], gv[..., None]], -1)
            A = jnp.einsum('nqi,q,nqj->nij', J, vw, J); b = jnp.einsum('nqi,q,nq->ni', J, vw, Rn); d = jnp.diagonal(A, axis1=1, axis2=2)
            wv = jnp.linalg.solve(A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))), b[..., None])[..., 0]
            res = jnp.sqrt((vw*(Rn-jnp.einsum('nqi,ni->nq', J, wv))**2).sum(1)/((vw*Rn**2).sum(1)+1e-300))
            dn = jnp.sqrt(d)+1e-300; ev = jnp.linalg.eigvalsh(A/(dn[:, :, None]*dn[:, None, :]))
            return jnp.concatenate([wv[:, :K]/se[:, None], wv[:, K:]], 1)*valid[:, None], R[:, :q, :q]*pm[:, None, None], res, jnp.sqrt(jnp.maximum(ev[:, -1], 0)/jnp.maximum(ev[:, 0], 1e-300))

        @jax.jit
        def advance(th, Cp, act, valid, dt, nsteps):
            f = lambda a, b: rate(a, b, act, valid)[:2]
            def step(i, s):
                th, Cp = s; k1 = f(th, Cp); k2 = f(th+.5*dt*k1[0], Cp+.5*dt*k1[1]); k3 = f(th+.5*dt*k2[0], Cp+.5*dt*k2[1]); k4 = f(th+dt*k3[0], Cp+dt*k3[1])
                return th+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), Cp+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            return jax.lax.fori_loop(0, nsteps, step, (th, Cp))

        @jax.jit
        def sense(th, Cp, act):
            U = compose(th, Cp, act)[0][:, 0]; ii = np.indices((P, P)).max(0)
            top = jnp.sqrt((U[:, :q, :q]**2*jnp.asarray(np.indices((q, q)).max(0) == q-1)).sum((1, 2))); hi = jnp.sqrt((U**2*jnp.asarray(ii >= q)).sum((1, 2)))
            return top, hi, jnp.max(jnp.abs(jnp.einsum('pa,nab,qb->npq', Bn, U, Bn))), U[:, :q, :q]

        self.advance, self.rate, self.sense = advance, jax.jit(rate), sense
        self._setup_fit(params, pd, c, FT, fit_iters, int(round(np.log2(C.NU/nu))))

    def _setup_fit(self, params, pd, c, FT, fit_iters, shift=0):
        # shift: at viscosity nu = 1e-3 / 2^shift the fit uses a pixel grid 2^shift finer and the encoder trained for level - shift (same pixels per leaf, same c)
        level, K = self.level, self.K; ref3 = self.ref3
        # fitting leaves of a pixel field (encoder guess in the network precision + Levenberg-Marquardt), fixed batch of 16
        m = (C.N << shift) >> level; self.mf = m; xs = (np.arange(m)+.5)/m; self.m = C.N >> level; xsc = (np.arange(self.m)+.5)/self.m
        def make(st, iters):
            xf_ = xs[st//2::st]; Xf, Yf = np.meshgrid(xf_, xf_, indexing='ij'); xf = jnp.asarray(np.stack([Xf.ravel(), Yf.ravel()], -1), FT)
            enc = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), params['enc'][str(level-shift)])
            def model(t, xx): return t[K]+t[K+1]*M.decode(pd, t[:K], c, xx)
            def fit1(t0, y):
                resf = lambda t: model(t, xf)-y; cost = lambda t: (resf(t).astype(jnp.float64)**2).sum()
                def body(carry, _):
                    t, lam, f = carry; r = resf(t).astype(jnp.float64); J = jax.jacfwd(resf)(t).astype(jnp.float64); A = J.T@J
                    dd = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -(J.T@r)); tn = t+dd.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
                    return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
                return jax.lax.scan(body, (t0, 1e-2, cost(t0)), None, length=iters)[0][0]
            @jax.jit
            def fitb(Pb):
                Yn, a, s = M.normalize(Pb); z = M.encode(enc, Yn.astype(FT)); t0 = jnp.concatenate([z, jnp.zeros((len(Pb), 1), FT), jnp.ones((len(Pb), 1), FT)], 1)
                t = jax.vmap(fit1)(t0, Yn[:, st//2::st, st//2::st].reshape(len(Pb), -1).astype(FT)).astype(jnp.float64)
                return jnp.concatenate([t[:, :K], (a+s*t[:, K])[:, None], (s*t[:, K+1])[:, None]], 1)
            return fitb
        self._fitb = make(max(1, m//64), fit_iters); self._fitsw = make(max(1, m//32), 4); self.tab = ref3.phi(xsc); self.tab_fit = ref3.phi(xs)                                   # (m, q): polynomial leaf -> pixels
        xa = jnp.asarray(np.stack([a_.ravel() for a_ in np.meshgrid(xsc, xsc, indexing='ij')], -1))
        self._render = jax.jit(jax.vmap(lambda t: t[K]+t[K+1]*M.decode(self.pd64, t[:K], c, xa)))

    # ---------------------------------------------------------------- host-side helpers
    def fit(self, Pl, switch=False):
        """Pixel leaves (k, m, m) -> theta (k, K+2)."""
        out = []
        nb, fn = (4, self._fitsw) if switch else (16, self._fitb)                 # switching: small batch, 32^2 fit points, 4 iterations
        for i in range(0, len(Pl), nb):
            b = Pl[i:i+nb]; pad = np.concatenate([b, np.repeat(b[:1], nb-len(b), 0)]) if len(b) < nb else b; out.append(np.asarray(fn(jnp.asarray(pad)))[:len(b)])
        return np.concatenate(out) if out else np.zeros((0, self.K+2))

    def poly_pixels(self, Cl, fit=False):
        t = self.tab_fit if fit else self.tab; return np.einsum('xa,nab,yb->nxy', t, Cl, t)

    def pack(self, act, th):
        """Pad the active list to a bucket (multiple of 8) so compiled kernels are reused."""
        na = max(8, 8*int(np.ceil(len(act)/8))); a = np.full(na, self.Lp-1, np.int32); a[:len(act)] = act; t = np.zeros((na, self.K+2)); t[:len(act)] = th; t[len(act):, self.K+1] = 1.
        v = np.zeros(na); v[:len(act)] = 1.
        return jnp.asarray(a), jnp.asarray(t), jnp.asarray(v)

    def render(self, act, th, Cp):
        P = self.poly_pixels(np.asarray(Cp)[:self.L])
        if len(act): P[np.asarray(act)] = np.concatenate([np.asarray(self._render(jnp.asarray(th[i:i+64]))) for i in range(0, len(act), 64)]).reshape(-1, self.m, self.m)
        return C.unpatch(P, self.level)

    def initial(self, u0fn, u0pix, mixed):
        """Polynomial projection of the initial field everywhere; decoder fit of the initial field where the sensor asks (or everywhere)."""
        Cp = np.zeros((self.Lp, self.q, self.q)); Cp[:self.L] = dg.project(self.ref3, 2, self.lev, self.idx, u0fn, 1)[:, 0]
        top = np.sqrt((Cp[:self.L]**2*(np.indices((self.q, self.q)).max(0) == self.q-1)).sum((1, 2))); umax = np.abs(u0pix).max()
        act = np.flatnonzero(top/umax > self.tol_up) if mixed else np.arange(self.L); n = self.n; mf = self.mf; th = self.fit(u0pix.reshape(n, mf, n, mf).transpose(0, 2, 1, 3).reshape(n*n, mf, mf)[act]); Cp[act] = 0.   # u0pix is on the fit grid
        return act, th, Cp

    def run(self, u0fn, u0pix, dt, outputs, mixed=True, check=5, dwell=4):
        """Returns saved states at the outputs and bookkeeping. The reference never enters."""
        t0 = time.perf_counter(); act, th, Cp = self.initial(u0fn, u0pix, mixed); t_fit = time.perf_counter()-t0; saved = [(act.copy(), th.copy(), Cp.copy())]
        hist = []; t_switch = 0.; nsw = [0, 0]; ok = True; shapes = set(); born = np.full(self.L, -10**6); nchk = 0   # born: check index at which a leaf became a decoder leaf
        for t_out in outputs:
            nsub = int(round((t_out-(outputs[outputs.index(t_out)-1] if outputs.index(t_out) else 0.))/dt)); done = 0
            while done < nsub:
                n = min(check if mixed else nsub, nsub-done); a, t, v = self.pack(act, th); shapes.add(len(a))
                tn, Cn = self.advance(t, jnp.asarray(Cp), a, v, dt, n); th = np.array(tn)[:len(act)]; Cp = np.array(Cn); done += n; hist.append((len(act), n))
                if not (np.isfinite(th).all() and np.isfinite(Cp).all()): ok = False; break
                if mixed:
                    s0 = time.perf_counter(); a, t, v = self.pack(act, th); top, hi, umax, low = (np.array(o) for o in self.sense(t, jnp.asarray(Cp), a)); umax = float(umax)
                    isd = np.zeros(self.L, bool); isd[act] = True
                    up = np.flatnonzero((~isd) & (top[:self.L]/umax > self.tol_up)); dn = np.flatnonzero(isd & (hi[:self.L]/umax < self.tol_dn) & (nchk-born >= dwell)); nchk += 1; born[up] = nchk
                    if len(dn):
                        Cp[dn] = low[dn]; keep = ~np.isin(act, dn); act, th = act[keep], th[keep]; nsw[1] += len(dn)
                    if len(up):
                        th = np.concatenate([th, self.fit(self.poly_pixels(Cp[up], fit=True), switch=True)]); act = np.concatenate([act, up]); Cp[up] = 0.; nsw[0] += len(up)
                    t_switch += time.perf_counter()-s0
            if not ok: break
            saved.append((act.copy(), th.copy(), Cp.copy()))
        wall = time.perf_counter()-t0; steps = sum(h[1] for h in hist); mean_act = sum(h[0]*h[1] for h in hist)/max(steps, 1)
        return saved, dict(ok=ok, wall=wall, fit_seconds=t_fit, switch_seconds=t_switch, steps=steps, mean_decoder_leaves=mean_act, max_decoder_leaves=max(h[0] for h in hist),
                           to_decoder=nsw[0], to_polynomial=nsw[1], kernel_shapes=len(shapes), mean_unknowns=mean_act*(self.K+2)+(self.L-mean_act)*self.q**2,
                           mean_network_points_per_rhs=mean_act*getattr(self, 'points_per_decoder_leaf', self.nq**2))
