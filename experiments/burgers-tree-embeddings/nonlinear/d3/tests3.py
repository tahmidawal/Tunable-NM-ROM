"""Tests of the 3D mixed octree solver (asolve3.Tree3). Cluster driver: python tests3.py --out DIR [--nq 8]; writes DIR/tests3.json.

1. uniform tree: the right-hand side of Tree3 against an independent implementation written for a uniform tree only (`fixed_rate`:
   structured neighbours by array shifts, every derivative of the decoder by plain automatic differentiation of the whole leaf model,
   tangent by forward mode with respect to all leaf parameters), in double precision;
2. level jumps: the numerical flux seen from the two sides of every face piece must cancel; the outside state used by a fine leaf
   against a direct evaluation of its coarse neighbour (this measures the interpolation of reduced-leaf traces);
3. conservation: rate of change of the integral plus the flux through the walls;
4. split then merge (polynomial leaves: exact; decoder leaves: change of the field), and the integral through switch/split/merge.
"""
import argparse, json, os, sys
import numpy as np, jax, jax.numpy as jnp
import common3 as C, model3 as M, asolve3 as A
from atree import tree as T
from bench import burgers_cases as B


def legtab(x, q, k):
    return np.stack([np.sqrt(2*a+1)*2.**k*np.polynomial.legendre.Legendre.basis(a).deriv(k)(2*np.asarray(x)-1) if k else np.sqrt(2*a+1)*np.polynomial.legendre.Legendre.basis(a)(2*np.asarray(x)-1) for a in range(q)], -1)


def fixed_rate(sv, st, damp=1e-10):
    """Independent right-hand side on a UNIFORM tree (see the module docstring). Returns (dtheta of the reduced leaves, dC of all leaves)."""
    l = int(st['lev'][0]); n = 1 << l; h = 1./n; L = n**3; q = sv.q; nq, nf, nu, pen, K = sv.nq, sv.nf, sv.nu, sv.penalty, sv.K; assert (st['lev'] == l).all() and (st['idx'] == T.uniform(l, 3)[1]).all()
    x, w = sv.x, sv.w; g, wf = np.polynomial.legendre.leggauss(nf); xf = (g+1)/2; wf = wf/2; P0, P1, P2 = (legtab(x, q, k) for k in range(3)); F0 = legtab(xf, q, 0); E0, E1 = legtab([0., 1.], q, 0), legtab([0., 1.], q, 1)
    Cp = st['Cp']; ev = lambda a, b, c: np.einsum('xa,yb,zc,nabc->nxyz', a, b, c, Cp)
    U = ev(P0, P0, P0); Gs = (ev(P1, P0, P0)+ev(P0, P1, P0)+ev(P0, P0, P1))/h; Lp = (ev(P2, P0, P0)+ev(P0, P2, P0)+ev(P0, P0, P2))/h**2
    UF = np.zeros((L, 6, nf, nf)); DN = np.zeros((L, 6, nf, nf))
    for k in range(3):
        Ck = np.moveaxis(Cp, 1+k, 1)
        for s in (0, 1): UF[:, 2*k+s] = np.einsum('a,ib,jc,nabc->nij', E0[s], F0, F0, Ck); DN[:, 2*k+s] = np.einsum('a,ib,jc,nabc->nij', E1[s], F0, F0, Ck)/h
    act = np.flatnonzero(st['isd']); vp = sv.vp; fp = sv.fp.reshape(-1, 3); Jv = Jf = None
    if len(act):
        pd = sv.pd64; c = float(C.cfeat(l, nu)); f = lambda th, xi: th[K]+th[K+1]*M.decode(pd, th[:K], c, xi[None])[0]
        val = jax.jit(jax.vmap(jax.vmap(f, (None, 0)), (0, None))); grad = jax.jit(jax.vmap(jax.vmap(jax.grad(f, 1), (None, 0)), (0, None)))
        lap = jax.jit(jax.vmap(jax.vmap(lambda th, xi: jnp.trace(jax.hessian(f, 1)(th, xi)), (None, 0)), (0, None))); jac = jax.jit(jax.vmap(jax.vmap(jax.jacfwd(f, 0), (None, 0)), (0, None)))
        th = jnp.asarray(st['th'][act]); uv = np.asarray(val(th, jnp.asarray(vp))); gv = np.asarray(grad(th, jnp.asarray(vp)))/h; lv = np.asarray(lap(th, jnp.asarray(vp)))/h**2
        U[act] = uv.reshape(-1, nq, nq, nq); Gs[act] = gv.sum(-1).reshape(-1, nq, nq, nq); Lp[act] = lv.reshape(-1, nq, nq, nq)
        uf = np.asarray(val(th, jnp.asarray(fp))).reshape(-1, 6, nf, nf); gf = np.asarray(grad(th, jnp.asarray(fp))).reshape(-1, 6, nf, nf, 3)/h
        UF[act] = uf; DN[act] = np.stack([gf[:, fa, :, :, fa//2] for fa in range(6)], 1); Jv = np.asarray(jac(th, jnp.asarray(vp))); Jf = np.asarray(jac(th, jnp.asarray(fp))).reshape(-1, 6, nf, nf, K+2)
    R = -U*Gs+nu*Lp; g3 = lambda a: a.reshape((n, n, n)+a.shape[1:]); FL = np.zeros((L, 6, nf, nf))
    for k in range(3):
        for s in (0, 1):
            fa = 2*k+s; um = g3(UF[:, fa]); dn = g3(DN[:, fa]); up = np.roll(g3(UF[:, 2*k+1-s]), 1 if s == 0 else -1, k); dp = np.roll(g3(DN[:, 2*k+1-s]), 1 if s == 0 else -1, k)
            edge = [slice(None)]*3; edge[k] = 0 if s == 0 else n-1; edge = tuple(edge); up[edge] = -um[edge]; dp[edge] = dn[edge]; sg = -1. if s == 0 else 1.
            al = np.maximum(abs(um), abs(up)); FL[:, fa] = (-(.5*sg*(.5*up*up-.5*um*um)-.5*al*(up-um))+nu*(.5*sg*(dp-dn)-pen/h*(um-up))).reshape(L, nf, nf)
    W3 = np.einsum('i,j,k->ijk', w, w, w); W2 = np.outer(wf, wf); dC = np.einsum('xa,yb,zc,nxyz->nabc', P0, P0, P0, R*W3)
    for k in range(3):
        for s in (0, 1): dC += np.moveaxis(np.einsum('a,ib,jc,nij->nabc', E0[s], F0, F0, FL[:, 2*k+s]*W2), 1, 1+k)/h
    dth = np.zeros((len(act), K+2))
    for i, a in enumerate(act):
        Am = Jv[i].T@(W3.ravel()[:, None]*Jv[i]); b = Jv[i].T@(W3.ravel()*R[a].ravel())+np.einsum('fuvi,fuv->i', Jf[i], FL[a]*W2)/h; d = np.diag(Am)
        dth[i] = np.linalg.solve(Am+np.diag(damp*(d+d.mean())), b)
    dC[act] = 0.
    return dth, dC, Jv


def field_at(sv, st, row, xi):
    """Direct evaluation of one leaf at reference points (independent of the solver's face tables)."""
    if st['isd'][row]: return sv.dec_eval(st['th'][row:row+1], st['lev'][row:row+1], xi)[0]
    t = [legtab(xi[:, a], sv.q, 0) for a in range(3)]; return np.einsum('pa,pb,pc,abc->p', t[0], t[1], t[2], st['Cp'][row])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--nq', type=int, default=8); ap.add_argument('--model', default=f'{C.HERE}/out/model_k16.pkl'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    mdl = A.load_model(a.model); case = B.CASES3D[1]; u0 = lambda p: B.initial(p, case); res = dict(nq=a.nq, case=case['case'], gpu=str(jax.devices()[0].device_kind), model=os.path.basename(a.model))
    # ---- 1. uniform tree against the independent right-hand side (double precision), and a short run in single-precision network arithmetic
    sv = A.Tree3(mdl, nq=a.nq, f32=False, tree=False); st = sv.initial(u0, level=2); th, Cp, m, act, _ = sv.pack(st); dth, dC = sv.rate(th, Cp, m); dth = np.asarray(dth)[:len(act)]; dC = np.asarray(dC)[:len(st['lev'])]
    rth, rC, Jv = fixed_rate(sv, st); du = np.einsum('npi,ni->np', Jv, rth); res['uniform'] = dict(dudt_max_diff=float(np.abs(np.einsum('npi,ni->np', Jv, dth)-du).max()), dudt_scale=float(np.abs(du).max()), reduced_leaves=int(len(act)), leaves=int(len(st['lev'])), dtheta_max_diff=float(np.abs(dth-rth).max()), dtheta_scale=float(np.abs(rth).max()), dC_max_diff=float(np.abs(dC-rC).max()), dC_scale=float(np.abs(rC).max()))
    sv32 = A.Tree3(mdl, nq=a.nq, f32=True, tree=False); d32 = np.asarray(sv32.rate(th, Cp, m)[0])[:len(act)]; res['uniform']['dudt_single_vs_double'] = float(np.abs(np.einsum('npi,ni->np', Jv, d32-dth)).max())
    print('uniform', res['uniform'], flush=True)
    # ---- a tree with every kind of level jump: reduced leaves at level 2, some polynomial neighbours and one reduced leaf refined
    lev, idx, isd = st['lev'], st['idx'], st['isd']; d0 = np.flatnonzero(isd); nb = np.flatnonzero(~isd & (np.abs(idx-idx[d0[0]]).sum(1) == 1)); refine = np.zeros(len(lev), bool); refine[nb[:2]] = True; refine[d0[-1]] = True
    sv.tol_dn = 0.; S = sv.measure(st); st2, _ = sv.regrid(st, refine, np.zeros(len(lev), bool), S, umax=S['umax']); th, Cp, m, act, _ = sv.pack(st2); tb = st2['tab']['np']; L = len(st2['lev'])
    uf, up, dn, dp, Fn, Dn = (np.asarray(o) for o in sv.flux_debug(th, Cp, m)); live = (tb['wsl'][:L] > 0) & (tb['wall'][:L] == 0); nbi = tb['nbi'][:L]
    mis = np.abs(Fn.reshape(-1, sv.nf, sv.nf)[nbi]+Fn[:L])[live].max(); misd = np.abs(Dn.reshape(-1, sv.nf, sv.nf)[nbi]+Dn[:L])[live].max()
    # outside state against a direct evaluation of the neighbour, at the fine side of every jump (whole fine face <-> quarter of the coarse leaf)
    worst = dict(poly=0., reduced=0.); njump = 0; xf = sv.xf
    for r in range(L):
        for f in range(6):
            o = int(nbi[r, f, 0]); r2, f2, s2 = o//30, (o % 30)//5, o % 5
            if not live[r, f, 0] or s2 == 0: continue
            k = f//2; t1, t2 = [x_ for x_ in range(3) if x_ != k]; c1, c2 = A.SETS[s2]; xi = np.zeros((sv.nf, sv.nf, 3)); xi[..., k] = f2 % 2; xi[..., t1] = (xf/2+(c1-1)*.5)[:, None]; xi[..., t2] = (xf/2+(c2-1)*.5)[None, :]
            e_ = np.abs(field_at(sv, st2, r2, xi.reshape(-1, 3)).reshape(sv.nf, sv.nf)-up[r, f, 0]).max(); kind = 'reduced' if st2['isd'][r2] else 'poly'; worst[kind] = max(worst[kind], float(e_)); njump += 1
    res['jumps'] = dict(leaves=int(L), reduced_leaves=int(st2['isd'].sum()), levels={int(l): int((st2['lev'] == l).sum()) for l in np.unique(st2['lev'])}, face_pieces=int(live.sum()), fine_faces_at_jumps=njump,
                        two_sided_advective_flux_mismatch=float(mis), two_sided_diffusive_flux_mismatch=float(misd), outside_state_error_coarse_polynomial=worst['poly'], outside_state_error_coarse_reduced=worst['reduced'], umax=float(S['umax']))
    print('jumps', res['jumps'], flush=True)
    # ---- 3. conservation on that tree: d/dt of the integral + flux through the walls
    def conservation(svx, stx):
        th, Cp, m, act, _ = svx.pack(stx); L = len(stx['lev']); dth, dC = (np.asarray(o) for o in svx.rate(th, Cp, m)); h = 2.**-stx['lev']; rate = (dC[:L, 0, 0, 0]*h**3)[~stx['isd']].sum()
        if len(act):
            eps = 1e-6; t0 = stx['th'][act]; d = dth[:len(act)]; rate += (((svx.qmean(t0+eps*d, stx['lev'][act])-svx.qmean(t0-eps*d, stx['lev'][act]))/(2*eps))*h[act]**3).sum()
        Fn, Dn = (np.asarray(o)[:L] for o in svx.flux_debug(th, Cp, m)[4:]); W2 = np.outer(*(np.polynomial.legendre.leggauss(svx.nf)[1]/2,)*2); wall = stx['tab']['np']['wall'][:L] > 0
        out = (((Fn-Dn)*W2).sum((-1, -2))*wall*(h**2)[:, None, None]).sum(); gross = (np.abs((Fn-Dn)*W2).sum((-1, -2))*(stx['tab']['np']['wsl'][:L] > 0)*(h**2)[:, None, None]).sum()
        return dict(rate_of_integral=float(rate), wall_outflow=float(out), imbalance=float(rate+out), relative_to_gross_face_flux=float(abs(rate+out)/gross))
    svp = A.Tree3(None, kind='none', nq=a.nq, tree=False); stp = svp.new_state(st2['lev'], st2['idx'], __import__('atree.dg', fromlist=['x']).project(svp.ref3, 3, st2['lev'], st2['idx'], u0, 1)[:, 0])
    res['conservation'] = dict(polynomial_only=conservation(svp, stp), mixed=conservation(sv, st2)); print('conservation', res['conservation'], flush=True)
    # ---- 4. split then merge, and the integral through the transfers
    I0 = sv.integral(st); S = sv.measure(st); ref_field = sv.render(st, 64)
    out = {}
    for name, allow, sp, si in (('polynomial_children', False, 8, 4), ('reduced_children_fit8pts_4it', True, 8, 4), ('reduced_children_fit16pts_4it', True, 16, 4), ('reduced_children_fit16pts_10it', True, 16, 10)):
        sv.sw_pts, sv.sw_iters = sp, si; sv._fits = {}; sv.t_fit = 0.
        sv.tol_dn = 0. if allow else np.inf; refine = np.zeros(len(st['lev']), bool); refine[d0] = True; s1, _ = sv.regrid(st, refine, np.zeros_like(refine), S, umax=S['umax'], allow_dec_children=allow); I1 = sv.integral(s1); f1 = sv.render(s1, 64)
        ch = s1['lev'] == 3; pk = T.key(s1['lev'][ch]-1, s1['idx'][ch] >> 1); prefit = {}; rows = np.flatnonzero(ch)
        for k_ in np.unique(pk):                                           # merge every split group back to a reduced parent (fit of the union)
            g = rows[pk == k_]; P8 = sv.leaf_pixels(s1, g, lambda l: sv.sizes[l-1]//2); hh = P8[0].shape[0]; P = np.zeros((2*hh,)*3)
            for r_, Pc in zip(g, P8): a_, b_, c_ = (s1['idx'][r_] & 1)*hh; P[a_:a_+hh, b_:b_+hh, c_:c_+hh] = Pc
            means = s1['Cp'][g, 0, 0, 0].copy(); dd = s1['isd'][g]
            if dd.any(): means[dd] = sv.qmean(s1['th'][g[dd]], s1['lev'][g[dd]])
            t_, _ = sv.fit([P], [2], [means.mean()], switch=False); prefit[int(k_)] = t_[0]
        S1 = sv.measure(s1); s2, _ = sv.regrid(s1, np.zeros(len(s1['lev']), bool), ch, S1, prefit, umax=S['umax']); I2 = sv.integral(s2); f2 = sv.render(s2, 64); nrm = np.sqrt((ref_field**2).mean())
        out[name] = dict(children_reduced=int(s1['isd'].sum()), field_change_after_split=float(np.sqrt(((f1-ref_field)**2).mean())/nrm), field_change_after_split_and_merge=float(np.sqrt(((f2-ref_field)**2).mean())/nrm),
                         fit_seconds_warm_or_cold=float(sv.t_fit), integral_drift_split=float(I1-I0), integral_drift_merge=float(I2-I1), leaves_after=int(len(s2['lev'])))
    svq = A.Tree3(None, kind='none', nq=a.nq); l0, i0 = T.uniform(2, 3); Cq = __import__('atree.dg', fromlist=['x']).project(svq.ref3, 3, l0, i0, u0, 1)[:, 0]; sq = svq.new_state(l0, i0, Cq.copy())
    s1, _ = svq.regrid(sq, np.ones(64, bool), np.zeros(64, bool)); s2, _ = svq.regrid(s1, np.zeros(512, bool), np.ones(512, bool)); out['polynomial_leaves_max_coefficient_change'] = float(np.abs(s2['Cp']-Cq).max())
    # switch to reduced and back
    sv.tol_dn = 1e-3; stc = {k_: (v.copy() if isinstance(v, np.ndarray) else None) for k_, v in st.items()}; pr = np.flatnonzero(~stc['isd'])[:4]; Ia = sv.integral(stc); stc, _ = sv.to_decoder(stc, pr); out['integral_drift_switch_to_reduced'] = float(sv.integral(stc)-Ia)
    res['transfers'] = out; print('transfers', out, flush=True)
    json.dump(res, open(f'{a.out}/tests3.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
