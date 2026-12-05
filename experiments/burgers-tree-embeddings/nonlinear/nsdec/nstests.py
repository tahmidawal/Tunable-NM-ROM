"""Tests of the three-field solvers (local GPU, a few minutes): python nstests.py  -> out/tests.json"""
import json, numpy as np, jax, jax.numpy as jnp
import nscommon as C, nsfix as F, nsat as A
from atree import dg, tree as T, solver as S

case, cs, q0, ref, norm = F.case_setup('nsA', .05); model = F.load_model('k16w'); nu = case['nu']; R = {}; dt = 1e-4
# 1. the fixed-tree solver with polynomial leaves only against the release polynomial tree on the same uniform tree
fx = F.Fixed(model, 3, nu, cs); sv, info = fx.run(q0, [.05], mode='poly'); r, u, v = fx.render(sv[-1])
rel = S.weakly_compressible(2, 3, nu, cs, lmax=3, lmin=3, tol=1e-2); sr, ir = rel.run(q0, [.05], adapt=False); lev, idx, Cc = sr[.05]
g = lambda C_, lev, idx: (lambda rr: (rr, dg.to_grid(rel.ref, 2, lev, idx, C_, C.N, 1)/rr, dg.to_grid(rel.ref, 2, lev, idx, C_, C.N, 2)/rr))(dg.to_grid(rel.ref, 2, lev, idx, C_, C.N, 0))
rr, ur, vr = g(Cc, lev, idx); R['fixed_poly_vs_release_uniform_L3_t0.05'] = dict(velocity_rel_l2=float(np.sqrt(((u-ur)**2+(v-vr)**2).mean())/norm[0]), r_max=float(np.abs(r-rr).max()), steps=(info['steps'], ir['steps']))
# 2. the adaptive code on a uniform tree against the fixed-tree solver (5 RK4 steps)
for f32 in (True, False):
    fx = F.Fixed(model, 3, nu, cs, f32=f32); ad = A.Adaptive(model, nu, cs, nqp=16, lmin=3, f32=f32); lev, idx = T.uniform(3, 2)
    for mode in ('all', 'mixed'):
        act, th, Cf = fx.initial(q0, mode); a, tt, vv = fx.pack(act, th); t1, C1 = fx.advance(tt, jnp.asarray(Cf), a, vv, dt, 5)
        st = ad.new_state(lev, idx, Cf[:64].copy()); st['isd'][act] = True; st['th'][act] = th; th2, Cf2, m, act2, key = ad.pack(st); t2, C2 = ad.advance(th2, Cf2, m, dt, 5)
        R[f"adaptive_vs_fixed_uniform_{mode}_{'single' if f32 else 'double'}"] = dict(theta=float(jnp.abs(t2[:len(act)]-t1[:len(act)]).max()), coefficients=float(jnp.abs(C2[:64]-C1[:64]).max()), reduced_leaves=len(act))
# 3. polynomial leaves only on a non-uniform tree against the release (same tree, no adaptation)
rel = S.weakly_compressible(2, 3, nu, cs, lmax=5, lmin=2, tol=1e-2); lev, idx, Cc = rel.initial(q0); sr, ir = rel.run(q0, [.02], adapt=False, state=(lev, idx, Cc)); rr, ur, vr = g(sr[.02][2], lev, idx)
ad = A.Adaptive(model, nu, cs, reduced=False); st = ad.new_state(lev.copy(), idx.copy(), Cc.copy()); sv, info = ad.run(q0, [.02], adapt=False, state=st); r, u, v = ad.render(sv[-1]); I0, I1 = ad.integrals(sv[0]), ad.integrals(sv[-1])
R['adaptive_poly_vs_release_nonuniform_t0.02'] = dict(leaves={int(l): int((lev == l).sum()) for l in np.unique(lev)}, velocity_rel_l2=float(np.sqrt(((u-ur)**2+(v-vr)**2).mean())/norm[0]), r_max=float(np.abs(r-rr).max()), steps=(info['steps'], ir['steps']), integral_drift=np.abs(I1-I0).tolist())
# 4. mixed non-uniform tree: reduced leaves at levels 2-4 next to polynomial leaves, level jumps
ad = A.Adaptive(model, nu, cs, tol_up=3e-3); ad.n_fit = 0; st = ad.initial(q0); ad.t_fit = 0.; ad.n_split_d = ad.n_regrid = 0
sp = np.zeros(len(st['lev']), bool); sp[[1, 6, 9]] = True; st, _ = ad.regrid(st, sp, np.zeros_like(sp), None, 0)             # split three leaves (two reduced children patterns)
sp = np.zeros(len(st['lev']), bool); sp[np.flatnonzero(st['lev'] == 3)[:2]] = True; I_a = ad.integrals(st); st, _ = ad.regrid(st, sp, np.zeros_like(sp), None, 0); I_b = ad.integrals(st)
th, Cf, m, act, key = ad.pack(st); uf, up, Fn = (np.asarray(o) for o in ad.flux_debug(th, Cf, m)); L = len(st['lev']); tb = st['tab']['np']; Lp = st['tab']['Lp']
Fo = np.moveaxis(Fn, 1, 3).reshape(Lp*12, 3, -1); used = (tb['wsl'].reshape(-1) > 0); used[L*12:] = False; nb = tb['nbi'].reshape(-1); mis = np.abs(Fo[used]+Fo[nb[used]]).max(); half = int(((tb['wsl'] == .5)[:L]).sum())
R['two_sided_flux_mismatch'] = dict(max=float(mis), face_pieces=int(used.sum()), half_face_pieces=half, leaves=ad.counts(st))
R['integral_change_split_reduced'] = np.abs(I_b-I_a).tolist()
tn, Cn = ad.advance(th, Cf, m, 5e-5, 20); st2 = ad.unpack(dict(st), tn, Cn, act); R['integral_drift_20_steps_mixed_tree'] = np.abs(ad.integrals(st2)-ad.integrals(st)).tolist()
# 5. same-size switches keep the leaf means
I0 = ad.integrals(st2); Sx = ad.measure(st2); dn = st2['isd'].copy(); st3 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st2.items()}; st3['Cf'][dn, 1:] = Sx['low'][dn]; st3['Cf'][dn, 1:, 0, 0] = Sx['qm'][dn]; st3['isd'] = np.zeros_like(dn); I1 = ad.integrals(st3)
r0, u0, v0 = ad.render(st2); r1, u1, v1 = ad.render(st3); st3 = ad.to_reduced(st3, np.flatnonzero(dn)); I2 = ad.integrals(st3); r2, u2, v2 = ad.render(st3)
R['switch_reduced_to_polynomial_and_back'] = dict(integral_change=[np.abs(I1-I0).tolist(), np.abs(I2-I1).tolist()], velocity_change_to_polynomial=float(np.sqrt(((u1-u0)**2+(v1-v0)**2).mean())/norm[0]), velocity_change_round_trip=float(np.sqrt(((u2-u0)**2+(v2-v0)**2).mean())/norm[0]))
json.dump(R, open(f'{C.HERE}/out/tests.json', 'w'), indent=1); print(json.dumps(R, indent=1))
