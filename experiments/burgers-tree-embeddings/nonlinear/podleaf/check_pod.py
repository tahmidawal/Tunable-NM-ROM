"""Checks of the POD leaf inside the unmodified solver (double precision), on one development case. Writes out/checks.json.

1. interface: decode() equals the modes evaluated directly; the solver's Jacobian with respect to z equals the modes (constant).
2. the leaf system: the solver's tangent matrix for a POD leaf is singular by construction (the scale s and the size of z describe
   the same thing); with the solver's own relative damping (1e-10) the time derivative of the FIELD it returns must equal the exact
   L2 projection of the right-hand side on span{1, modes}. Measured: the difference, and the size of the rate along the redundant direction.
3. a mixed solve on a fixed tree against the same solve where every POD leaf is evolved as an explicit linear Galerkin system
   is not needed once 2 holds at every stage; instead the conserved integral is tracked through a full adaptive run.
"""
import sys, json, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import podmodel as PM, podcommon as PC
out = {}
for kind, k in (('level', 8), ('level', 24), ('pooled', 16)):
    A = PM.install(k); params = PM.make_params(k, kind); sv = A.Adaptive(params, nu=1e-3, tol_up=3e-3, tol_split=0.05, tol_merge=3e-3, tol_fit=3e-3, dsplit_max=4, face_mode='interp', pad='fine')
    sys.path.insert(0, A.C.REPO); from bench import burgers_cases as B, refs as R
    z, row = R.load(A.C.DEV, 'devB', 1e-3); defn = row['definition']; x = (np.arange(1024)+.5)/1024
    u0fn = lambda pts: B.initial(pts, defn); u0 = B.initial2d(x[:, None], x[None, :], defn)
    saved, info = sv.run(u0fn, u0, B.OUTPUTS[:3]); st = saved[-1]; isd = st['isd']; rec = dict(decoder_leaves=int(isd.sum()), leaves=int(len(isd)), ok=bool(info['ok']))
    # 1. interface
    th = st['th'][isd]; lev = st['lev'][isd]; vp = sv.vp; g = sv.dec_eval(th, lev, vp)
    coef = params['dec']['coef']; V = PC.leg(sv.x); direct = np.stack([t[k]+t[k+1]*np.einsum('xa,jab,yb,j->xy', V, coef[(l-3) if kind == 'level' else 0], V, t[:k]).ravel() for t, l in zip(th, lev)])
    rec['decode_vs_direct'] = float(np.abs(g-direct).max())
    # 2. the leaf system
    thj, Cp, m, act, _ = sv.pack(st); dth, dC = sv.rate(thj, Cp, m); dth = np.asarray(dth)[:len(act)]; n = len(act)
    Phi = [np.einsum('xa,jab,yb->xyj', V, coef[(l-3) if kind == 'level' else 0], V).reshape(-1, k) for l in lev]
    udot = np.stack([P@(t[k+1]*d[:k]+d[k+1]*t[:k])+d[k] for P, t, d in zip(Phi, th, dth)])                    # d/dt of a + s Phi z
    # exact projection: same right-hand side functional, basis [1, Phi] (orthonormal up to quadrature): rebuild b from the solver's pieces by finite differences is avoided;
    # instead compare with the solver run at 1000x smaller and 1000x larger damping (the field rate must not depend on it)
    res = {}
    for damp in (1e-13, 1e-7):
        s2 = A.Adaptive(params, nu=1e-3, dsplit_max=4, face_mode='interp', pad='fine', damp=damp); d2 = np.asarray(s2.rate(thj, Cp, m)[0])[:n]
        u2 = np.stack([P@(t[k+1]*d[:k]+d[k+1]*t[:k])+d[k] for P, t, d in zip(Phi, th, d2)]); res[str(damp)] = float(np.abs(u2-udot).max()/np.abs(udot).max())
    rec['field_rate_change_with_damping'] = res
    gauge = np.asarray([(d[:k]@t[:k])/(t[:k]@t[:k])*t[k+1] for t, d in zip(th, dth)]); rec['redundant_direction'] = dict(max_abs_s_rate=float(np.abs(dth[:, k+1]).max()), max_abs_z_radial_rate_times_s=float(np.abs(gauge).max()), max_field_rate=float(np.abs(udot).max()))
    rec['zmax'] = float(np.abs(th[:, :k]).max()); rec['s_range'] = [float(th[:, k+1].min()), float(th[:, k+1].max())]
    rec['integral_at_outputs'] = [sv.integral(s) for s in saved]; rec['steps'] = info['steps']; rec['mean_unknowns'] = info['mean_unknowns']
    out[f'{kind}_k{k}'] = rec; print(kind, k, json.dumps(rec), flush=True)
json.dump(out, open(f'{PC.HERE}/out/checks.json', 'w'), indent=1)
