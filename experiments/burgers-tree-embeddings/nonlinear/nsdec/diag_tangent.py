"""Diagnostic (local GPU, about a minute): fraction of the momentum rate of decoder leaves that lies outside the decoder's tangent space,
on a uniform tree with every leaf a decoder leaf, at t = 0 and after short advances. python diag_tangent.py -> out/tangent.json"""
import json, numpy as np, jax.numpy as jnp
import nscommon as C, nsfix as F, nsat as A
from atree import tree as T
R = {}
for name in ('nsA', 'nsB'):
    case, cs, q0, ref, norm = F.case_setup(name, .05); model = F.load_model('k16w'); nu = case['nu']
    for lvl in (3, 4):
        fx = F.Fixed(model, lvl, nu, cs); ad = A.Adaptive(model, nu, cs, nqp=16, lmin=lvl); lev, idx = T.uniform(lvl, 2)
        act, th, Cf = fx.initial(q0, 'all'); st = ad.new_state(lev, idx, Cf[:len(lev)].copy()); st['isd'][act] = True; st['th'][act] = th
        dt = 2.5e-5 if lvl == 4 else 5e-5; t = 0.; rows = []
        for nsteps in (0, 200, 800):
            if nsteps:
                th2, Cf2, m, act2, key = ad.pack(st); tn, Cn = ad.advance(th2, Cf2, m, dt, nsteps); st = ad.unpack(st, tn, Cn, act2); t += dt*nsteps
            S = ad.measure(st); r = S['res'][act]; rn = S['rn'][act]
            rows.append(dict(t=t, out_fraction_median=float(np.median(r)), out_fraction_rate_weighted=float(np.sqrt((r**2*rn**2).sum()/(rn**2).sum())), out_fraction_min=float(r.min()), out_fraction_max=float(r.max())))
            print(name, lvl, rows[-1], flush=True)
        R[f'{case["case"]}_level{lvl}'] = rows
json.dump(R, open(f'{C.HERE}/out/tangent.json', 'w'), indent=1)
