"""Is the level-3 solver error on a case a representation problem or a discretisation problem?

(1) solver field vs reference, best decoder fit of the reference (stage 0) vs reference, solver vs best fit, at each output.
(2) restart test: put the solver ON the best fit of the reference at output k and integrate one output interval; error after it.
(3) share of the right-hand side that lies outside the decoder tangent space at the best-fit state (per leaf, median / max).
The reference enters here as a diagnostic only (never in a scored solve). usage: case_c.py CASE   -> out/stage1b/case_<CASE>.json
"""
import sys, json, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, nsolve as NS, msolve as MS

case = sys.argv[1]; l = 3; K = 8; params = pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')); sv = MS.Strong(params, l, 16, f32=False); ref = C.dev_fields(case)
Z = np.load(f'{C.HERE}/out/leaf_dec_k8.npz'); ths = np.load(f'{C.HERE}/out/stage1/theta_{case}_L{l}_main.npy'); nrm = lambda a, k: float(np.linalg.norm(a)/np.linalg.norm(ref[k-1]))
def best(k):
    P = C.patches(ref[k-1], l); a0 = P.mean((1, 2)); s0 = P.std((1, 2))+1e-12; t = Z[f'{case}|t{k}|L{l}|lat_k{K}'].astype(np.float64)
    return np.concatenate([t[:, :K], (a0+s0*t[:, K])[:, None], (s0*t[:, K+1])[:, None]], 1)
act = np.arange(sv.L); Cp = np.zeros((sv.Lp, 4, 4)); rows = []
for k in range(1, 6):
    sol = sv.render(act, ths[k], Cp); fit = sv.render(act, best(k), Cp); r = dict(case=case, output=k, solver_vs_reference=nrm(sol-ref[k-1], k), bestfit_vs_reference=nrm(fit-ref[k-1], k), solver_vs_bestfit=nrm(sol-fit, k))
    a, t, v = sv.pack(act, best(k)); _, _, res, cn = sv.rate(t, jnp.asarray(Cp), a, v); res = np.asarray(res); E = C.patches(ref[k-1]**2, l).sum((1, 2)); big = E > .01*E.max()
    r.update(outside_tangent_median=float(np.median(res[big])), outside_tangent_max=float(res[big].max()))
    if k < 5:
        tn, _ = sv.advance(t, jnp.asarray(Cp), a, v, .0025, 20); nxt = sv.render(act, np.asarray(tn), Cp)
        r.update(restart_error_after_one_interval=float(np.linalg.norm(nxt-ref[k])/np.linalg.norm(ref[k])), bestfit_error_there=float(np.linalg.norm(sv.render(act, best(k+1), Cp)-ref[k])/np.linalg.norm(ref[k])))
    rows.append(r); print(r, flush=True)
json.dump(rows, open(f'{C.HERE}/out/stage1b/case_{case}.json', 'w'), indent=1)
