"""Stage 1 driver: solve one case on a fixed uniform decoder tree and score it like scripts/run_burgers.py.

usage: run_stage1.py CASE LEVEL NQ DT [key=value ...]   options: pen, damp, refit (steps between re-fits, 0 = never), f32 (1 = single
precision network evaluations), tag, repeats, k.  Appends one row to out/stage1/<tag>.json. The reference is used only for scoring.
"""
import sys, os, json, time, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, dsolve as D
sys.path.insert(0, f'{C.LANE}/release/adaptive-patch-tree')
from bench import burgers_cases as B, score as SC, refs as R

case, level, nq, dt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); opt = dict(pen=10., damp=1e-10, refit=0, f32=0, tag='runs', repeats=2, k=8, nf=0)
for a in sys.argv[5:]: k_, v_ = a.split('='); opt[k_] = type(opt[k_])(v_) if not isinstance(opt[k_], str) else v_
K = opt['k']; params = pickle.load(open(f'{C.HERE}/out/model_k{K}.pkl', 'rb')); z, row = R.load(C.DEV, case, C.NU); b = z['coefficients']
x = (np.arange(C.N)+.5)/C.N; S = SC.sines(x, b.shape[-1]); ref = [S@b[k]@S.T for k in range(6)]; X, Y = np.meshgrid(x, x, indexing='ij')
u0 = B.initial(np.stack([X.ravel(), Y.ravel()], -1), row['definition'])[0].reshape(C.N, C.N)
sv = D.Solver(params['dec'], level, nq, pen=opt['pen'], damp=opt['damp'], K=K, dtype=jnp.float32 if opt['f32'] else jnp.float64, nf=opt['nf'] or None); fit = D.make_fit(params, level, K)
err = lambda th, k: float(np.sqrt(((sv.render(th)-ref[k])**2).mean())/SC.reference_norm(b[k]))
rec = dict(case=row['case'], level=level, nq=nq, dt=dt, **opt, leaves=sv.n**2, unknowns=sv.n**2*(K+2), points_per_leaf=sv.points_per_leaf, status='ok')
nsub = int(round(.05/dt)); assert abs(nsub*dt-.05) < 1e-12, 'dt must divide 0.05'
for rep in range(opt['repeats']):
    t0 = time.perf_counter(); th = fit(u0); t_fit = time.perf_counter()-t0; ths = [th]; cond = []; t_solve = 0.; t_refit = 0.; ok = True
    for k in range(1, 6):
        a = time.perf_counter(); cur = jnp.asarray(ths[-1], sv.dt_)
        if opt['refit']:
            for s0 in range(0, nsub, opt['refit']):
                cur = sv.advance(cur, dt, min(opt['refit'], nsub-s0)); cur.block_until_ready(); r0 = time.perf_counter()
                cur = jnp.asarray(fit(sv.render(np.asarray(cur))), sv.dt_); t_refit += time.perf_counter()-r0
        else: cur = sv.advance(cur, dt, nsub)
        cur = np.asarray(cur, np.float64); t_solve += time.perf_counter()-a
        if not np.isfinite(cur).all(): ok = False; break
        ths.append(cur)
    wall = time.perf_counter()-t0
    if rep == 0: rec['cold_seconds'] = wall
rec.update(warm_seconds=wall, fit_seconds=t_fit, solve_seconds=t_solve, refit_seconds=t_refit, steps=nsub*5, rhs_evaluations=nsub*20, network_points_per_rhs=sv.n**2*sv.points_per_leaf)
if not ok: rec.update(status='blew up (non-finite)', reached_output=len(ths)-1)
errs = [err(t, k) for k, t in enumerate(ths)]; rec['errors'] = errs
for t in ths:
    cn, um = sv.diag(jnp.asarray(t, sv.dt_)); cn = np.asarray(cn); cond.append(dict(median=float(np.median(cn)), max=float(cn.max()), umax=float(um), znorm_max=float(np.abs(t[:, :K]).max()), znorm_rms=float(np.sqrt((t[:, :K]**2).mean())), s_min=float(np.abs(t[:, K+1]).min())))
rec['diag'] = cond
if ok:
    rec['worst_evolved'] = max(errs[1:]); rec['refit_of_own_final'] = err(fit(sv.render(ths[-1])), 5)
    Zs = np.load(f'{C.HERE}/out/leaf_dec_k{K}.npz'); rec['representation'] = [float(np.sqrt(Zs[f'{row["case"]}|t{k}|L{level}|dec_k{K}'].sum()/(ref[k]**2).sum())) for k in range(1, 6)]
    np.save(f'{C.HERE}/out/stage1/theta_{row["case"]}_L{level}_{opt["tag"]}.npy', np.stack(ths))
os.makedirs(f'{C.HERE}/out/stage1', exist_ok=True); p = f'{C.HERE}/out/stage1/{opt["tag"]}.json'; rows = json.load(open(p)) if os.path.exists(p) else []
rows.append(rec); json.dump(rows, open(p, 'w'), indent=1)
print(json.dumps({k_: (v_ if not isinstance(v_, list) else [round(e, 5) if isinstance(e, float) else e for e in v_]) for k_, v_ in rec.items() if k_ != 'diag'}), flush=True)
print('cond median/max per output:', [(round(c['median'], 1), round(c['max'], 1), round(c['znorm_max'], 2)) for c in cond], flush=True)
