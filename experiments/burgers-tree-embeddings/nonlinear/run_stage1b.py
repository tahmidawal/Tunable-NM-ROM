"""Stage 1b driver: nodal-DG decoder solver (all leaves decoder, or mixed polynomial/decoder leaves), scored like scripts/run_burgers.py.

usage: run_stage1b.py CASE LEVEL NQ DT [key=value ...]
options: solver (nodal = derivatives from the nodal interpolant, nsolve.py; strong = network derivatives, msolve.py), mixed (0 = every leaf is a decoder leaf, 1 = polynomial leaves that switch), f32, tol_up, tol_dn, check, penalty, damp,
fit_iters, tag, repeats. Appends one row to out/stage1b/<tag>.json. The reference is used only for scoring.
"""
import sys, os, json, time, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, nsolve as NS
from bench import burgers_cases as B, score as SC, refs as R

case, level, nq, dt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); opt = dict(solver='nodal', mixed=0, f32=1, tol_up=3e-3, tol_dn=1e-3, check=5, dwell=4, nu=1e-3, penalty=0., damp=1e-10, fit_iters=10, tag='runs', repeats=2)
for a in sys.argv[5:]: k_, v_ = a.split('='); opt[k_] = type(opt[k_])(v_) if not isinstance(opt[k_], str) else v_
K = 8; params = pickle.load(open(f'{C.HERE}/out/model_k{K}.pkl', 'rb')); NU = opt['nu']; REFS = C.DEV if NU == 1e-3 else '/home/tahmid/Dev/patch-tree-refs/burgers2d_hard'; z, row = R.load(REFS, case, NU); b = z['coefficients']; shift = int(round(np.log2(1e-3/NU)))
x = (np.arange(C.N)+.5)/C.N; S = SC.sines(x, b.shape[-1]); ref = [S@b[k]@S.T for k in range(6)]; X, Y = np.meshgrid(x, x, indexing='ij')
u0fn = lambda pts: B.initial(pts, row['definition']); Nf = C.N << shift; xf = (np.arange(Nf)+.5)/Nf; u0 = B.initial2d(xf[:, None], xf[None, :], row['definition'])   # initial field on the fit grid
import msolve as MS
opt['penalty'] = opt['penalty'] or (1. if opt['solver'] == 'nodal' else 10.)
sv = (NS.Mixed if opt['solver'] == 'nodal' else MS.Strong)(params, level, nq, nu=NU, f32=bool(opt['f32']), damp=opt['damp'], penalty=opt['penalty'], fit_iters=opt['fit_iters'], tol_up=opt['tol_up'], tol_dn=opt['tol_dn'])
assert abs(round(.05/dt)*dt-.05) < 1e-12, 'dt must divide 0.05'
rec = dict(case=row['case'], level=level, nq=nq, dt=dt, **opt, leaves=sv.L, status='ok')
for rep in range(opt['repeats']):
    saved, info = sv.run(u0fn, u0, dt, B.OUTPUTS, mixed=bool(opt['mixed']), check=opt['check'], dwell=opt['dwell'])
    if rep == 0: rec['cold_seconds'] = info['wall']
rec.update(info); rec['warm_seconds'] = info.pop('wall'); rec['solve_seconds'] = rec['warm_seconds']-info['fit_seconds']-info['switch_seconds']
if not info['ok']: rec.update(status='blew up (non-finite)', reached_output=len(saved)-1)
rec['errors'] = [float(np.sqrt(((sv.render(*s)-ref[k])**2).mean())/SC.reference_norm(b[k])) for k, s in enumerate(saved)]
rec['decoder_leaves_at_outputs'] = [int(len(s[0])) for s in saved]
# diagnostics at the outputs: tangent-projection residual and conditioning on decoder leaves; warm cost of one right-hand side
diag = []
for s in saved:
    a, t, v = sv.pack(s[0], s[1]); _, _, res, cn = sv.rate(t, jnp.asarray(s[2]), a, v); res = np.asarray(res)[:len(s[0])]; cn = np.asarray(cn)[:len(s[0])]
    diag.append(dict(projection_residual_median=float(np.median(res)) if len(res) else 0., projection_residual_max=float(res.max()) if len(res) else 0., cond_max=float(cn.max()) if len(cn) else 0.))
rec['diag'] = diag; a, t, v = sv.pack(saved[-1][0], saved[-1][1]); Cp = jnp.asarray(saved[-1][2]); jax.block_until_ready(sv.rate(t, Cp, a, v)); t0 = time.perf_counter()
for _ in range(20): o = sv.rate(t, Cp, a, v)
jax.block_until_ready(o); rec['rhs_ms_at_final_state'] = (time.perf_counter()-t0)/20*1e3; rec['padded_decoder_leaves_at_final_state'] = int(len(a))
if info['ok']:
    rec['worst_evolved'] = max(rec['errors'][1:])
os.makedirs(f'{C.HERE}/out/stage1b', exist_ok=True); p = f'{C.HERE}/out/stage1b/{opt["tag"]}.json'; rows = json.load(open(p)) if os.path.exists(p) else []
np.savez(f'{C.HERE}/out/stage1b/state_{row["case"]}_L{level}_{opt["tag"]}{"" if NU == 1e-3 else "_lownu"}.npz', **{f'{n_}{k}': s[i] for k, s in enumerate(saved) for i, n_ in enumerate(['act', 'th', 'Cp'])})
rows.append(rec); json.dump(rows, open(p, 'w'), indent=1)
print(rec['case'], f'L{level} nq{nq} dt{dt} mixed{opt["mixed"]} f32:{opt["f32"]}', rec['status'], 'err%', [round(100*e, 2) for e in rec['errors']], 'dec leaves', rec['decoder_leaves_at_outputs'], 'warm', round(rec['warm_seconds'], 2),
      'solve', round(rec['solve_seconds'], 2), 'fit', round(rec['fit_seconds'], 2), 'switch', round(rec['switch_seconds'], 2), 'rhs ms', round(rec['rhs_ms_at_final_state'], 2), 'resid', [round(d['projection_residual_median'], 2) for d in diag], 'cond', round(max(d['cond_max'] for d in diag), 1), flush=True)
