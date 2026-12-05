"""Stage C (ii) / D, cluster driver: adaptive mixed tree against the released adaptive polynomial tree, same job, same GPU, same Mach number.

  python job_at.py --out DIR --cases nsA --configs "tol_up=3e-3,tol_fit=3e-3,tol_split=4e-3;..." [--leaf dec|pod] [--poly "3:1e-2:7;3:3e-3:7"] [--mach 0.05]

Every run is done `--repeats` times in the process; warm_seconds is the last one (all kernels compiled). Scoring as scripts/run_ns.py.
Polynomial tree rows: "degree:tolerance:deepest level", solved by atree.solver.weakly_compressible exactly as scripts/run_ns.py does.
"""
import argparse, os, time
import numpy as np, jax
import nscommon as C, nsfix as F, nsat as A
from atree import dg, solver as S
from bench.util import meta, save

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cases', default='nsA,nsB'); ap.add_argument('--configs', default=''); ap.add_argument('--leaf', default='dec'); ap.add_argument('--poly', default='')
ap.add_argument('--mach', type=float, default=.05); ap.add_argument('--model', default='k16w'); ap.add_argument('--repeats', type=int, default=2); ap.add_argument('--tag', default='at'); ap.add_argument('--max-seconds', type=float, default=1800); ap.add_argument('--podn', type=int, default=17); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); model = F.load_model(a.model); OUT = [.3, .6, .9, 1.2]; path = f'{a.out}/{a.tag}.json'
res = dict(meta=meta(), status='running', device=str(jax.devices()[0]), gpu=os.popen('nvidia-smi --query-gpu=name --format=csv,noheader').read().strip(), mach=a.mach, model=a.model, leaf=a.leaf, rows=[])
pod = {l: F.pod_basis(l, a.podn) for l in C.LEVELS} if a.leaf == 'pod' else None
for name in a.cases.split(','):
    case, cs, q0, ref, norm = F.case_setup(name, a.mach)
    for item in [x for x in a.poly.split(';') if x]:
        p, tol, lmax = item.split(':'); p = int(p); tol = float(tol); lmax = int(lmax); sv = S.weakly_compressible(2, p, case['nu'], cs, lmax=lmax, lmin=3, tol=tol, buffer=1, regrid_every=16, scale=[1., 1., 1.])
        try:
            for rep in range(a.repeats): saved, info = sv.run(q0, OUT)
        except Exception as ex:
            res['rows'].append(dict(case=case['case'], mode='polynomial tree', cfg=item, ok=False, why=repr(ex)[:200])); save(path, res); continue
        e = []; hm = 1.
        for k, t in enumerate([0.]+OUT):
            lev, idx, Cc = saved[t]; r = dg.to_grid(sv.ref, 2, lev, idx, Cc, C.N, 0); u = dg.to_grid(sv.ref, 2, lev, idx, Cc, C.N, 1)/r; v = dg.to_grid(sv.ref, 2, lev, idx, Cc, C.N, 2)/r
            e.append(float(np.sqrt(((u-ref[k][0])**2+(v-ref[k][1])**2).mean())/norm[k])); hm = min(hm, 2.**-int(lev.max()))
        row = dict(case=case['case'], mode='polynomial tree', cfg=item, degree=p, ok=True, errors=e, worst_evolved=max(e[1:]), steps=info['steps'], warm_seconds=info['wall_seconds'], mean_leaves=info['mean_leaves'],
                   mean_velocity_unknowns=info['mean_leaves']*2*(p+1)**2, mean_total_unknowns=info['mean_unknowns'], smallest_leaf=hm, smallest_leaf_at_outputs=hm, final_levels={str(q): int(n) for q, n in enumerate(np.bincount(saved[OUT[-1]][0])) if n})
        res['rows'].append(row); save(path, res); print(row, flush=True)
    for cfg in [x for x in a.configs.split(';') if x]:
        kw = eval('dict('+cfg+')')
        try:
            ad = A.Adaptive(model, case['nu'], cs, pod=pod, **kw)
            for rep in range(a.repeats): saved, info = ad.run(q0, OUT, log=f'{name} {cfg}' if rep == 0 else None, max_seconds=a.max_seconds)
        except Exception as ex:
            import traceback; traceback.print_exc(); res['rows'].append(dict(case=case['case'], mode=a.leaf, cfg=cfg, ok=False, why=repr(ex)[:300])); save(path, res); continue
        e = []; rd = []
        for k, st in enumerate(saved):
            r, u, v = ad.render(st); e.append(float(np.sqrt(((u-ref[k][0])**2+(v-ref[k][1])**2).mean())/norm[k])); rd.append(float(np.abs(r-1).max()))
        row = dict(case=case['case'], mode=a.leaf, cfg=cfg, errors=e, worst_evolved=max(e[1:]) if len(e) == 5 else None, max_density_deviation=rd, warm_seconds=info['wall'], final_leaves=ad.counts(saved[-1]), **info)
        res['rows'].append(row); save(path, res); print(row, flush=True)
res.update(status='complete'); save(path, res)
