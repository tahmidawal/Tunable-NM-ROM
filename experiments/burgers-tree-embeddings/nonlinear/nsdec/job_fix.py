"""Stage C (i), cluster driver: fixed uniform periodic tree, three-field solver with polynomial / decoder / POD momentum leaves.

  python job_fix.py --out DIR --cases nsA,nsB --levels 3,4 --modes poly,all,mixed,podall,podmixed [--mach 0.05 --model k16w --release 1]

Every run is done `--repeats` times in the process; `warm_seconds` is the last one. Modes: poly = no reduced leaf (the scheme check against the release
polynomial tree on the same tree is in `release_same_tree`), all = every momentum leaf reduced, mixed = sensor switching. pod* = the linear control.
Scoring exactly as scripts/run_ns.py (relative L2 of the velocity on the 1024^2 grid against the spectral reference).
"""
import argparse, json, os, time
import numpy as np, jax
import nscommon as C, nsfix as F
from atree import dg, solver as S
from bench.util import meta, save

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cases', default='nsA,nsB'); ap.add_argument('--levels', default='3,4'); ap.add_argument('--modes', default='poly,all,mixed')
ap.add_argument('--mach', type=float, default=.05); ap.add_argument('--model', default='k16w'); ap.add_argument('--nq', default='2:24,3:16,4:16,5:16'); ap.add_argument('--repeats', type=int, default=2); ap.add_argument('--release', type=int, default=1)
ap.add_argument('--opts', default=''); ap.add_argument('--tag', default='fix'); ap.add_argument('--max-seconds', type=float, default=1500); ap.add_argument('--podn', type=int, default=17); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); NQ = {int(k): int(v) for k, v in (x.split(':') for x in a.nq.split(','))}; kw = eval('dict('+a.opts+')'); model = F.load_model(a.model); OUT = [.3, .6, .9, 1.2]
res = dict(meta=meta(), status='running', device=str(jax.devices()[0]), gpu=os.popen('nvidia-smi --query-gpu=name --format=csv,noheader').read().strip(), mach=a.mach, model=a.model, opts=a.opts, rows=[]); path = f'{a.out}/{a.tag}.json'
for name in a.cases.split(','):
    case, cs, q0, ref, norm = F.case_setup(name, a.mach)
    for lvl in [int(v) for v in a.levels.split(',')]:
        if a.release:                                                     # the release polynomial tree on the same fixed uniform tree
            rel = S.weakly_compressible(2, 3, case['nu'], cs, lmax=lvl, lmin=lvl, tol=1e-2)
            for rep in range(a.repeats): sr, ir = rel.run(q0, OUT, adapt=False)
            e = []; G = {}
            for k, t in enumerate([0.]+OUT):
                lev, idx, Cc = sr[t]; r = dg.to_grid(rel.ref, 2, lev, idx, Cc, C.N, 0); u = dg.to_grid(rel.ref, 2, lev, idx, Cc, C.N, 1)/r; v = dg.to_grid(rel.ref, 2, lev, idx, Cc, C.N, 2)/r; G[k] = (u, v)
                e.append(float(np.sqrt(((u-ref[k][0])**2+(v-ref[k][1])**2).mean())/norm[k]))
            res['rows'].append(dict(case=case['case'], level=lvl, mode='release_same_tree', errors=e, worst_evolved=max(e[1:]), steps=ir['steps'], warm_seconds=ir['wall_seconds'], leaves=4**lvl, mean_velocity_unknowns=32.*4**lvl, mean_total_unknowns=48.*4**lvl, ok=True))
            print(res['rows'][-1], flush=True); save(path, res)
        for mode in a.modes.split(','):
            lin = mode.startswith('pod'); md = mode[3:] if lin else mode
            try:
                sv = F.Fixed(model, lvl, case['nu'], cs, nq=NQ[lvl], pod=F.pod_basis(lvl, a.podn) if lin else None, **kw)
                for rep in range(a.repeats): saved, info = sv.run(q0, OUT, mode=md, max_seconds=a.max_seconds)
            except Exception as ex:
                res['rows'].append(dict(case=case['case'], level=lvl, mode=mode, ok=False, why=repr(ex)[:300])); save(path, res); print(res['rows'][-1], flush=True); continue
            e = []; rd = []; dv = []
            for k, st in enumerate(saved):
                r, u, v = sv.render(st); e.append(float(np.sqrt(((u-ref[k][0])**2+(v-ref[k][1])**2).mean())/norm[k])); rd.append(float(np.abs(r-1).max()))
                if a.release and md == 'poly': dv.append(float(np.sqrt(((u-G[k][0])**2+(v-G[k][1])**2).mean())/norm[k]))
            row = dict(case=case['case'], level=lvl, mode=mode, nq=NQ[lvl], errors=e, worst_evolved=max(e[1:]) if len(e) == 5 else None, max_density_deviation=rd, warm_seconds=info['wall'], numbers_per_reduced_leaf=sv.NT, **info)
            if dv: row['velocity_difference_from_release_same_tree'] = dv
            res['rows'].append(row); save(path, res); print({k: v for k, v in row.items()}, flush=True)
res.update(status='complete'); save(path, res)
