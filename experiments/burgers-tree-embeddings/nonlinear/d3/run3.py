"""Solve development cases with the mixed octree (asolve3.Tree3) and/or the released polynomial octree, score both the same way.

  python run3.py --out DIR --tag T --cases dev3B,dev3C --kind decoder --configs "nq=12,tol_split=0.05;..." --poly "3:1e-2:6;2:1e-2:7"

A config is a comma list of Tree3 keyword arguments, plus `level=L` (fixed uniform tree at level L) and `adapt=0` (no switching at all).
--poly entries are degree:tolerance:deepest level[:fixed] for the released solver (atree.solver.burgers), exactly as scripts/run_burgers.py.
Error = relative L2 on the 256^3 cell-centre grid against the spectral reference, worst of the five saved times. Warm seconds = the last
of --repeats solves in this process. The reference enters scoring only. Writes DIR/T.json.
"""
import argparse, json, os, sys, time
import numpy as np, jax, jax.numpy as jnp
import common3 as C, cases3 as K3, asolve3 as A
from atree import dg, solver as S
from bench import burgers_cases as B

OUT = [.05, .1, .15, .2, .25]; INT = {'nq', 'nf', 'nqp', 'lmin', 'lmax', 'dlo', 'dhi', 'check', 'dwell', 'fit_iters', 'sw_iters', 'fit_pts', 'sw_pts', 'cooldown', 'max_merge_fits', 'dsplit_max', 'tree', 'f32', 'buffer', 'level', 'adapt', 'pivot'}
EXTRA = os.environ.get('D3_REFS', '/cluster/tufts/paralab/tawal01/ptb-shared/d3/refs')


def load_case(name):
    for c in B.CASES3D:
        if name in c['case']: return c['case'], C.dev_coefficients(c['case']), (lambda p, c=c: B.initial(p, c))
    z = np.load(f'{EXTRA}/{name}_nu0.002.npz'); d = json.loads(str(z['definition_json']))
    return name, z['coefficients'], (lambda p: K3.initial(p[:, 0], p[:, 1], p[:, 2], d)[None])


def mem():
    try: s = jax.devices()[0].memory_stats(); return dict(peak_bytes=int(s.get('peak_bytes_in_use', 0)), bytes=int(s.get('bytes_in_use', 0)))
    except Exception: return {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--cases', default='dev3B,dev3C,dev3D'); ap.add_argument('--kind', default='decoder')
    ap.add_argument('--model', default=f'{C.HERE}/out/model_k16.pkl'); ap.add_argument('--pod', default=f'{C.HERE}/out/pod18.npz'); ap.add_argument('--configs', default=''); ap.add_argument('--poly', default=''); ap.add_argument('--repeats', type=int, default=2)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); N = 256; rows = []; path = f'{a.out}/{a.tag}.json'
    meta = dict(tag=a.tag, gpu=str(jax.devices()[0].device_kind), job=os.environ.get('SLURM_JOB_ID'), commit=os.environ.get('SOURCE_COMMIT'), kind=a.kind, model=os.path.basename(a.model) if a.kind == 'decoder' else None, grid=N)
    save = lambda: json.dump(dict(meta=meta, rows=rows), open(path, 'w'), indent=1)
    model = A.load_model(a.model) if a.kind == 'decoder' else None; pod = dict(np.load(a.pod)) if a.kind == 'pod' else None
    solvers = {}                                                       # compiled kernels are shared by every config with the same quadrature
    for cname in a.cases.split(','):
        case, b, u0 = load_case(cname); refgrid = [np.asarray(C.synth(b[k], N)) for k in range(6)]; rn = [float(np.sqrt((g**2).mean())) for g in refgrid]
        err = lambda k, g: float(np.sqrt(((g-refgrid[k])**2).mean())/rn[k])
        for item in [x for x in a.poly.split(';') if x]:
            f = item.split(':'); p, tol, lmax = int(f[0]), float(f[1]), int(f[2]); fixed = len(f) > 3; sv = S.burgers(3, p, C.NU, lmax=lmax, lmin=lmax if fixed else 2, tol=tol, buffer=1, regrid_every=16)
            try:
                cold = None
                for r in range(a.repeats):
                    saved, info = sv.run(u0, OUT, adapt=not fixed); cold = info['wall_seconds'] if r == 0 else cold
                errs = [err(k, dg.to_grid(sv.ref, 3, *saved[t], N)) for k, t in enumerate([0.]+OUT)]; lv = int(max(saved[t][0].max() for t in OUT))
                rows.append(dict(method='polynomial tree, fixed uniform' if fixed else 'polynomial tree, adaptive', case=case, setting=f'degree {p}, tol {tol:g}, deepest {lmax}', degree=p, tol=tol, errors=errs, worst=max(errs[1:]), unknowns=info['mean_unknowns'], max_unknowns=info['max_unknowns'],
                                 leaves=info['mean_leaves'], smallest_leaf=2.**-lv, steps=info['steps'], warm_seconds=info['wall_seconds'], cold_seconds=cold, ok=True, **mem()))
            except Exception as e_: rows.append(dict(method='polynomial tree', case=case, setting=item, ok=False, error=repr(e_)[:300]))
            save(); print(rows[-1]['method'], case, item, {k: rows[-1].get(k) for k in ('worst', 'unknowns', 'steps', 'warm_seconds')}, flush=True)
        for cfg in [x for x in a.configs.split(';') if x]:
            kw = {}
            for kv in cfg.split(','):
                k, v = kv.split('='); kw[k] = int(v) if k in INT else float(v)
            level = kw.pop('level', None); adapt = bool(kw.pop('adapt', 1)); kern = {k: kw.pop(k) for k in list(kw) if k in A.KERNEL}; key = tuple(sorted(kern.items()))
            if key not in solvers: solvers[key] = A.Tree3(model, kind=a.kind, pod=pod, **kern)
            sv = solvers[key].configure(**kw)
            try:
                cold = None
                for r in range(a.repeats):
                    saved, info = sv.run(u0, OUT, adapt=adapt, level=level, log=f'{case} {cfg}' if r == 0 else None); cold = info['wall'] if r == 0 else cold
                    if not info['ok']: break
                msolve = mem()
                errs = [err(k, sv.render(s_, N)) for k, s_ in enumerate(saved)]; errs += [float('nan')]*(6-len(errs)); integ = [sv.integral(s_) for s_ in saved]
                rows.append(dict(method={'decoder': 'decoder tree', 'pod': 'linear POD tree', 'none': 'polynomial leaves in this code'}[a.kind], case=case, setting=cfg, errors=errs, worst=max(errs[1:]) if info['ok'] else None, unknowns=info['mean_unknowns'], max_unknowns=info['max_unknowns'],
                                 leaves=info['mean_leaves'], reduced_leaves=info['mean_reduced_leaves'], smallest_leaf=info['smallest_leaf'], steps=info['steps'], warm_seconds=info['wall'], cold_seconds=cold, ok=bool(info['ok']), integrals=integ, info=info, peak_bytes_after_solve=msolve.get('peak_bytes'), **mem()))
            except Exception as e_: rows.append(dict(method=a.kind, case=case, setting=cfg, ok=False, error=repr(e_)[:400]))
            save(); print(a.kind, case, cfg, {k: rows[-1].get(k) for k in ('ok', 'worst', 'unknowns', 'reduced_leaves', 'steps', 'warm_seconds', 'error')}, flush=True)
    meta['status'] = 'complete'; save()


if __name__ == '__main__':
    main()
