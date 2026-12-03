"""The existing polynomial tree run in SINGLE precision (JAX x64 off), without editing release/: same solver classes, same cases,
same scoring as scripts/run_burgers.py (which itself insists on double precision through bench/util.py, so it is not used here).
usage: poly_single.py "p:tol:lmax;..." ADAPT [NU]   -> out/polytree_single_{adaptive|fixed}.json"""
import sys, json, time
import numpy as np, jax
assert not jax.config.x64_enabled, 'run with JAX_ENABLE_X64=false'
import common as C
sys.path.insert(0, f'{C.LANE}/release/adaptive-patch-tree')
from atree import dg, solver as S
from bench import burgers_cases as B, score as SC

plan, adapt = sys.argv[1], int(sys.argv[2]); NU = float(sys.argv[3]) if len(sys.argv) > 3 else C.NU; REFS = C.DEV if NU == C.NU else '/home/tahmid/Dev/patch-tree-refs/burgers2d_hard'; SUF = '' if NU == C.NU else '_lownu'
rows = []; x = (np.arange(C.N)+.5)/C.N; meta = json.load(open(f'{REFS}/result.json'))['rows']
for case in ['devB', 'devC', 'devD']+(['devA'] if NU == C.NU else []):
    row = next(r for r in meta if case in r['case'] and abs(r['nu']-NU) < 1e-12); b = np.load(f'{REFS}/{row["file"]}')['coefficients']; Sx = SC.sines(x, b.shape[-1])
    for item in plan.split(';'):
        p, tol, lmax = item.split(':'); p = int(p); tol = float(tol); lmax = int(lmax); sv = S.burgers(2, p, NU, lmax=lmax, lmin=2 if adapt else lmax, tol=tol)
        try:
            for rep in range(2): saved, info = sv.run(lambda pts: B.initial(pts, row['definition']), B.OUTPUTS, adapt=bool(adapt))
        except Exception as e:
            rows.append(dict(case=row['case'], degree=p, tol=tol, lmax=lmax, adapt=bool(adapt), status='failed: '+repr(e)[:200])); print(rows[-1], flush=True); continue
        errs = [float(np.sqrt(((dg.to_grid(sv.ref, 2, *saved[t], C.N)-Sx@b[k]@Sx.T)**2).mean())/SC.reference_norm(b[k])) for k, t in enumerate([0.]+B.OUTPUTS)]
        rows.append(dict(case=row['case'], degree=p, tol=tol, lmax=lmax, adapt=bool(adapt), status='ok', worst_evolved=max(errs[1:]), errors=errs, dtype=str(np.asarray(saved[.25][2]).dtype), **info)); print({k: v for k, v in rows[-1].items() if k in ('case', 'degree', 'tol', 'lmax', 'worst_evolved', 'wall_seconds', 'steps', 'mean_unknowns', 'dtype')}, flush=True)
        json.dump(rows, open(f'{C.HERE}/out/polytree_single_{"adaptive" if adapt else "fixed"}{SUF}.json', 'w'), indent=1)
