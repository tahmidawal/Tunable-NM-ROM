"""Solve the Burgers benchmark (2D or 3D) with the adaptive patch tree and score it.

  python scripts/run_burgers.py --out results/burgers2d --refs refs/burgers2d --dim 2
  python scripts/run_burgers.py --out results/burgers3d --refs refs/burgers3d --dim 3 --nu 0.002 --cases dev3A,dev3B,dev3C,dev3D

--plan is a list of "degree:tolerance:deepest level" runs separated by ";".
No reference enters a solve. References are used only afterwards, for scoring on a uniform grid
(relative L2 against the benchmark's spectral reference). Each run is one (case, degree, tolerance,
deepest level) combination; the last of `--repeats` solves reuses compiled kernels (the warm time).
"""
import sys, argparse, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.util import *
from bench import burgers_cases as B, score as SC, refs as R
from atree import dg, solver as S

OUTPUTS = B.OUTPUTS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--refs', required=True, nargs='+'); ap.add_argument('--dim', type=int, default=2); ap.add_argument('--nu', type=float)
    ap.add_argument('--cases', default='devB,devC,devD'); ap.add_argument('--plan', default='3:1e-2:7'); ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--buffer', type=int, default=1); ap.add_argument('--regrid-every', type=int, default=16); ap.add_argument('--wexp', type=float, default=1.); ap.add_argument('--cfl', type=float, default=.7)
    ap.add_argument('--grid', type=int, default=0); ap.add_argument('--adapt', type=int, default=1); ap.add_argument('--fields', type=int, default=0); ap.add_argument('--max-seconds', type=float, default=1e9)
    a = ap.parse_args(); a.nu = a.nu or B.NU[a.dim]
    start = time.perf_counter(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); d = a.dim; N = a.grid or (1024 if d == 2 else 256)
    result = dict(meta=meta(), status='running', version=B.VERSION, dim=d, nu=a.nu, method='atree: orthonormal polynomial patches on quadtree/octree leaves, face fluxes, RK4, sensor-driven refinement',
                  scoring=f'uniform {N}^{d} cell-centre grid, relative L2 against the benchmark reference', rows=[])
    save(out/'result.json', result); x = (np.arange(N)+.5)/N
    for case in a.cases.split(','):
        z, row = R.load(a.refs, case, a.nu); b = z['coefficients']; Sx = jnp.asarray(SC.sines(x, b.shape[-1])); defn = row['definition']
        u0 = lambda pts: B.initial(pts, defn)
        refgrid = [np.asarray(jnp.einsum('ia,jb,ab->ij' if d == 2 else 'ia,jb,kc,abc->ijk', *([Sx]*d), jnp.asarray(b[k]))) for k in range(6)]
        for n_item, item in enumerate(a.plan.split(';')):
            p, tol, lmax = item.split(':'); p = int(p); tol = float(tol); lmax = int(lmax)
            key = f"{row['case']}_p{p}_tol{tol:g}_L{lmax}_{'adapt' if a.adapt else 'fixed'}_b{a.buffer}_r{a.regrid_every}"
            if time.perf_counter()-start > a.max_seconds:
                result['rows'].append(dict(key=key, status='skipped: time budget')); save(out/'result.json', result); continue
            sv = S.burgers(d, p, a.nu, lmax=lmax, lmin=2 if a.adapt else lmax, tol=tol, buffer=a.buffer, regrid_every=a.regrid_every, wexp=a.wexp, cfl=a.cfl)
            try:
                cold = None
                for attempt in range(a.repeats):
                    saved, info = sv.run(u0, OUTPUTS, log=key if attempt == 0 else None, adapt=bool(a.adapt))
                    if attempt == 0: cold = info['wall_seconds']
                info['cold_wall_seconds'] = cold; info['repeats'] = a.repeats
            except Exception as e:
                result['rows'].append(dict(key=key, status='failed', error=repr(e)[:300])); save(out/'result.json', result); print(key, 'FAILED', repr(e)[:200], flush=True); continue
            errs = []; trees = {}; keep = {}
            for k, t in enumerate([0.]+OUTPUTS):
                lev, idx, C = saved[t]; g = dg.to_grid(sv.ref, d, lev, idx, C, N)
                errs.append(float(np.sqrt(((g-refgrid[k])**2).mean())/SC.reference_norm(b[k])))
                trees[f'{t:g}'] = dict(leaves=len(lev), unknowns=len(lev)*(p+1)**d, levels={str(q): int(v) for q, v in enumerate(np.bincount(lev)) if v})
                if a.fields and n_item < a.fields:
                    sl = (slice(None),)*2+((N//2,) if d == 3 else ()); step = max(1, N//256)
                    keep[f'u_{k}'] = g[sl][::step, ::step].astype(np.float32); keep[f'ref_{k}'] = refgrid[k][sl][::step, ::step].astype(np.float32)
                    keep[f'lev_{k}'] = lev.astype(np.int8); keep[f'idx_{k}'] = idx.astype(np.int16)
            rec = dict(key=key, status='ok', case=row['case'], degree=p, tol=tol, lmax=lmax, adapt=bool(a.adapt), buffer=a.buffer, regrid_every=a.regrid_every, trees=trees, **info)
            if keep:
                np.savez_compressed(out/f'{key}.npz', times=np.asarray([0.]+OUTPUTS), errors=np.asarray(errs), **keep); rec['fields'] = f'{key}.npz'
            rec.update(SC.summarize(errs, row['allowance'])); result['rows'].append(rec); save(out/'result.json', result)
            print(key, 'worst', rec['worst_evolved'], 'unknowns', round(rec['mean_unknowns']), 'leaves', round(rec['mean_leaves']), 'warm', round(rec['wall_seconds'], 2), 'cold', round(cold, 1), 'steps', rec['steps'], flush=True)
    result.update(status='complete', elapsed_seconds=time.perf_counter()-start); save(out/'result.json', result)


if __name__ == '__main__':
    main()
