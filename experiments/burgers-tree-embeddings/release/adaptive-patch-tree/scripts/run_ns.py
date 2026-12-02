"""Solve the Navier-Stokes benchmark (2D double shear layers, periodic) with the adaptive patch tree.

  python scripts/run_ns.py --out results/ns --refs refs/ns

--plan is a list of "degree:tolerance:deepest level:Mach number" runs separated by ";".

Ours solves the weakly compressible form (see atree.solver.weakly_compressible) and is scored against
the incompressible spectral reference, so the reported error includes the Mach-number modelling error.
The initial density uses the incompressible initial pressure (one FFT Poisson solve of the initial
velocity, stored with the reference); nothing else uses a global solve.
Score: relative L2 error of the velocity field on a uniform 1024^2 grid.
"""
import sys, argparse, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy.ndimage import map_coordinates
from bench.util import *
from bench import ns_cases as NS, ns_spectral as NR
from atree import dg, solver as S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--refs', required=True); ap.add_argument('--cases', default='nsA,nsB')
    ap.add_argument('--plan', default='3:1e-2:7:0.1'); ap.add_argument('--repeats', type=int, default=2); ap.add_argument('--buffer', type=int, default=1); ap.add_argument('--regrid-every', type=int, default=16)
    ap.add_argument('--grid', type=int, default=1024); ap.add_argument('--fields', type=int, default=0); ap.add_argument('--max-seconds', type=float, default=1e9); ap.add_argument('--adapt', type=int, default=1)
    ap.add_argument('--balanced', type=int, default=1); a = ap.parse_args()
    start = time.perf_counter(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); N = a.grid; refs = Path(a.refs); src = json.loads((refs/'result.json').read_text())
    result = dict(meta=meta(), status='running', version=NS.VERSION, method='atree, weakly compressible Navier-Stokes, RK4', source_result_sha256=digest(refs/'result.json'),
                  scoring=f'uniform {N}^2 cell-centre grid, relative L2 of the velocity against the incompressible spectral reference', rows=[]); save(out/'result.json', result)
    for name in a.cases.split(','):
        row = next(r for r in src['rows'] if name in r['case']); case = row['definition']; assert digest(refs/row['file']) == row['sha256']
        z = np.load(refs/row['file']); K = int(z['store']); p0 = z['pressure0']; M = p0.shape[0]
        ref = [NR.velocity_grid(w, K, N) for w in z['vorticity_hat']]; norm = [float(np.sqrt((f[0]**2+f[1]**2).mean())) for f in ref]; wnorm = [float(np.sqrt((f[2]**2).mean())) for f in ref]
        for n_item, item in enumerate(a.plan.split(';')):
            p, tol, lmax, mach = item.split(':'); p = int(p); tol = float(tol); lmax = int(lmax); mach = float(mach); c = 1./mach
            key = f"{row['case']}_p{p}_tol{tol:g}_L{lmax}_Ma{mach:g}_{'adapt' if a.adapt else 'fixed'}"
            if time.perf_counter()-start > a.max_seconds:
                result['rows'].append(dict(key=key, status='skipped: time budget')); save(out/'result.json', result); continue
            def q0(pts):
                u, v = NS.velocity(pts[:, 0], pts[:, 1], case)
                r = 1.+(map_coordinates(p0, pts.T*M, order=3, mode='grid-wrap')/c**2 if a.balanced else 0.)
                return np.stack([r+0*u, r*u, r*v])
            sv = S.weakly_compressible(2, p, case['nu'], c, lmax=lmax, lmin=3 if a.adapt else lmax, tol=tol, buffer=a.buffer, regrid_every=a.regrid_every, scale=[1., 1., 1.])
            try:
                cold = None
                for attempt in range(a.repeats):
                    saved, info = sv.run(q0, NS.OUTPUTS, log=key if attempt == 0 else None, adapt=bool(a.adapt))
                    if attempt == 0: cold = info['wall_seconds']
                info['cold_wall_seconds'] = cold; info['repeats'] = a.repeats
            except Exception as e:
                result['rows'].append(dict(key=key, status='failed', error=repr(e)[:300])); save(out/'result.json', result); print(key, 'FAILED', repr(e)[:200], flush=True); continue
            errs = []; trees = {}; keep = {}; dens = []
            for k, t in enumerate([0.]+NS.OUTPUTS):
                lev, idx, C = saved[t]; r = dg.to_grid(sv.ref, 2, lev, idx, C, N, 0); u = dg.to_grid(sv.ref, 2, lev, idx, C, N, 1)/r; v = dg.to_grid(sv.ref, 2, lev, idx, C, N, 2)/r
                errs.append(float(np.sqrt(((u-ref[k][0])**2+(v-ref[k][1])**2).mean())/norm[k])); dens.append(float(np.abs(r-1).max()))
                trees[f'{t:g}'] = dict(leaves=len(lev), unknowns=len(lev)*3*(p+1)**2, levels={str(q): int(n) for q, n in enumerate(np.bincount(lev)) if n})
                if a.fields and n_item < a.fields:
                    kx = 2*np.pi*np.fft.fftfreq(N, 1./N); wz = np.fft.ifft(1j*kx[:, None]*np.fft.fft(v, axis=0), axis=0).real-np.fft.ifft(1j*kx[None]*np.fft.fft(u, axis=1), axis=1).real
                    keep[f'w_{k}'] = wz[::2, ::2].astype(np.float32); keep[f'wref_{k}'] = ref[k][2][::2, ::2].astype(np.float32); keep[f'lev_{k}'] = lev.astype(np.int8); keep[f'idx_{k}'] = idx.astype(np.int16)
            rec = dict(key=key, status='ok', case=row['case'], degree=p, tol=tol, lmax=lmax, mach=mach, adapt=bool(a.adapt), trees=trees, errors=errs, worst_evolved=max(errs[1:]), allowance=row['allowance'],
                       max_density_deviation=max(dens), **info)
            if keep:
                np.savez_compressed(out/f'{key}.npz', times=np.asarray([0.]+NS.OUTPUTS), errors=np.asarray(errs), **keep); rec['fields'] = f'{key}.npz'
            result['rows'].append(rec); save(out/'result.json', result)
            print(key, 'errors %', [round(100*e, 3) for e in errs], 'unknowns', round(rec['mean_unknowns']), 'leaves', round(rec['mean_leaves']), 'warm', round(rec['wall_seconds'], 2), 'cold', round(cold, 1), 'steps', rec['steps'], flush=True)
    result.update(status='complete', elapsed_seconds=time.perf_counter()-start); save(out/'result.json', result)


if __name__ == '__main__':
    main()
