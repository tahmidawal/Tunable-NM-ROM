"""Flow past a cylinder (DFG 2D-2, Reynolds 100) with the adaptive patch tree.

  python scripts/run_cylinder.py --out results/cylinder

Weakly compressible Navier-Stokes on a quadtree over the channel; the cylinder is an immersed solid
(penalization), and the leaves on its surface are kept at the deepest level. No body-fitted mesh.
The last 0.4 of the channel is a sponge that absorbs the artificial sound waves before the outflow.
--plan lists runs as "degree:tolerance:deepest level:Mach number" (Mach relative to the peak inflow velocity).
The run is scored on the benchmark's own quantities: drag and lift maxima, Strouhal number, pressure difference.
"""
import sys, argparse, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.util import *
from bench import cylinder_case as CY
from atree import dg, solver as S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--plan', default='3:1e-2:5:0.1'); ap.add_argument('--re', type=float, default=100.)
    ap.add_argument('--end', type=float, default=8.); ap.add_argument('--window', type=float, default=2.); ap.add_argument('--eta', type=float, default=5e-5); ap.add_argument('--smooth', type=float, default=.25); ap.add_argument('--inset', type=float, default=3.); ap.add_argument('--cfl', type=float, default=.7); ap.add_argument('--sponge', type=float, default=.4); ap.add_argument('--sponge-strength', type=float, default=6.)
    ap.add_argument('--buffer', type=int, default=1); ap.add_argument('--regrid-every', type=int, default=16); ap.add_argument('--fields', type=int, default=0); ap.add_argument('--max-seconds', type=float, default=1e9); a = ap.parse_args()
    start = time.perf_counter(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); nu = CY.UMEAN*CY.DIAMETER/a.re; L = np.asarray(CY.LENGTHS); R = np.asarray(CY.ROOTS)
    result = dict(meta=meta(), status='running', case='DFG 2D-2 cylinder', reynolds=a.re, nu=nu, reference=CY.REFERENCE, ranges_1996=CY.RANGES_1996,
                  method='atree, weakly compressible Navier-Stokes, immersed cylinder by penalization, RK4', rows=[]); save(out/'result.json', result)
    for n_item, item in enumerate(a.plan.split(';')):
        p, tol, lmax, mach = item.split(':'); p = int(p); tol = float(tol); lmax = int(lmax); mach = float(mach); c = CY.UMAX/mach; key = f"cylinder_Re{a.re:g}_p{p}_tol{tol:g}_L{lmax}_Ma{mach:g}"
        if time.perf_counter()-start > a.max_seconds:
            result['rows'].append(dict(key=key, status='skipped: time budget')); save(out/'result.json', result); continue
        hf = (L/R).min()/2**lmax; delta = a.smooth*hf
        # the indicator is shifted into the solid by `inset` smoothing widths, so it is ~0 on the true surface and the flow is not stopped outside it
        solid = lambda pts: .5*(1-np.tanh((CY.distance(pts)+a.inset*delta)/delta))
        def mask(pts):                                                   # [solid indicator, sponge rate]: the sponge fills the last part of the channel
            s = np.clip((pts[:, 0]-(L[0]-a.sponge))/a.sponge, 0., 1.); return np.stack([solid(pts), a.sponge_strength*c/a.sponge*s*s])
        def keep_fine(lev, idx):                                         # leaves cut by the cylinder surface (with a margin of one fine leaf)
            h = (L/R)[None]*2.**-lev[:, None]; lo = idx*h; hi = lo+h; cx = np.asarray(CY.CENTER)[None]
            near = np.hypot(*np.maximum(np.maximum(lo-cx, cx-hi), 0.).T); far = np.hypot(*np.maximum(np.abs(lo-cx), np.abs(hi-cx)).T)
            return (near <= CY.RADIUS+1.5*hf) & (far >= CY.RADIUS-1.5*hf)
        wall = np.asarray([0, 1, 1]); zero = lambda pts: np.zeros((3, len(pts)))
        bc = {(0, 0): (np.asarray([0, 2, 2]), lambda pts: np.stack([0*pts[:, 1], CY.inflow(pts[:, 1]), 0*pts[:, 1]])), (0, 1): (np.asarray([2, 0, 0]), lambda pts: np.stack([1+0*pts[:, 1], 0*pts[:, 1], 0*pts[:, 1]])),
              (1, 0): (wall, zero), (1, 1): (wall, zero)}
        def q0(pts):                                                     # inflow profile everywhere outside the cylinder, plus a small kick to start the shedding
            x, y = pts[:, 0], pts[:, 1]; f = 1-solid(pts); kick = .2*np.exp(-((x-.35)**2+(y-.2)**2)/.05**2)*np.sin(np.pi*y/L[1])
            return np.stack([1+0*x, f*CY.inflow(y), f*kick])
        hist = []; ref = dg.Ref(p); w2 = np.outer(ref.w, ref.w)
        def monitor(t, lev, idx, C, mesh):                               # force on the cylinder = integral of (chi/eta) m ; pressure = c^2 (r - 1)
            m = dg.napply(C[:, 1:3], [ref.B]*2); vol = mesh.h.prod(1); f = ((mesh.chi_np[:, 0]*w2[None])[:, None]*m).sum((2, 3)); F = (f*vol[:, None]).sum(0)/a.eta
            pr = c*c*(dg.evaluate(ref, 2, lev, idx, C[:, :1], [CY.FRONT, CY.BACK], R, L)[0]-1)
            hist.append((t, 2*F[0]/(CY.UMEAN**2*CY.DIAMETER), 2*F[1]/(CY.UMEAN**2*CY.DIAMETER), pr[0]-pr[1], len(lev)))
        sv = S.weakly_compressible(2, p, nu, c, eta=a.eta, periodic=False, lmax=lmax, lmin=0, tol=tol, buffer=a.buffer, regrid_every=a.regrid_every, cfl=a.cfl, scale=[1., CY.UMAX, CY.UMAX],
                                   roots=CY.ROOTS, lengths=CY.LENGTHS, bc=bc, mask=mask, keep_fine=keep_fine, monitor=monitor)
        outputs = list(np.arange(1, int(round(a.end/.5))+1)*.5)
        try: saved, info = sv.run(q0, outputs, log=key)
        except Exception as e:
            result['rows'].append(dict(key=key, status='failed', error=repr(e)[:300])); save(out/'result.json', result); print(key, 'FAILED', repr(e)[:200], flush=True); continue
        h = np.asarray(hist); stats = CY.cycle_statistics(h[:, 0], h[:, 1], h[:, 2], h[:, 3], a.window); lev, idx, C = saved[outputs[-1]]
        rec = dict(key=key, status='ok', degree=p, tol=tol, lmax=lmax, mach=mach, sound_speed=c, eta=a.eta, smoothing=delta, inset=a.inset, cfl=a.cfl, regrid_every=a.regrid_every, finest_leaf=hf, end_time=a.end, statistics=stats,
                   errors={k: (abs(stats[k]-v)/abs(v) if k in stats else None) for k, v in CY.REFERENCE.items()}, final_leaves=len(lev), levels={str(q): int(v) for q, v in enumerate(np.bincount(lev)) if v}, **info)
        np.savez_compressed(out/f'{key}_history.npz', t=h[:, 0], cd=h[:, 1], cl=h[:, 2], dp=h[:, 3], leaves=h[:, 4]); rec['history'] = f'{key}_history.npz'
        if a.fields and n_item < a.fields:
            n = 2**lmax; r = dg.to_grid(sv.ref, 2, lev, idx, C, n, 0, R); u = dg.to_grid(sv.ref, 2, lev, idx, C, n, 1, R)/r; v = dg.to_grid(sv.ref, 2, lev, idx, C, n, 2, R)/r
            dx = L/np.asarray(u.shape); wz = np.gradient(v, dx[0], axis=0)-np.gradient(u, dx[1], axis=1); st = max(1, n//32)
            np.savez_compressed(out/f'{key}_field.npz', u=u[::st, ::st].astype(np.float32), v=v[::st, ::st].astype(np.float32), vorticity=wz[::st, ::st].astype(np.float32), lev=lev.astype(np.int8), idx=idx.astype(np.int32), t=outputs[-1]); rec['field'] = f'{key}_field.npz'
        result['rows'].append(rec); save(out/'result.json', result)
        print(key, 'stats', {k: round(v, 4) for k, v in stats.items()}, 'errors %', {k: (None if v is None else round(100*v, 2)) for k, v in rec['errors'].items()}, 'leaves', round(info['mean_leaves']), 'unknowns', round(info['mean_unknowns']), 'wall', round(info['wall_seconds'], 1), 'steps', info['steps'], flush=True)
    result.update(status='complete', elapsed_seconds=time.perf_counter()-start); save(out/'result.json', result)


if __name__ == '__main__':
    main()
