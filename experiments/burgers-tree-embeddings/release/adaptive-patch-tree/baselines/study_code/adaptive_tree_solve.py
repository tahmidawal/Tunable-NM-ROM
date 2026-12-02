"""B11: the adaptive stacked patch tree as a real time-stepping solver on benchmark v1 development cases.

No reference enters a solve; references are used only afterwards, for scoring on a uniform 1024^2 grid.
Each run is one (case, shapes, tolerance, max level, time step, adapt on/off) combination.
"""
import argparse, time, itertools
from common import *
import adaptive_tree as AT, patch_tree as PT, bench_cases as B, bench_score as SC
from neural.named_references import initial
from patch_tree_offline import locate


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--nu', type=float, default=.001)
    ap.add_argument('--cases', default='devB,devC,devD'); ap.add_argument('--shapes', default='poly21')
    ap.add_argument('--tols', default='1e-2'); ap.add_argument('--lmax', default='6'); ap.add_argument('--dts', default='1.25e-3')
    ap.add_argument('--adapt', default='1'); ap.add_argument('--regrid-every', type=int, default=4); ap.add_argument('--max-cells', type=int, default=700)
    ap.add_argument('--max-seconds', type=float, default=5000.); ap.add_argument('--newton', default='2'); ap.add_argument('--chord', type=int, default=1); ap.add_argument('--plan', default=''); ap.add_argument('--repeats', type=int, default=1); ap.add_argument('--reproject', type=int, default=0); ap.add_argument('--sensor', default='amplitude'); ap.add_argument('--buffer', type=int, default=1); ap.add_argument('--gl', default='3'); ap.add_argument('--grid', type=int, default=1024); a = ap.parse_args()
    start = time.perf_counter(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    refs = locate('b10refs2d'); src = json.loads((refs/'result.json').read_text())
    learned = np.load(locate('b10patch')/'learned_shapes.npz')['V']
    result = dict(meta=preflight(), status='running', version=B.VERSION, nu=a.nu, source_result_sha256=digest(refs/'result.json'),
                  solver='Galerkin, theta=0.5, Newton with a Jacobian frozen between regrids (chord), leaf-only quadrature; refinement from the solution sensor only',
                  scoring=f'uniform {a.grid}^2 grid, relative L2 against the benchmark reference', test_cohort_read=False, rows=[])
    save(out/'result.json', result)
    x = (np.arange(a.grid)+.5)/a.grid; outputs = [.05, .1, .15, .2, .25]
    combos = list(itertools.product(a.cases.split(','), a.shapes.split(','), [float(t) for t in a.tols.split(',')],
                                    [int(l) for l in a.lmax.split(',')], [float(d) for d in a.dts.split(',')], [bool(int(v)) for v in a.adapt.split(',')],
                                    [int(v) for v in a.newton.split(',')], [int(v) for v in a.gl.split(',')]))
    if a.plan:                                   # explicit list: shapes:tol:lmax:dt:adapt:newton:gl;... applied to every case
        combos = []
        for case in a.cases.split(','):
            for item in a.plan.split(';'):
                f = item.split(':'); sh, tol, lm, dt, ad, nw, gl = f[:7]
                combos.append((case, sh, float(tol), int(lm), float(dt), bool(int(ad)), int(nw), int(gl), int(f[7]) if len(f) > 7 else None))
    combos = [q if len(q) == 9 else q+(None,) for q in combos]
    for case, shapes, tol, lmax, dt, adapt, newton, gl, regrid in combos:
        row = next(r for r in src['rows'] if r['cohort'] == 'dev' and abs(r['nu']-a.nu) < 1e-12 and case in r['case'])
        key = f"{row['case']}_{shapes}_tol{tol:g}_L{lmax}_dt{dt:g}_{'adapt' if adapt else 'fixed'}_g{gl}_r{a.regrid_every if regrid is None else regrid}{'_reproject' if a.reproject else ''}_{a.sensor}_b{a.buffer}"
        if time.perf_counter()-start > a.max_seconds:
            result['rows'].append(dict(key=key, status='skipped: time budget')); save(out/'result.json', result); continue
        assert digest(refs/row['file']) == row['sha256']; b = np.load(refs/row['file'])['coefficients']; Sx = SC.sines(x, b.shape[-1])
        V = PT.poly_shapes(int(shapes[4:])) if shapes.startswith('poly') else learned[:, :, :int(shapes[7:])]
        u0 = lambda xy: initial(xy, row['definition'])
        AT.configure(8, gl)
        try:
            cold = None
            for attempt in range(a.repeats):                       # the last repeat reuses compiled kernels: the warm time
                saved, info = AT.solve(u0, V, a.nu, tol, lmax, dt, outputs, regrid_every=a.regrid_every if regrid is None else regrid, adapt=adapt, max_cells=a.max_cells, log=key if attempt == 0 else None, newton=newton, chord=bool(a.chord), reproject=bool(a.reproject), sensor=a.sensor, buffer=a.buffer)
                if attempt == 0: cold = info['wall_seconds']
            info['cold_wall_seconds'] = cold; info['repeats'] = a.repeats
        except Exception as e:
            result['rows'].append(dict(key=key, status='failed', error=repr(e)[:300])); save(out/'result.json', result); print(key, 'FAILED', repr(e)[:200], flush=True); continue
        errs = []; trees = {}
        for k, t in enumerate([0.]+outputs):
            cells, c = saved[t]; g = AT.uniform_grid(cells, V, c, a.grid); ref = Sx@b[k]@Sx.T
            errs.append(float(np.sqrt(((g-ref)**2).mean())/SC.reference_norm(b[k])))
            lv = {}
            for d, _, _ in cells: lv[d] = lv.get(d, 0)+1
            trees[f'{t:g}'] = dict(cells=len(cells), unknowns=len(cells)*V.shape[-1], levels={str(q): v for q, v in sorted(lv.items())})
        rec = dict(key=key, status='ok', case=row['case'], shapes=shapes, tol=tol, lmax=lmax, dt=dt, adapt=adapt, gauss_per_panel=gl, regrid_every=a.regrid_every if regrid is None else regrid, reproject=bool(a.reproject), sensor=a.sensor, buffer=a.buffer, trees=trees,
                   final_tree=[list(map(int, q)) for q in saved[outputs[-1]][0]], **info)
        rec.update(SC.summarize(errs, row['allowance'])); result['rows'].append(rec); save(out/'result.json', result)
        print(key, 'worst', rec['worst_evolved'], 'mean_unknowns', rec['mean_unknowns'], 'wall', round(rec['wall_seconds'], 1), 'cold', round(rec['cold_wall_seconds'], 1), 'regrid', round(rec['regrid_seconds'], 1), 'factor', round(rec['factor_seconds'], 1), flush=True)
    result.update(status='complete', elapsed_seconds=time.perf_counter()-start); save(out/'result.json', result)


if __name__ == '__main__':
    main()
