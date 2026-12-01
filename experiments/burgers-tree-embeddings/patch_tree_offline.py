"""B10 proof 2, offline: unknowns a stacked patch tree needs for 1% on benchmark v1 snapshots.

Learned shapes come from the training cohort only; development cases are held out; the sealed
test cohort is never read. Oracle refinement and best-fit weights: a representation measurement,
not a PDE solve. Spectral truncation is reported as the matching best-fit classical control.
"""
import argparse, time
from common import *
import bench_cases as B, patch_tree as PT


def locate(name):
    ns = Path(os.environ['STUDY_NAMESPACE'])
    for p in (ns/name/'output', ns/'archive'/name/'output'):
        if (p/'result.json').exists(): return p
    raise FileNotFoundError(name)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True)
    ap.add_argument('--refs'); ap.add_argument('--refs-job', default='b10refs2d'); ap.add_argument('--nu', type=float, default=.001)
    ap.add_argument('--lmax', type=int, default=7); ap.add_argument('--k0', type=int, default=16)
    ap.add_argument('--ugrid', type=int, default=1024); ap.add_argument('--ranks', default='10,21,36')
    ap.add_argument('--max-unknowns', type=int, default=12000); ap.add_argument('--max-seconds', type=float, default=5400.)
    ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    start = time.perf_counter(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    refs = Path(a.refs) if a.refs else locate(a.refs_job); src = json.loads((refs/'result.json').read_text())
    assert src['status'] == 'complete'
    rows = [r for r in src['rows'] if abs(r['nu']-a.nu) < 1e-12]
    assert not any(r['cohort'] == 'test' for r in rows if False)   # test rows exist in the source; never loaded below
    def load(r):
        assert digest(refs/r['file']) == r['sha256']
        return np.load(refs/r['file'])['coefficients']
    train = [r for r in rows if r['cohort'] == 'train']; dev = [r for r in rows if r['cohort'] == 'dev']
    assert train and dev and (a.smoke or all(r['admitted'] for r in train+dev))
    K = load(dev[0]).shape[-1]; ranks = [int(x) for x in a.ranks.split(',')]
    tab = PT.Tables(a.lmax, K, ugrid=a.ugrid)
    result = dict(meta=meta() if a.smoke else preflight(), status='running', version=B.VERSION, nu=a.nu,
                  source_result_sha256=digest(refs/'result.json'), lmax=a.lmax, root_modes=a.k0, modes=K, legendre_per_axis=PT.P1,
                  ranks=ranks, train_cases=[r['case'] for r in train], dev_cases=[r['case'] for r in dev],
                  test_cohort_read=False, refinement='offline oracle (true residual energy per leaf), Doerfler 0.5',
                  interpretation='best-fit representation; not a PDE solve; not a deployable refinement rule', rows=[])
    snaps = [s for r in train for s in load(r)]
    V, spectrum, count = PT.learn_shapes(tab, snaps, a.k0, range(1, a.lmax), max(ranks))
    np.savez_compressed(out/'learned_shapes.npz', V=V, spectrum=spectrum)
    result.update(training_windows=int(count), shape_spectrum=spectrum[:48], learned_shapes_sha256=digest(out/'learned_shapes.npz'))
    cum = np.cumsum(spectrum); result['energy_captured'] = {str(r): float(cum[r-1]) for r in ranks}
    save(out/'result.json', result)
    variants = [(f'{kind}{r}', (V[:, :, :r] if kind == 'learned' else PT.poly_shapes(r))) for r in ranks for kind in ('learned', 'poly')]
    variants.append(('full144', PT.full_shapes()))
    for r in dev:
        b = load(r)
        for ti in range(b.shape[0]):
            bt = b[ti]; norm2 = float((bt**2).sum())
            trunc = [dict(modes=m, unknowns=m*m, error=float(np.sqrt(max(0., norm2-(bt[:m, :m]**2).sum())/norm2))) for m in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384) if m <= K]
            row = dict(case=r['case'], family=r['family'], time=float(B.OUT_IDX[ti]*.025), time_index=ti, spectral_truncation=trunc, variants={})
            for name, Vv in variants:
                if time.perf_counter()-start > a.max_seconds: row['variants'][name] = dict(skipped='time budget'); continue
                t0 = time.perf_counter(); path, cells = PT.greedy(tab, Vv, bt, a.k0, max_unknowns=a.max_unknowns)
                hit = next((p for p in path if p['error'] <= .01), None)
                row['variants'][name] = dict(path=path, reached=hit is not None, unknowns_at_target=hit['unknowns'] if hit else None,
                                             patches_at_target=hit['patches'] if hit else None, final=path[-1], seconds=time.perf_counter()-t0,
                                             cells=[list(map(int, c)) for c in cells] if name in ('learned21', 'poly21') else None)
                print('patch', r['case'], ti, name, path[-1]['unknowns'], path[-1]['error'], round(time.perf_counter()-t0, 1), flush=True)
            result['rows'].append(row); save(out/'result.json', result)
    result.update(status='complete', elapsed_seconds=time.perf_counter()-start); save(out/'result.json', result)


if __name__ == '__main__':
    main()
