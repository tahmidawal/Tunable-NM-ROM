"""Run the Basilisk incompressible quadtree baseline through the Navier-Stokes benchmark (CPU, one core per run).

  python scripts/run_basilisk_ns.py --out results/basilisk_ns --bin baselines/basilisk/bin/shear --ref-json refs/ns/result.json

Solver seconds exclude writing the leaf files. Score: volume-weighted relative L2 error of the velocity
at cell centres against the spectral reference (evaluated exactly at those points by FFT upsampling).
"""
import argparse, json, subprocess, time, platform, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np


def wavenumbers(N):
    k = 2*np.pi*np.fft.fftfreq(N, 1./N); return k[:, None], 2*np.pi*np.fft.rfftfreq(N, 1./N)[None, :]


def velocity_nodes(w, K, n):
    """(u, v) on the n^2 node grid j/n from rfft2 vorticity coefficients of a K grid (numpy only)."""
    kx, ky = wavenumbers(K); k2 = kx**2+ky**2; psi = w*np.where(k2 > 0, 1./np.where(k2 > 0, k2, 1.), 0.)
    def up(f):
        f = f.copy(); f[K//2] = 0.; f[:, K//2] = 0.; g = np.zeros((n, n//2+1), dtype=complex); h = K//2; g[:h, :h+1] = f[:h]; g[n-h:, :h+1] = f[K-h:]
        return np.fft.irfft2(g, (n, n))*(n/K)**2
    return up(1j*ky*psi), up(-1j*kx*psi)


def run(cfg):
    work = Path(cfg['work']); work.mkdir(parents=True, exist_ok=True); c = cfg['definition']
    cmd = [cfg['bin'], repr(c['nu']), repr(c['rho']), repr(c['delta']), str(cfg['maxlevel']), str(cfg['minlevel']), repr(cfg['tol']), str(int(cfg['uniform'])), str(work)]
    t = time.perf_counter()
    try: p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg['timeout'])
    except subprocess.TimeoutExpired: return dict(cfg_key=cfg['key'], status='timeout', wall=time.perf_counter()-t)
    if p.returncode or not (work/'stats.txt').exists(): return dict(cfg_key=cfg['key'], status='failed', stderr=p.stderr[-400:])
    stats = dict(l.split() for l in (work/'stats.txt').read_text().splitlines()); z = np.load(cfg['ref_file']); K = int(z['store']); n = 2**(cfg['maxlevel']+1); errs = []; cells = []
    for k in range(5):
        a = np.fromfile(work/f'leaves_{k}.bin').reshape(-1, 5); u, v = velocity_nodes(z['vorticity_hat'][k], K, max(n, K))
        m = max(n, K); i = np.rint(a[:, 0]*m).astype(int) % m; j = np.rint(a[:, 1]*m).astype(int) % m; assert np.abs(a[:, 0]*m-np.rint(a[:, 0]*m)).max() < 1e-6
        vol = a[:, 2]**2; errs.append(float(np.sqrt((vol*((a[:, 3]-u[i, j])**2+(a[:, 4]-v[i, j])**2)).sum())/cfg['norm'][k])); cells.append(len(a)); (work/f'leaves_{k}.bin').unlink()
    return dict(cfg_key=cfg['key'], status='ok', solver_seconds=float(stats['solver_seconds']), steps=int(stats['steps']), mean_cells=float(stats['mean_cells']),
                max_cells=int(stats['max_cells']), cells_at_outputs=cells, errors=errs, worst_evolved=max(errs[1:]), allowance=cfg['allowance'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--bin', required=True); ap.add_argument('--ref-json', required=True)
    ap.add_argument('--levels', default='7,8,9,10'); ap.add_argument('--tols', default='3e-2,1e-2,3e-3,1e-3'); ap.add_argument('--uniform-levels', default='6,7,8,9')
    ap.add_argument('--minlevel', type=int, default=4); ap.add_argument('--timeout', type=float, default=3600.); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); cfgs = []; src = json.loads(Path(a.ref_json).read_text())
    for row in src['rows']:
        base = dict(bin=a.bin, definition=row['definition'], case=row['case'], ref_file=str(Path(a.ref_json).parent/row['file']), norm=row['velocity_norm'], allowance=row['allowance'], minlevel=a.minlevel, timeout=a.timeout)
        for L in [int(x) for x in a.levels.split(',') if x]:
            for tol in [float(x) for x in a.tols.split(',')]: cfgs.append(dict(base, maxlevel=L, tol=tol, uniform=False, key=f"{row['case']}_amr_L{L}_tol{tol:g}"))
        for L in [int(x) for x in a.uniform_levels.split(',') if x]: cfgs.append(dict(base, maxlevel=L, tol=0., uniform=True, key=f"{row['case']}_uniform_L{L}"))
    for c in cfgs: c['work'] = str(out/'work'/c['key'])
    result = dict(status='running', host=platform.node(), machine=platform.machine(), cpu_count=os.cpu_count(), workers=a.workers,
                  solver='Basilisk navier-stokes/centered.h (second-order projection), periodic quadtree, wavelet adaptation on the velocity',
                  scoring='volume-weighted cell-centre relative L2 error of the velocity against the spectral reference', rows=[])
    with ThreadPoolExecutor(a.workers) as ex:
        for cfg, res in zip(cfgs, ex.map(run, cfgs)):
            res.update({k: cfg[k] for k in ('case', 'maxlevel', 'tol', 'uniform')}); result['rows'].append(res); (out/'result.json').write_text(json.dumps(result, indent=1))
            print(cfg['key'], res.get('status'), res.get('worst_evolved'), res.get('mean_cells'), res.get('solver_seconds'), flush=True)
    result['status'] = 'complete'; (out/'result.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
