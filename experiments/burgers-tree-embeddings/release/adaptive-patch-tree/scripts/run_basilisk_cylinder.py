"""Run the Basilisk embedded-boundary baseline on the cylinder benchmark (CPU, one core per run).

  python scripts/run_basilisk_cylinder.py --out results/basilisk_cylinder --bin baselines/basilisk/bin/cylinder
"""
import sys, argparse, json, subprocess, time, platform, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from bench import cylinder_case as CY


def run(cfg):
    work = Path(cfg['work']); work.mkdir(parents=True, exist_ok=True)
    cmd = [cfg['bin'], repr(cfg['nu']), str(cfg['maxlevel']), '4', repr(cfg['tol']), repr(cfg['end']), str(work)]
    try: subprocess.run(cmd, capture_output=True, text=True, timeout=cfg['timeout'])
    except subprocess.TimeoutExpired: return dict(key=cfg['key'], status='timeout')
    if not (work/'stats.txt').exists(): return dict(key=cfg['key'], status='failed')
    st = dict(l.split() for l in (work/'stats.txt').read_text().splitlines()); h = np.loadtxt(work/'forces.txt')
    stats = CY.cycle_statistics(h[:, 0], h[:, 1], h[:, 2], h[:, 3], cfg['window']); np.savez_compressed(Path(cfg['out'])/f"{cfg['key']}_history.npz", t=h[:, 0], cd=h[:, 1], cl=h[:, 2], dp=h[:, 3]); (work/'forces.txt').unlink()
    return dict(key=cfg['key'], status='ok', maxlevel=cfg['maxlevel'], tol=cfg['tol'], finest_cell=2.2/2**cfg['maxlevel'], end_time=cfg['end'], solver_seconds=float(st['solver_seconds']), steps=int(st['steps']), mean_cells=float(st['mean_cells']),
                statistics=stats, errors={k: (abs(stats[k]-v)/abs(v) if k in stats else None) for k, v in CY.REFERENCE.items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--bin', required=True); ap.add_argument('--levels', default='8,9,10,11'); ap.add_argument('--tols', default='1e-2,3e-3')
    ap.add_argument('--end', type=float, default=8.); ap.add_argument('--window', type=float, default=2.); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--timeout', type=float, default=7200.); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfgs = [dict(bin=a.bin, nu=CY.UMEAN*CY.DIAMETER/100., maxlevel=L, tol=t, end=a.end, window=a.window, timeout=a.timeout, out=str(out), key=f'cylinder_L{L}_tol{t:g}', work=str(out/'work'/f'cylinder_L{L}_tol{t:g}'))
            for L in map(int, a.levels.split(',')) for t in map(float, a.tols.split(','))]
    result = dict(status='running', host=platform.node(), machine=platform.machine(), cpu_count=os.cpu_count(), workers=a.workers, reference=CY.REFERENCE,
                  solver='Basilisk navier-stokes/centered.h with embedded boundaries (embed.h), adaptive quadtree, incompressible', rows=[])
    with ThreadPoolExecutor(a.workers) as ex:
        for cfg, res in zip(cfgs, ex.map(run, cfgs)):
            result['rows'].append(res); (out/'result.json').write_text(json.dumps(result, indent=1))
            print(cfg['key'], res.get('status'), res.get('statistics'), res.get('solver_seconds'), res.get('mean_cells'), flush=True)
    result['status'] = 'complete'; (out/'result.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
