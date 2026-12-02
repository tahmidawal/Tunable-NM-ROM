"""Run the Basilisk adaptive and uniform finite-volume baselines through the Burgers benchmark (CPU).

  python scripts/run_basilisk.py --out results/basilisk2d --bin baselines/basilisk/bin --ref-json refs/burgers2d/result.json --dim 2

Build the binaries first (baselines/basilisk/README.md).

Each run is one serial process. Solver seconds exclude writing the leaf files. Scores use bench_score.
"""
import argparse, json, subprocess, time, platform, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import score as S

def args2d(defn):
    out = [defn['background'], len(defn['gaussians'])]
    for g in defn['gaussians']:
        out += [g['amplitude'], g['center'][0], g['center'][1], 0., g['sigma_t'], g['sigma_n'], g['angle_degrees']]
    return out

def args3d(defn):
    out = [defn['background'], len(defn['gaussians'])]
    for g in defn['gaussians']:
        out += [g['amplitude'], *g['center'], *g['sigma']]
    return out

def run(cfg):
    d = cfg['dim']; work = Path(cfg['work']); work.mkdir(parents=True, exist_ok=True)
    cmd = [cfg['bin'], repr(cfg['nu']), str(cfg['maxlevel']), str(cfg['minlevel']), repr(cfg['tol']), str(int(cfg['uniform'])), str(work)]
    cmd += [repr(float(x)) if not isinstance(x, int) else str(x) for x in (args2d if d == 2 else args3d)(cfg['definition'])]
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg['timeout'])
    except subprocess.TimeoutExpired:
        return dict(cfg_key=cfg['key'], status='timeout', wall=time.perf_counter()-t)
    if p.returncode or not (work/'stats.txt').exists():
        return dict(cfg_key=cfg['key'], status='failed', stderr=p.stderr[-400:])
    stats = dict(l.split() for l in (work/'stats.txt').read_text().splitlines())
    b, row = S.load_reference(cfg['ref_json'], cfg['label']); errs = []; cells = []
    for k in range(6):
        a = np.fromfile(work/f'leaves_{k}.bin').reshape(-1, d+2)
        errs.append(S.score_cells(b[k], a[:, :d], a[:, d], a[:, d+1])); cells.append(len(a))
        (work/f'leaves_{k}.bin').unlink()
    out = dict(cfg_key=cfg['key'], status='ok', solver_seconds=float(stats['solver_seconds']), steps=int(stats['steps']),
               mean_cells=float(stats['mean_cells']), max_cells=int(stats['max_cells']), cells_at_outputs=cells)
    out.update(S.summarize(errs, row['allowance'])); return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--bin', required=True)
    ap.add_argument('--ref-json', required=True, nargs='+'); ap.add_argument('--dim', type=int, default=2)
    ap.add_argument('--nus', default='0.001'); ap.add_argument('--levels', default='8,9,10,11'); ap.add_argument('--tols', default='1e-3,3e-4')
    ap.add_argument('--uniform-levels', default='7,8,9,10'); ap.add_argument('--minlevel', type=int, default=4)
    ap.add_argument('--timeout', type=float, default=1800.); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cases', default=''); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); cfgs = []
    for rj in a.ref_json:
        src = json.loads(Path(rj).read_text())
        for row in src['rows']:
            if row.get('cohort', 'dev') != 'dev' or not any(abs(row['nu']-float(n)) < 1e-12 for n in a.nus.split(',')): continue
            if a.cases and not any(c in row['case'] for c in a.cases.split(',')): continue
            base = dict(dim=a.dim, bin=str(Path(a.bin)/f'burgers{a.dim}d'), nu=row['nu'], definition=row['definition'], label=row['label'],
                        case=row['case'], ref_json=rj, minlevel=a.minlevel, timeout=a.timeout)
            for L in [int(x) for x in a.levels.split(',') if x]:
                for tol in [float(x) for x in a.tols.split(',')]:
                    cfgs.append(dict(base, maxlevel=L, tol=tol, uniform=False, key=f"{row['label']}_amr_L{L}_tol{tol:g}"))
            for L in [int(x) for x in a.uniform_levels.split(',') if x]:
                cfgs.append(dict(base, maxlevel=L, tol=0., uniform=True, key=f"{row['label']}_uniform_L{L}"))
    for c in cfgs: c['work'] = str(out/'work'/c['key'])
    result = dict(status='running', host=platform.node(), machine=platform.machine(), cpu_count=os.cpu_count(), workers=a.workers,
                  solver='Basilisk conservation.h (central-upwind, minmod) + implicit diffusion.h, wavelet adaptation on u',
                  scoring='volume-weighted cell-centre error against the benchmark reference', rows=[])
    with ThreadPoolExecutor(a.workers) as ex:
        for cfg, res in zip(cfgs, ex.map(run, cfgs)):
            res.update({k: cfg[k] for k in ('case', 'label', 'nu', 'maxlevel', 'tol', 'uniform', 'dim')})
            result['rows'].append(res); (out/'result.json').write_text(json.dumps(result, indent=1))
            print(cfg['key'], res.get('status'), res.get('worst_evolved'), res.get('mean_cells'), res.get('solver_seconds'), flush=True)
    result['status'] = 'complete'; (out/'result.json').write_text(json.dumps(result, indent=1))

if __name__ == '__main__':
    main()
