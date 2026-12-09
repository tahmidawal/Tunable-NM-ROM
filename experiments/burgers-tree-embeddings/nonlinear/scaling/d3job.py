"""3D Burgers (dev3B pulse, nu = 0.002): cost against the deepest allowed level for the trained octree (k = 16) and the polynomial octree,
run with the unchanged nonlinear/d3/run3.py (one process per method, one after the other on the job's GPU).

  python nonlinear/scaling/d3job.py --out DIR

Decoder setting = the best development setting of nonlinear/d3/SUMMARY.md (nq=12, dlo=3, dhi=3, tol_up=3e-3, tol_split=0.1, tol_fit=1e-2,
tol_merge=3e-3, cdec=0.02), with lmax = 4, 5, 6; a second ladder lets decoder leaves go one level deeper per step (dhi = min(lmax-1, 5)),
the deepest the decoder's leaf-size range (widths 1/4 .. 1/32) allows. Polynomial octree: degree 3, tol 1e-2, lmax = 4..7.
"""
import sys, os, subprocess, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); D3 = f'{os.path.dirname(HERE)}/d3'
BASE = 'nq=12,dlo=3,tol_up=0.003,tol_split=0.1,tol_fit=0.01,tol_merge=0.003,cdec=0.02'
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cases', default='dev3B'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cfg_fixed = [f'{BASE},dhi=3,lmax={L}' for L in (4, 5, 6)]
    cfg_deep = [f'{BASE},dhi={min(L-1, 5)},lmax={L}' for L in (5, 6)]
    jobs = [['--tag', 'd3_poly', '--kind', 'decoder', '--poly', ';'.join(f'3:1e-2:{L}' for L in (4, 5, 6, 7))],
            ['--tag', 'd3_dec', '--kind', 'decoder', '--configs', ';'.join(cfg_fixed+cfg_deep)]]
    for j in jobs:
        cmd = [sys.executable, f'{D3}/run3.py', '--out', a.out, '--cases', a.cases, '--repeats', '3']+j
        print(' '.join(cmd), flush=True); subprocess.run(cmd, check=False, cwd=D3)
