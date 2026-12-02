"""Generate every reference used by the results in one go (one GPU, roughly 15-30 minutes, ~40 GB of GPU memory for 3D).

  python scripts/make_all_references.py --out refs

Writes refs/burgers2d (viscosity 0.001), refs/burgers2d_hard (0.00025), refs/burgers3d (0.002) and refs/ns.
"""
import sys, argparse, subprocess
from pathlib import Path

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--skip', default=''); a = ap.parse_args()
    here = Path(__file__).resolve().parent; out = Path(a.out); py = sys.executable
    jobs = dict(burgers2d=[py, str(here/'make_references.py'), '--out', str(out/'burgers2d'), '--dim', '2'],
                burgers2d_hard=[py, str(here/'make_references.py'), '--out', str(out/'burgers2d_hard'), '--dim', '2', '--nu', '0.00025', '--n', '2048', '--keep', '1024', '--ladder', '32,64,128,256,512'],
                burgers3d=[py, str(here/'make_references.py'), '--out', str(out/'burgers3d'), '--dim', '3'],
                ns=[py, str(here/'make_ns_reference.py'), '--out', str(out/'ns')])
    for name, cmd in jobs.items():
        if name in a.skip.split(','): continue
        print('==', name, flush=True); subprocess.run(cmd, check=True)
