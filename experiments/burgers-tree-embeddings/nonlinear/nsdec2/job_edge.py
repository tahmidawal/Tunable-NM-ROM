"""Resolve the thin-case threshold bracket with measured solves and field checks.

This parent never initializes JAX. Sequential child drivers own the GPU and
retain their usual complete provenance, timing arrays and contention checks.
The pilot selects no final wall-time claim across jobs.
"""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--model',default='h9q8r25w128')
    ap.add_argument('--tols',default='0.00275,0.0025,0.00225')
    a=ap.parse_args()
    here=Path(__file__).resolve().parent
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    assert Path(sys.executable).is_absolute()
    subprocess.run([sys.executable,str(here/'job_solve.py'),'--out',str(out),
        '--cases','nsB_thin','--modes','dec','--model',a.model,'--grids','256',
        '--lmax','6','--base-p','0','--leaf-policy','economical',
        '--sensor-mode','euler','--dt-factor','1','--tols',a.tols,
        '--repeats','2','--released','3:0.003:7'],check=True)
    settings=';'.join(f'nsB_thin:{tol}:dec' for tol in a.tols.split(','))
    subprocess.run([sys.executable,str(here/'job_accuracy.py'),'--out',str(out),
        '--model',a.model,'--grid','256','--lmax','6','--base-p','0',
        '--leaf-policy','economical','--sensor-mode','euler',
        '--factors','1,0.5','--settings',settings],check=True)


if __name__=='__main__':main()
