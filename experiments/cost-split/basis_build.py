"""Post-data A6. Time only construction of the cached Burgers decoder."""
import gc
import json
import os
from pathlib import Path
import subprocess
import time

import jax
import numpy as np

from burgers import Panel
from measure import PLAN, burn, direct, ready, write

ROOT = Path(__file__).resolve().parent


def score_rows(rows, L, d, side):
    """Gather score nodes without transferring or duplicating the large table."""
    assert L % side == 0
    axis = np.arange(1,side)*(L//side)-1
    idx = np.ravel_multi_index(np.meshgrid(*([axis]*d),indexing='ij'),(L-1,)*d).ravel()
    samples = []
    offset = 0
    for block in rows:
        a,b = np.searchsorted(idx,[offset,offset+len(block)])
        if b>a:
            samples.append(np.asarray(block[idx[a:b]-offset]))
        offset += len(block)
    assert offset==(L-1)**d
    return np.concatenate(samples)


def verify(panel,L,rows,raw,refs,out):
    d,n,r = panel.d,panel.cfg['score'],panel.cfg['width']
    assert all(x.dtype==np.float64 and x.shape[1]==r for x in rows)
    assert sum(x.nbytes for x in rows)==(L-1)**d*r*8
    sampled = score_rows(rows,L,d,n)
    diff = np.linalg.norm(sampled-panel.audit_rows)/np.linalg.norm(panel.audit_rows)
    controls = []
    gaps = [float(diff)]
    for i,ref in enumerate(refs):
        call = next(x for x in raw['runs'] if x['part']=='total' and x['rep']==0 and x['case']==i)
        with np.load(out/call['archive']) as z:
            w,y = z['w'],z['sample']
        pred = np.pad((w@sampled.T).reshape((len(w),)+(n-1,)*d),[(0,0)]+[(1,1)]*d)
        errors = direct(pred,ref,0.)
        gaps.extend([float(direct(pred,y,0.).max()),float(np.abs(errors-call['errors']).max())])
        shifted = pred.copy()
        shifted[1:] = np.roll(pred[1:],1,axis=0)
        controls.append([float(np.max(abs(s[1:]-errors[1:]))) for s in
                         [direct(pred,refs[(i+1)%len(refs)],0.),direct(shifted,ref,0.)]])
    assert np.max(gaps)<PLAN['audit'] and np.min(controls)>PLAN['negative']
    return dict(relative_basis=float(diff),worst=max(gaps),controls=controls)


def measure(tag):
    cfg = PLAN['panels'][tag]
    out = ROOT/'runs'/(tag+'_1')/'archive/output'
    data = json.loads((out/'result.json').read_text())
    assert data['panel']==tag and data['plan']==PLAN
    raw = {x['side']:x for x in data['rows'] if x['method']=='Model' and x['accepted']}
    with np.load(out/'references.npz') as z:
        refs = [z[str(i)] for i in range(PLAN['cases'])]
    panel = Panel(tag,cfg)
    metrics = []
    for L in cfg['sizes']:
        jax.clear_caches()
        gc.collect()
        warm = ready(panel.build_rows(L))
        verify(panel,L,warm,raw[L],refs,out)
        del warm
        times,checks = [],[]
        for rep in range(PLAN['reps']):
            gc.collect()
            burn(PLAN['burn'])
            start = time.perf_counter()
            blocks = ready(panel.build_rows(L))
            elapsed = time.perf_counter()-start
            times.append(elapsed)
            checks.append(verify(panel,L,blocks,raw[L],refs,out))
            size = sum(x.nbytes for x in blocks)
            del blocks
            print('verified build',tag,L,rep,elapsed,size,flush=True)
        metrics.append(dict(side=L,bytes=size,seconds=times,checks=checks))
    return dict(config=cfg,simulation=data['job'],rows=metrics)


def main():
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    assert jax.config.jax_default_matmul_precision=='highest'
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    result = dict(job=os.environ['SLURM_JOB_ID'],commit=os.environ['SOURCE_COMMIT'],gpu=gpu,
                  jax_backend=jax.default_backend(),dtype='float64',precision='highest',
                  version=jax.__version__,burn=PLAN['burn'],reps=PLAN['reps'],panels={})
    for tag in ('b2','b3'):
        result['panels'][tag] = measure(tag)
        jax.clear_caches()
        gc.collect()
    write(ROOT/'checks/basis.json',result)
    print('BASIS CHECKED',flush=True)


if __name__ == '__main__':
    main()
