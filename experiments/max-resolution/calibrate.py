"""A5. Reproduce the implementation contrast with paired clocks on one H200."""
import os
import subprocess
import hashlib
import jax
import numpy as np
from sym import Sym,config,PLAN,A4,clock,OUT


def setup():
    c=config("easy",PLAN)
    c.update(hours=1,sizes=c['sizes'][:-1],calibration=True,models={'Model':[[32,96,10]]})
    return c


def main():
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    assert jax.config.jax_default_matmul_precision=='highest'
    print('x64=True precision=highest',flush=True)
    job=os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_NAME'].startswith('mr_cal_')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    assert 'H200' in gpu and len(jax.devices())==1
    OUT.mkdir()
    cfg=setup()
    result=dict(panel='cal',plan=PLAN,config=cfg,overlay=A4,commit=os.environ['SOURCE_COMMIT'],job=job,
                gpu=gpu,jax_backend=jax.default_backend(),version=jax.__version__,
                precision='highest',dtype='float64',rows=[],skips=[],setups=[])
    run=Sym('easy',cfg,result,clock()+3400)
    p=run.panel('Model',cfg['models']['Model'][0])
    run.references(p)
    for i,n in enumerate(cfg['sizes']):
        modes=['direct','legacy'][::1 if i%2==0 else -1]
        pair=[]
        for mode in modes:
            p.cfg['tiled']=mode=='direct'
            row=run.trial(p,'Model',n,n,10,mode)
            assert row['accepted']
            pair.append(row)
        for case in run.test:
            def field(row):
                key=next(r['archive'] for r in row['runs'] if r['case']==case)
                with np.load(OUT/key) as z:
                    return z['sample'],z['w'],z['c']
            for a,b in zip(*map(field,pair)):
                np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
        jax.clear_caches()
    run.save()
    (OUT/'COMPLETE').write_text(hashlib.sha256((OUT/'result.json').read_bytes()).hexdigest()+'\n')


if __name__=='__main__':
    main()
