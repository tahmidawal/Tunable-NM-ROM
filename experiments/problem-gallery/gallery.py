"""Replay the selected cost-split rows without timing. One process per panel."""
import json, os, sys, subprocess
from pathlib import Path
import jax
import jax.numpy as j
from controls import gate, spatial_controls
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=Path('output')
def write(result):
    (OUT/'result.json').write_text(json.dumps(result,allow_nan=False,indent=2,
        default=lambda v: np.asarray(v).tolist())+'\n')

def sub(u,n,score,d):
    assert n%score==0 and u.dtype==j.float64
    return u[(Ellipsis,)+(slice(None,None,n//score),)*d]

def scores(x,r):
    return np.linalg.norm((x-r).reshape(len(x),-1),axis=1)/np.linalg.norm(r[0].ravel())

def spatial(tag,c,res):
    if tag in ('b2','b3'):
        from burgers import Panel
    else:
        from fluids import Panel
    p=Panel(tag,c)
    res.update(parameters=p.params,setup=p.meta)
    n,L,d=c['score'],c['side'],c['d']
    encode,march,decode=p.rom(L)
    for i in range(len(c['target'])):
        r=sub(p.reference(i),c['ref'][0],n,d)
        u=p.inputs(L,i)
        state,diag=march(encode(*u),*u)
        if 'failed' in diag: assert int(diag['failed'])==0
        assert all(np.isfinite(x).all() for x in diag.values())
        v=sub(decode(state),L,n,d)
        assert v.shape==r.shape and len(v)==6
        err=j.linalg.norm((v-r).reshape(6,-1),axis=1)/j.linalg.norm(r[0])
        np.savez_compressed(OUT/f'case{i}.npz',ref=r,model=v,**state,**{"diag_"+k:v for k,v in diag.items()})
        res['rows'].append(dict(case=i,scores=err[1:],ic=err[0]))
        print('generated',i,err,flush=True)
    for i,row in enumerate(res['rows']):
        with np.load(OUT/f'case{i}.npz') as z:
            ref=z['ref']
            b=p.replay(L,**{k:z[k] for k in ('w','c') if k in z})
            old=np.r_[row['ic'],row['scores']]
            e=scores(b,ref)
            delta=max(np.linalg.norm((b-z["model"]).reshape(6,-1),axis=1).max()/np.linalg.norm(ref[0]),abs(e-old).max())
        with np.load(OUT/f'case{(i+1)%len(res["rows"])}.npz') as z:
            swap,shift=spatial_controls(b,ref,z['ref'])
        row.update(gate(delta,old[1:],swap,shift),historical=abs(e[1:]-c['target'][i]).max())
        print('checked',i,row,flush=True)

def main(tag):
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    assert jax.config.jax_default_matmul_precision=='highest'
    c=json.loads((HERE/'plan.json').read_text())[tag]
    OUT.mkdir()
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    res=dict(job=os.environ['SLURM_JOB_ID'],commit=os.environ['SOURCE_COMMIT'],
         jax=jax.__version__,jax_backend=jax.default_backend(),gpu=gpu,dtype='float64',
         precision=jax.config.jax_default_matmul_precision,tag=tag,config=c,rows=[])
    print('x64=True precision=highest',tag,gpu,flush=True)
    if c['d']==4:
        from kinetic import run
        run(tag,c,res,gate)
    else:spatial(tag,c,res)
    if c['d']==4:
        gates=[arm[key] for row in res['rows'] for arm in row['arms'].values()
               for key in ('scores_gate','sample_gate')]
    else:gates=res['rows']
    res['controls_passed']=all(g['passed'] for g in gates)
    print('CONTROL GATE', 'PASS' if res['controls_passed'] else 'FAIL',flush=True)
    write(res)
    (OUT/'COMPLETE').touch()
    print('REPLAY PASSED',flush=True)

if __name__=='__main__':main(sys.argv[1])
