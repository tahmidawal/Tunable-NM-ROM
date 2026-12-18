"""Tufts-only production entry point."""
import json,os,sys,subprocess,zipfile
from pathlib import Path
import numpy as np
from flow import jax,draw,truth,modes,amplitudes,velocity,spectral,initial
from plan import C,expected
out=Path('output')

def save(file,obj):
    (out/file).write_text(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n')

def addfield(z,key,v):
    with z.open(key+'.npy','w',force_zip64=True) as f:
        np.lib.format.write_array(f,np.asarray(v),allow_pickle=False)

def pack(w):
    n=w.shape[-1]
    dx,dy=(n-1)//24,(n-1)//3
    return w[:,np.arange(-dx,dx+1)[:,None],np.arange(dy+1)]

def main():
    task=sys.argv[1]
    out.mkdir()
    assert jax.default_backend()=='gpu' and jax.config.jax_enable_x64 and jax.config.jax_default_matmul_precision=='highest'
    print('x64=True precision=highest',task,flush=True)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    rows,W={},{}
    dev=task in ('original','refit')
    params=draw(C['dev_seed'],C['dev_count']) if dev else draw(C['seed'],C['cases'])
    with zipfile.ZipFile(out/'fields.npz','x',allowZip64=True) as z:
        if task=="match":
            from bench import benchmark
            meta=benchmark(rows,z,W,params,task)
        else:
            from trials import study
            meta=study(task,rows,z,W,params)
    assert set(rows)==expected(task)
    np.savez_compressed(out/'W.npz',**W)
    save('result.json',dict(task=task,job_id=os.environ['SLURM_JOB_ID'],gpu=gpu,
          commit=os.environ['SOURCE_COMMIT'],attempt=os.environ['ATTEMPT'],config=C,
          jax=jax.__version__,jax_backend=jax.default_backend(),x64=True,precision='highest',
          parameters=params.tolist(),rows=rows,meta=meta,complete=True))
if __name__=='__main__': main()
