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

def measure(f,g):
    # Scalar enstrophy amplitudes divided by wave number give the velocity norm.
    n,m=f.shape[-1],g.shape[-1]
    r=max(n,m)
    def padded(a):
        if a.shape[-1]==r: return amplitudes(a)
        b=np.zeros((len(a),r//8,r),complex)
        b[:,modes(a.shape[-2])[:,None],modes(a.shape[-1])]=amplitudes(a)
        return b
    x,y=padded(f),padded(g)
    return np.linalg.norm((x-y).reshape(len(x),-1),axis=1)/np.linalg.norm(y[0])

def pilot(task,params,rows,z,W):
    n,m,s=(C['ref_grid'],C['check_grid'],C['reference']) if task=='pilot' else (3072,4096,3200)
    for i,p in enumerate(params):
        b=truth(p,n,s)
        addfield(z,f'ref/{i}',pack(b))
        for key,N,S in [('spaceGap',m,s),('timeGap',n,2*s)]+[(f'space/{d}',d,C['reference']) for d in C['spectral']]:
            u=truth(p,N,S)
            tag=f'{key}/{i}'
            addfield(z,tag,pack(u))
            rows[tag]=dict(mesh=N,steps=S,valid=True,scores=measure(u,b).tolist())
            if N==512:
                v=np.tile(np.fft.ifft2(velocity(u),norm='forward').real,(1,1,8,1))
                full=np.asarray(spectral(N,S)(v[0],p[-1]))
                addfield(z,f'full/{i}',np.fft.rfft2(full,norm='forward'))
                e=np.linalg.norm((full-v).reshape(len(v),-1),axis=1)/np.linalg.norm(v[0])
                rows[f'full/{i}']=dict(mesh=N,steps=S,valid=True,scores=e.tolist())
        cut=np.maximum(abs(modes(n//8)[:,None]*8),abs(modes(n)))<=170
        rows[f'tail/{i}']=dict(mesh=n,steps=s,valid=True,scores=measure(b*cut,b).tolist())
        print('pilot case',i,flush=True)
    return dict(ref=n,check=m,steps=s)

def main():
    task=sys.argv[1]
    out.mkdir()
    assert jax.default_backend()=='gpu' and jax.config.jax_enable_x64 and jax.config.jax_default_matmul_precision=='highest'
    print('x64=True precision=highest',task,flush=True)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    rows,W={},{}
    with zipfile.ZipFile(out/'fields.npz','x',allowZip64=True) as z:
        if task in ('pilot','refine'):
            params=draw(C['pilot_seed'],C['pilot_cases'])
            meta=pilot(task,params,rows,z,W)
        elif task=="train":
            from train import train
            params=draw(C["train_seed"],C["train_count"])
            meta=train(rows,z,W,params)
        elif task in ("classical","span"):
            from trials import classical,span
            params=draw(C["seed"],C["cases"])
            meta=(classical if task=="classical" else span)(rows,z,W,params)
        elif task=="floor":
            from trials import floor
            params=draw(C["seed"],C["cases"])
            meta=floor(rows,z,W,params)
        elif task in ("match","scale"):
            from bench import benchmark
            params=draw(C["seed"],C["cases"])
            meta=benchmark(rows,z,W,params,task)
        else:
            raise ValueError(task)
    assert set(rows)==expected(task)
    np.savez_compressed(out/'W.npz',**W)
    save('result.json',dict(task=task,job_id=os.environ['SLURM_JOB_ID'],gpu=gpu,
          commit=os.environ['SOURCE_COMMIT'],attempt=os.environ['ATTEMPT'],config=C,
          jax=jax.__version__,jax_backend=jax.default_backend(),x64=True,precision='highest',
          parameters=params.tolist(),rows=rows,meta=meta,complete=True))
if __name__=='__main__': main()
