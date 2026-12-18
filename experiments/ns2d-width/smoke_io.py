"""Exercise the replay and score gate on a tiny synthetic bank and two small shear solves."""
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from flow import jax,j,draw,truth,initial,fft,tau
from refit import readout
import bank
from trials import score,model_record,refgrid
from reduced import operators,evolve
import audit
from run import pack,addfield
assert jax.default_backend()=='gpu'
rng=np.random.default_rng(5)
k=np.array([(8*x,y) for x in range(3) for y in range(-8,9) if x or y>0])
pool=np.linalg.qr(rng.normal(size=(len(k),12)))[0]
net,_=readout(pool,k,[12,32],rng.normal(size=(len(k),30)),6)
G=net['G']
ops,_=operators(net,6,128,True,True)
n=128
audit.C.update(output=n)
rows={}
W={}
norms=[]
with tempfile.TemporaryDirectory(dir=Path('.tmp').absolute()) as folder:
    orig=Path.cwd()
    os.chdir(folder)
    try:
        np.savez('frozen.npz',**net)
        with zipfile.ZipFile('fields.npz','x') as fields:
            for i,p in enumerate(draw(147,2)):
                ref=truth(p,n,40)
                addfield(fields,f'ref/{i}',pack(ref))
                b=j.asarray(refgrid(ref,n))
                norms.append(float(j.sqrt(j.mean(j.sum(b[0]**2,axis=0)))))
                a0,c=bank.project(initial(n,p),k,G)
                v=fft(b)[:,:,k[:,0]//8,k[:,1]]
                a=-np.sqrt(2.)*(j.sum(v*bank.geom(k).T,axis=1)*j.exp(1j*tau*(k@c))).imag@G
                key=f'best/6/{i}'
                W[key]=np.column_stack([a,np.tile(c,(len(a),1))])
                def scores(x): return score(bank.decoder(n,False)(x,c,k,G),b).tolist()
                rows[key]=dict(width=6,steps=0,valid=True,mesh=n,scores=scores(a))
                x,info=evolve('GAL',20)(a0,p[-1],ops['GAL'],audit.C['tight'])
                key=f'full/6/GAL/20/tight/{i}'
                rows[key]=model_record(W,key,x,c,info,level='tight',mesh=n,scores=scores(x))
        np.savez('W.npz',**W)
        audit.C.update(widths=[6])
        result=dict(task='original',rows=rows,meta=dict(norms=norms))
        with np.load('fields.npz') as z,np.load('W.npz') as w:
            worst,ctrl=audit.model_audit(result,z,w,['best/6','full/6/GAL/20/tight'])
            assert min(min(v) for v in ctrl.values())>audit.C['control']
            err=audit.decomposition(result,w,z)
            print('Synthetic independent gate',worst,ctrl,err)
    finally:
        os.chdir(orig)
