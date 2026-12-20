"""Standalone tiny smoke of both sampling positions, both staging paths and replay."""
import sys
import tempfile
from pathlib import Path
from sym import Sym,config,PLAN,clock
import numpy as np
import jax
import jax.numpy as j
import delivery as D
import audit4 as A
import dense
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision=='highest'
print(jax.devices(),'x64=True precision=highest')
rng=np.random.default_rng(934)
tag=sys.argv[1]
cfg=config(tag,PLAN)
if len(sys.argv)>2:
    from menu import endpoint
    cfg=endpoint(tag,PLAN)
d=cfg['d']
s=8
cfg.update(score=s,count=5)
if tag in ('b2','b3','hard'):
    from types import SimpleNamespace as Box
    f=rng.normal(size=(d,8))
    h=[(rng.normal(size=(16,12)),np.zeros(12)),(rng.normal(size=(12,8)),np.zeros(8))]
    p=Box(d=d,rot=rng.normal(size=(8,4)),p=dict(B=f,net=h,g=h,freq=f,scale=.5,out_scale=.5))
    w=rng.normal(size=(6,4))
    for m,n in [(8,32),(12,32),(32,32)]:
        if tag=='hard':
            cfg['name']='Burgers 3D'
        z=dense.tile_bank(m,d,128,p.p,p.rot,w)
        z=dense.transfer(m,n,d,True)(z)
        np.testing.assert_allclose(D.sample(z,cfg,n),A.replay(p,cfg,n,m,'transfer',w),atol=1e-10)
        np.testing.assert_allclose(D.restrict(z,n,m,d,True),dense.tile_bank(m,d,128,p.p,p.rot,w),atol=1e-10) if n%m==0 else None
        if m==n:
            z=dense.tile_bank(n,d,128,*jax.tree.map(lambda u:j.asarray(u,j.float32),(p.p,p.rot,w)))
            np.testing.assert_allclose(D.sample(z,cfg,n),A.replay(p,cfg,n,n,'direct',w),atol=1e-4)
    if tag=='hard':
        from types import SimpleNamespace as Box
        p=Box(bank_n=8,G=rng.normal(size=(3*8**3,4)),cfg=dict(steps=5))
        w=np.column_stack([w,np.zeros((6,3))])
        u=(w[:,:4]@p.G.T).reshape(6,3,8,8,8)
        z=dense.transfer(8,32,3,False)(j.array(u))
        cfg['name']='hard'
        a=A.replay(p,cfg,32,8,'transfer',w,np.zeros((6,3)))
        np.testing.assert_allclose(a,D.sample(z,cfg,32),atol=1e-10)
else:
    with tempfile.TemporaryDirectory(dir='.tmp') as folder:
        r=Sym(tag,cfg,dict(rows=[],setups=[]),clock()+1000,Path(folder))
        name=next(iter(cfg['models']))
        p=r.panel(name,cfg['models'][name][0])
        n=32
        w=cfg['work']
        for m in ([12,32] if d==2 else [12,16]):
            _,invoke=D.make(p,cfg,name,p.cfg['steps'],m,n,'transfer',False)
            _,y,state,diag=invoke(p.inputs(w,0),True)
            a=A.replay(p,cfg,n,m,'transfer',**jax.tree.map(np.asarray,state))
            np.testing.assert_allclose(a,D.sample(y,cfg,n),atol=1e-9)
        if d==2:
            for method in ['CNAB2','FD-FFT']+(['Strip'] if tag=='shear' else []):
                _,invoke=D.make(p,cfg,method,2,24,n,'restriction',True)
                _,y,_,_=invoke(p.inputs(n,0),False)
                assert y.shape==(6,2,n,n)
        else:
            z=j.asarray(rng.normal(size=(2,8,8,8,8)))
            slabs=dense.slabs(32,dense._coarse_slab,z,j.asarray(dense.periodic_matrix(8,32)))
            np.testing.assert_allclose(A.reference(np.asarray(z),dict(cfg,ref=[8,1]),32),D.sample(slabs,cfg,32),atol=1e-10)
print("SMOKE PASSED")
