"""Tiny sampling, normalization, time resampling, batch and default precision probes."""
from trial7 import *
from pathlib import Path
import tempfile
from types import SimpleNamespace as Box
tag=sys.argv[1]
c=config(tag,PLAN,extended=len(sys.argv)>2)
assert c['count']==12 and jax.default_backend()=='gpu' and jax.config.x64_enabled
print(jax.devices(),jax.config.jax_default_matmul_precision,flush=True)
assert max(s[-1] for s in specs(c))<=c['interface']
c.update(score=8,interface=16,anchor=32,work=32,sizes=[32])
m=12
rng=np.random.default_rng(141)
if tag.startswith('b'):
    import dirichlet
    d=c['d']
    f=rng.normal(size=(d,8))
    h=[(rng.normal(size=(16,12)),np.zeros(12)),(rng.normal(size=(12,8)),np.zeros(8))]
    p=Box(d=d,rot=rng.normal(size=(8,4)),p=dict(B=f,net=h,g=h,freq=f,scale=.5,out_scale=.5),cfg={})
    p.rom=lambda n:(lambda w,nu:w,lambda z,w,nu:(dict(w=z),{}),None)
    args=j.asarray(rng.normal(size=(6,4))),j.asarray(.1)
    p.full=lambda n,k:dirichlet.build(d,n,k,5)
    _,run,_=make(p,c,('CC',None,None,5,m),32,'batch')
    print(run((j.zeros((2,)+(m+1,)*d),j.ones(2)*.1))[1].shape)
    for prec in ['default','highest']:
        _,run,_=make(p,c,('Model',4,0,5,32),32,prec)
        assert run(args)[1].dtype==j.float64
    spec=('Model',4,0,5,m)
elif tag=='hard':
    k=16
    w=rng.normal(size=(6,4))
    w=j.asarray(np.column_stack([w,np.zeros((6,3))]))
    p=Box(bank_n=k,G=rng.normal(size=(3*k**3,4)),cfg=dict(steps=5))
    args=w,j.zeros((6,3))
    def dec(st):
        u=(st['w'][:,:4]@j.asarray(p.G.T)).reshape(6,3,k,k,k)
        P=j.asarray(A.card(k,np.arange(m)/m,False,m))
        for _ in range(3):
            u=j.moveaxis(u,-3,-1)@P.T
        return u
    p.rom=lambda n:(lambda w,nu:w,lambda z,w,nu:(dict(w=z,c=nu),{}),dec)
    spec=('Span',4,0,5,m)
else:
    with tempfile.TemporaryDirectory(dir='.tmp') as folder:
        study=Fresh(tag,c,dict(rows=[],setups=[]),clock()+120,Path(folder))
        width,rule,steps=c['models']['Model'][0]
        if c['d']==2:
            m=16 if tag=='shear' else 12
            steps=7
        spec=('Model',width,rule,steps,m)
        p=study.get_panel(spec)
        args=p.inputs(c['work'],0)
        for name in c['solvers']:
            _,run,_=make(p,c,(name,None,None,7 if c['d']==2 else 8,m),32,'batch')
            vals=p.inputs(m,0)
            y=run(jax.tree.map(lambda a:j.stack([a,a]),vals))[1]
            print(name,y.shape)
for mode in ['single','batch']:
    work,action,lift=make(p,c,spec,32,mode)
    packed=jax.tree.map(lambda a:j.stack([a,a]),args) if mode=='batch' else args
    times,y,st,diag=action(packed,mode=='single')
    if mode=='batch':
        y=ready(lift(y[0]))
        st=jax.tree.map(lambda a:a[0],st)
    z=A.replay(p,c,32,m,mode,**jax.tree.map(np.asarray,st))
    np.testing.assert_allclose(z,D.sample(y,c,32),atol=1e-9)
    print(mode,y.shape,times)
if c['d']==4:
    np.testing.assert_allclose(reduce_ref(y,c,32),D.sample(y,c,32),atol=1e-12)
if tag=='hard' and c.get('extended'):
    c.update(interface=32)
    for mode in ['single','batch']:
        _,action,lift=make(p,c,spec,32,mode)
        assert lift is None
        packed=jax.tree.map(lambda a:j.stack([a,a]),args) if mode=='batch' else args
        times,y,st,_=action(packed,mode=='single')
        assert times['output']==0 and times['core']==times.get('staged',times.get('total'))
        if mode=='batch':
            y=y[0]
            st=jax.tree.map(lambda a:a[0],st)
        z=A.replay(p,c,32,m,mode,**jax.tree.map(np.asarray,st))
        np.testing.assert_allclose(z,D.sample(y,c,32),atol=1e-9)
        print('identity output',mode,y.shape)
print('SMOKE PASSED')
