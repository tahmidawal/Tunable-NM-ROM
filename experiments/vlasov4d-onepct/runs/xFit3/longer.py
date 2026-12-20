"""Accuracy only. Stream the longer cold-beam reference one frame at a time."""
import jax
import jax.numpy as j
import numpy as np
import beams as p
import cold
import long_fit
import study as s


def setup():
    p.T,p.FRAMES,p.STEPS=.9,24,144


def stream(x,v,steps,a,k):
    g,op=p.encode(x,v,a,k,steps,real=True)
    for _ in range(p.FRAMES):
        g,y=p.evolve(g,op,steps//p.FRAMES,1)
        yield y[0]


def run(r,w):
    setup()
    r.update(family='N',T=p.T,frames=p.FRAMES,steps=p.STEPS,mesh=p.REF,box=p.BOX,
             train=p.cases('train'),seeds=dict(train=p.SEEDS['train'],net=[p.SEEDS['net'],p.SEEDS['net']+1]))
    if r['panel']=='trainN':
        long_fit.train(r)
        return
    r.update(width=16,rule=192,mesh=(128,144),fine=(144,160),reference=(128,144,p.STEPS),tests={})
    r['seeds']['test']=2026121976
    x,v=r['mesh']
    methods={}
    for tag,W in [('frozen',w),('extended',dict(np.load('extended.npz')))]:
        ops,r['tests'][tag]=cold.operators(W,16,192,cold.select(W,16))
        tab=cold.decode_data(W,x,v,16)
        X,R,V,U=s.factors('N',tab)
        methods[tag]=jax.device_put(ops),tab,X,R,V,U
    params=np.random.default_rng(r['seeds']['test']).uniform(*p.BOX,(4,2))
    assert len(set(map(tuple,np.vstack([params,r['train'],s.cohort(dict(family='N',**s.plan('N')))]).round(12))))==16
    r['params']=params
    F=p.eq(v)
    for i,(a,k) in enumerate(params):
        # Keep the reference off device while advancing the refined solver.
        y=np.empty((p.FRAMES,x,x,v,v),np.float64)
        for t,f in enumerate(stream(*r['reference'],a,k)):
            y[t]=np.asarray(f)
        del f
        d={}
        row=dict(case=i)
        for tag,(u,m,steps) in [('fine',(*r['fine'],p.STEPS)),('half',(x,v,p.STEPS//2))]:
            vals=[]
            for t,f in enumerate(stream(u,m,steps,a,k)):
                z=j.asarray(y[t])
                pair=(s.lift('N',z,u,m),f) if tag=='fine' else (f,z)
                vals.append(jax.device_get(s.scores(*pair,p.eq(m))))
                del pair,z
            row[tag],d[tag]=map(np.stack,zip(*vals))
            del f
        np.savez_compressed(p.OUT/f'ref{i}.npz',**d)
        for tag,(ops,tab,X,R,V,U) in methods.items():
            C,err,it=cold.evolve(ops[1:],cold.encode(ops[0],a),k,p.STEPS,1e-10)
            assert float(err)<=1e-10 and np.isfinite(C).all()
            pieces=[]
            for t in range(p.FRAMES):
                z=j.asarray(y[t])
                f=cold.decode(tab,C[t:t+1])[0].reshape(z.shape)
                e,blocks=s.scores(f,z,F)
                proj,orth,amp=s.witness(z,X,V,F)
                pieces.append(jax.device_get((e,blocks,proj,orth,amp,f[::32,::32,::9,::9])))
                del f,z
            errors,blocks,proj,orth,amp,sample=map(np.stack,zip(*pieces))
            row[tag]=dict(errors=errors,residual=float(err),iterations=int(it))
            np.savez_compressed(p.OUT/f'{tag}{i}.npz',C=np.asarray(C),blocks=blocks,
                                proj=proj,orth=orth,amp=amp,sample=sample,R=R,U=U)
            print(i,tag,errors.max(0),flush=True)
        del y
        r['rows'].append(row)
