"""Held-out nonlinear reference checks, split query timings and replay evidence."""
from functools import partial
from time import perf_counter
import gc
import numpy as np
import jax
import jax.numpy as j
import beams
import cold
import diagnose
import neural
import physics as p


SIDES=(32,48,64,80,96,112,128,144,160)
SEEDS={'L':2026121971,'T':2026121972,'N':2026121973}


def plan(kind):
    if kind=='N':
        return dict(mesh=SIDES,reference=[112,128,48],fine=[128,144],frames=8,T=.3,
                    width=16,rule=192,steps=48,box=beams.BOX,train=beams.cases('train'),
                    seeds=dict(train=beams.SEEDS['train'],net=[2026121853,2026121854],test=SEEDS[kind]))
    _,lo,hi,seed=p.KINDS[kind]
    return dict(mesh=SIDES,reference=[16,96,1024],fine=[32,128],frames=4,T=16.,
                width=40,rule=96,steps=512,box=[lo,hi],train=p.cases(kind,False),
                seeds=dict(train=seed,net=20261218,test=SEEDS[kind]))


def cohort(r):
    family=r['family']
    params=np.random.default_rng(r['seeds']['test']).uniform(*r['box'],(4,2))
    old=beams.cases('test') if family=='N' else p.cases(family,True)
    points=np.vstack((r['train'],old,params))
    assert len(set(map(tuple,points.round(12))))==len(points)
    return params


def eq(kind,n):
    return beams.eq(n) if kind=='N' else p.eq(kind,n)


def seed_field(kind,n,m,a):
    return beams.initial(n,m,a) if kind=='N' else p.initial(kind,n,m,a)


def ref(kind,x,v,s,a,k,frames):
    if kind=='N':
        g,op=beams.encode(x,v,a,k,s,real=True)
        return beams.evolve(g,op,s//frames,frames)[1]
    return p.solve(kind,x,v,a,k,s,frames=frames)


def lift(kind,y,n,m):
    x,v=len(y),y.shape[-1]
    return beams.prolong(y-eq(kind,v),cold.cardinal(x,n)[0],cold.cardinal(v,m)[0])+eq(kind,m)


@jax.jit
def scores(f,y,F):
    g,d=y-F,f-y
    norm=j.linalg.norm
    vals=j.stack([norm(d)/norm(g),norm(d)/norm(y)])
    blocks=j.stack([j.sum(x*x,axis=(1,2,3)) for x in (d,g,y)])
    return vals,blocks


@partial(jax.jit,static_argnames=('kind',))
def moments(f,k,kind):
    n,v=len(f),f.shape[-1]
    rho=j.sum(f,axis=(2,3))*(12/v)**2
    ex,ey=(beams.field if kind=='N' else p.field)(f,k)
    q=(12,1) if kind=='N' else (1,0)
    signal=2*j.fft.fft2(rho,norm='forward')[q].real
    return j.stack([signal,.5*j.mean(ex**2+ey**2),rho.mean()]),rho


def proof_ref(kind,y,a,k,r,d):
    x,v,s=r['reference']
    evidence={}
    for key,(u,w,t) in [('fine',(*r['fine'],s)),('half',(x,v,s//2))]:
        z=ref(kind,u,w,t,a,k,r['frames'])
        obs=[]
        for i in range(len(y)):
            one=lift(kind,y[i],u,w) if key=='fine' else y[i]
            cmp=z[i]
            vals,blocks=scores(one,cmp,eq(kind,w)) if key=='fine' else scores(cmp,one,eq(kind,w))
            obs.append(jax.device_get((vals,blocks)))
        E,d[key+'_blocks']=map(np.stack,zip(*obs))
        evidence[key]=E[:,0]
        del z,cmp,one
    return evidence


def prepare(r,w):
    kind=r['family']
    net=cold if kind=='N' else neural
    args=[] if kind=='N' else [kind]
    width=r['width']
    sel=net.select(w,width)
    ops,meta=net.operators(w,*args,width,r['rule'],sel)
    r['tests']=meta
    assert meta['seen']>=.98 and meta['M']>=4*width
    return jax.device_put(ops)


@jax.jit
def march(ops,c,k,steps):
    # Match the original four-frame CN. The cold state has already been encoded.
    return neural.evolve((j.stack((c,j.zeros_like(c)),axis=1),*ops),0.,k,steps,1e-10)


def model(kind,w,ops,n,r,a,k):
    cold0,*system=ops
    N=kind=='N'
    data=cold.decode_data(w,n,n,r['width']) if N else diagnose.tables(w,kind,n,r['width'],True)
    decode=cold.decode if N else diagnose.decode
    args=[1e-10] if N else []
    solve=cold.evolve if N else march
    def invoke():
        start=perf_counter()
        c=cold.encode(cold0,a).block_until_ready()
        t=perf_counter()
        C,err,it=jax.block_until_ready(solve(system,c,k,r['steps'],*args))
        u=perf_counter()
        f=decode(data,C).block_until_ready()
        end=perf_counter()
        assert float(err)<=1e-10
        return [end-start,t-start,u-t,end-u],f.reshape(len(C),n,n,n,n),C,[float(err),int(it)]
    return invoke,data


def burn():
    x=j.full((1536,1536),1/1536,dtype=j.float64)
    (x@x).block_until_ready()
    until=perf_counter()+.2
    while perf_counter()<until:
        (x@x).block_until_ready()


def factors(kind,data):
    if kind=='N':
        U,V,S,_,P,Q,_=map(np.asarray,data)
        X=cold.spatial(P@U,P@U,S)
        V=Q@V
    else:
        X,P,z=map(np.asarray,data[:3])
        V=P@z
    q,r=np.linalg.qr(X)
    h,t=np.linalg.qr(V)
    return q,r,h,t


@jax.jit
def witness(y,X,V,F):
    g=(y-F).reshape(len(X),-1)
    A=V.T@(X.T@g).reshape(-1,len(V),len(V))@V
    return A,j.linalg.norm(g-X@(V@A@V.T).reshape(len(A),-1)),j.linalg.norm(g)


def time_query(invoke,kind,y,n,k,d,data=None):
    per=[]
    invoke()
    if data is not None:
        X,d['R'],V,d['U']=factors(kind,data)
    for rep in range(3):
        burn()
        times,f,C,info=invoke()
        assert f.dtype==j.float64
        per.append(times)
        obs=[]
        for ti in range(len(f)):
            truth=lift(kind,y[ti],n,n)
            z=f[ti]
            e,blocks=scores(z,truth,eq(kind,n))
            stats,rho=moments(z,k,kind)
            rs,rr=moments(truth,k,kind)
            # Retain a compact field sample, velocity slices through beam centers included.
            sample=z[::max(1,n//4),::max(1,n//4),::max(1,n//16),::max(1,n//16)]
            obs.append(jax.device_get((e,blocks,stats,rs,rho,rr,sample)))
            if rep==0 and data is not None:
                d.setdefault('projection',[]).append(jax.device_get(witness(truth,X,V,eq(kind,n))))
            del z,truth
        arrays=dict(zip(('e','blocks','moment','reference','rho','rr','slice'),map(np.stack,zip(*obs))))
        if C is not None: arrays['C']=np.asarray(C)
        for key,x in arrays.items():
            if rep: np.testing.assert_allclose(d[key],x,atol=1e-12,rtol=1e-12)
            else: d[key]=x
        del f
    if data is not None:
        d['proj'],d['orth'],d['amp']=map(np.stack,zip(*d.pop('projection')))
    return dict(times=per,error=d['e'],moment=d['moment'],reference=d['reference'],info=info)


def rate(kind,ops,a,k,r,d):
    if kind=='N':
        return
    steps=128
    x,v,s=r['reference']
    y=ref(kind,x,v,s,a,k,steps)
    d['rate_rho']=np.asarray(y.sum((3,4))*(12/v)**2)
    cold0,*system=ops
    C,err,_=dense(cold0,system,a,k,r['steps'])
    assert float(err)<=1e-10
    d['rate_C']=np.asarray(C)


@jax.jit
def dense(cold0,system,a,k,steps):
    L,J,H=system
    B=8/steps*(k*L+J/k)
    A=j.eye(len(B))-B
    inv=j.linalg.inv(A)
    def nl(c):
        return ((8/steps/k*H)@c)@c
    def step(_,state):
        c,worst,it=state
        base=c+B@c+nl(c)
        def residual(x): return base+nl(x)-A@x
        def more(t): return (j.linalg.norm(t[1])>1e-10*j.linalg.norm(c))&(t[2]<60)
        def update(t):
            z=t[0]+inv@t[1]
            return z,residual(z),t[2]+1
        x,res,count=jax.lax.while_loop(more,update,(c,residual(c),0))
        return x,j.maximum(worst,j.linalg.norm(res)/j.linalg.norm(c)),it+count
    def block(state,_):
        new=jax.lax.fori_loop(0,steps//128,step,state)
        return new,new[0]
    (_,err,it),C=jax.lax.scan(block,(cold.encode(cold0,a),0.,0),None,length=128)
    return C,err,it


def run(r,w):
    kind=r['panel'][-1]
    r.update(family=kind,**plan(kind))
    ops=prepare(r,w)
    params=cohort(r)
    r.update(params=params)
    for i,(a,k) in enumerate(params):
        d={}
        y=ref(kind,*r['reference'],a,k,r['frames'])
        check=proof_ref(kind,y,a,k,r,d)
        rate(kind,ops,a,k,r,d)
        row=dict(case=i,checks=check,grids={})
        np.savez_compressed(p.OUT/f'ref{i}.npz',**d)
        print('reference',i,check,flush=True)
        for n in r['mesh']:
            invoke,data=model(kind,w,ops,n,r,a,k)
            start,rho=jax.device_get(moments(seed_field(kind,n,n,a),k,kind))
            d=dict(init=start,rho0=rho)
            cell=time_query(invoke,kind,y,n,k,d,data)
            cell.update(init=start)
            row['grids'][str(n)]=cell
            np.savez_compressed(p.OUT/f'c{i}n{n}.npz',**d)
            print(i,n,np.max(cell['error'],0),np.median(cell['times'],0),flush=True)
            del invoke,data,d
        r['rows'].append(row)
        del y
        gc.collect()
