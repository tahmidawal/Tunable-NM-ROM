"""Common initial-condition staging and final transfer. Geometry is reusable."""
from functools import partial
import jax
import jax.numpy as j
import numpy as np
import audit4
import dense
from measure import ready,clock


@jax.jit
def by_coordinate(x,freq,layers,scale,rot,w):
    phase=2*j.pi*x@freq
    a=j.concatenate([j.sin(phase),j.cos(phase)],axis=1)
    for mat,b in layers[:-1]:
        u=a@mat+b
        a=u/(1+j.exp(-u))
    mat,b=layers[-1]
    mask=scale*4**x.shape[1]*j.prod(x*(1-x),axis=1)
    return (((a@mat+b)*mask[:,None])@rot)@w.T


def network(p,t,w):
    d=p.d
    layers=p.p['g' if d==2 else 'net']
    scale=p.p['out_scale' if d==2 else 'scale']
    freq=p.p['B' if d==2 else 'freq']
    x=np.stack(np.meshgrid(*[t]*d,indexing='ij'),axis=-1).reshape(-1,d)
    args=jax.device_put((freq,layers,scale,p.rot,w))
    blocks=[np.asarray(by_coordinate(x[i:i+8192],*args)) for i in range(0,len(x),8192)]
    return np.concatenate(blocks).T.reshape((len(w),)+(len(t),)*d)


def sample(y,cfg,n):
    d=cfg['d']
    parts=[]
    if isinstance(y,tuple):
        B=n//len(y)
        assert all(a.shape[-d:]==(B,)+(n,)*(d-1) and a.dtype==j.float64 for a in y)
    else:
        assert y.shape[-d:]==(n+int(cfg['name'].startswith('Burgers')),)*d and y.dtype==j.float64
    for start,step,k in audit4.grids(cfg,n):
        s=slice(start,start+step*k,step)
        if isinstance(y,tuple):
            z=j.concatenate([a[(Ellipsis,slice((start-i*B)%step,None,step))+(s,)*(d-1)]
                             for i,a in enumerate(y) if (start-i*B)%step<B],axis=-d)
        else:
            z=y[(Ellipsis,)+(s,)*d]
        assert z.shape[-d:]==(k,)*d
        parts.append(np.asarray(z))
    return audit4.combine(parts)


@partial(jax.jit,static_argnums=(1,2,3,4))
def restrict(u,n,m,d,wall):
    if m==n:
        return u
    if n%m==0:
        return u[(Ellipsis,)+(slice(None,None,n//m),)*d]
    for i in range(d):
        y=j.moveaxis(u,-d,-1)
        a=j.arange(m+int(wall))*(n/m)
        low=j.floor(a).astype(j.int64)-1
        if wall:
            low=j.clip(low,0,n-3)
        t=a-low
        coeff=[-(t-1)*(t-2)*(t-3)/6,t*(t-2)*(t-3)/2,-t*(t-1)*(t-3)/2,t*(t-1)*(t-2)/6]
        u=sum(c*y[...,low+k if wall else (low+k)%n] for k,c in enumerate(coeff))
    return u


@jax.jit
def physical_times(y):
    a=j.linspace(0,len(y)-1,6)
    f=(a%1).reshape((6,)+(1,)*(y.ndim-1))
    return (1-f)*y[j.floor(a).astype(int)]+f*y[j.ceil(a).astype(int)]


def make(p,cfg,method,steps,m,n,mode,charged):
    d=cfg['d']
    model=method in cfg['models']
    work=(128 if method=='Head' else cfg['work']) if model else m
    wall=cfg['name'].startswith('Burgers')
    if model:
        enc,solve,dec=p.rom(work if wall else m)
        if wall:
            weights,rotation=jax.device_put((p.p,p.rot))
            def dec(state):
                args=(weights,rotation,state['w'])
                if mode=='float32':
                    args=jax.tree.map(lambda v:j.asarray(v,j.float32),args)
                return dense.tile_bank(m,d,32768,*args)
    elif steps:
        p.cfg['full']=steps
        full=p.full(m,method)
    lift=dense.transfer(m,n,d,wall) if m!=n else None

    def invoke(inputs,split):
        t0=clock()
        if charged:
            inputs=(restrict(inputs[0],n,work,d,wall),inputs[1])
        if model:
            z=enc(*inputs)
            if split:
                ready(z)
                t1=clock()
            state,diag=solve(z,*inputs)
            if split:
                ready((state,diag))
                t2=clock()
            y=dec(state)
        else:
            state={}
            if steps:
                y,diag=full(*inputs)
            else:
                y,diag=j.broadcast_to(inputs[0],(6,)+inputs[0].shape),{}
        if steps and steps<5 and d==2 and not wall:
            if isinstance(y,tuple):
                y=tuple(physical_times(a) for a in y)
            else:
                y=physical_times(y)
        if lift is not None:
            if isinstance(y,tuple):
                y=j.concatenate(y,axis=2)
            ready(y)
        elif not model or split:
            ready(y)
        t3=clock()
        if lift is not None:
            y=lift(y)
        ready((y,state,diag))
        t4=clock()
        if model and split:
            times=dict(encode=t1-t0,solve=t2-t1,decode=t4-t2,staged=t4-t0,
                       synthesis=t3-t2,interpolate=t4-t3 if lift else 0.)
        elif model:
            times=dict(total=t4-t0)
        else:
            times=dict(total=t4-t0,solver=t3-t0 if lift else t4-t0,interpolate=t4-t3 if lift else 0.)
        return times,y,state,diag
    return work,invoke
