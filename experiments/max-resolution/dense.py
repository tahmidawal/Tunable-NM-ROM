"""Output geometry. All bulky arrays are explicit arguments to compiled calls."""
from functools import partial
import numpy as np
import jax
import jax.numpy as j


@partial(jax.jit, static_argnums=(0,1,2))
def tile_bank(n,d,tile,p,rotation,w):
    # Fold the linear readout through the rotation and all six frames once.
    # The final partial tile overlaps the previous tile, never the right wall.
    layers = p['g' if d==2 else 'net']
    scale = p['out_scale' if d==2 else 'scale']
    freq = p['B' if d==2 else 'freq']
    weight,bias = layers[-1]
    h = rotation @ w.T
    A,b = weight@h,bias@h
    total = (n+1)**d
    tile = min(tile,total)

    def block(k,out):
        start = j.minimum(k*tile,total-tile)
        idx = start+j.arange(tile,dtype=j.int64)
        x = j.stack([(idx//(n+1)**i)%(n+1) for i in reversed(range(d))],1).astype(A.dtype)/n
        ang = 2*j.pi*(x@freq)
        u = j.concatenate([j.sin(ang),j.cos(ang)],-1)
        for mat,shift in layers[:-1]:
            u = jax.nn.silu(u@mat+shift)
        mask = (4**d*scale)*j.prod(x*(1-x),axis=1)
        assert u.dtype==A.dtype==mask.dtype
        y = ((u@A+b).T*mask).astype(j.float64)
        return jax.lax.dynamic_update_slice_in_dim(out,y,start,axis=1)
    out = jax.lax.fori_loop(0,(total+tile-1)//tile,block,j.zeros((len(w),total)))
    return out.reshape((len(w),)+(n+1,)*d)


def cubic(x,n):
    # Four-point Lagrange, one-sided near walls. Exact at nested nodes.
    m = x.shape[-1]-1
    pos = j.arange(n+1,dtype=j.float64)*(m/n)
    lo = j.clip(j.floor(pos).astype(j.int32)-1,0,m-3)
    t = pos-lo
    co = (-(t-1)*(t-2)*(t-3)/6, t*(t-2)*(t-3)/2,
          -t*(t-1)*(t-3)/2, t*(t-1)*(t-2)/6)
    return sum(v*x[...,lo+i] for i,v in enumerate(co))


def periodic_matrix(m,n):
    # Even-grid trigonometric cardinal function, split Nyquist equally.
    t = np.arange(n)[:,None]/n-np.arange(m)[None,:]/m
    return np.sinc(m*t)*np.cos(np.pi*t)/np.sinc(t)


@partial(jax.jit,static_argnums=(0,1,2))
def interpolate(n,d,wall,x,P):
    # Resample each scalar frame independently.
    def one(u):
        for i in range(d):
            u = j.moveaxis(u,0,-1)
            if wall:
                u = cubic(u,n)
            else:
                u = u@P.T
        return u
    if d==4 and n>=192:
        for _ in range(d):
            x = j.moveaxis(x,-d,-1)@P.T
        return x
    leading = x.shape[:-d]
    target = (n+int(wall),)*d
    return jax.lax.map(one,x.reshape((-1,)+x.shape[-d:])).reshape(leading+target)


def transfer(m,n,d,wall):
    if m == n:
        return lambda x:x
    assert m>0 and n>0
    mat = None if wall else j.asarray(periodic_matrix(m,n))
    if d==4 and n>=192:
        return lambda x:slabs(n,_coarse_slab,x,mat)
    return lambda x:interpolate(n,d,wall,x,mat)


@partial(jax.jit,static_argnums=0)
def kinetic(n,data,w):
    X,V,offset = data
    # The two axes of V are velocity nodes, stored flattened.
    factors = (V@w.T).transpose(2,1,0)
    def slab(k):
        x = jax.lax.dynamic_slice_in_dim(X,(k%n)*n,n)
        return x@factors[k//n]+offset
    return jax.lax.map(slab,j.arange(len(w)*n)).reshape(len(w),n,n,n,n)


@jax.jit
def _coarse_slab(x,P,start):
    n = P.shape[0]
    rows = jax.lax.dynamic_slice_in_dim(P,start,n//32)
    u = j.moveaxis(x,1,-1)@rows.T
    for _ in range(3):
        u = j.moveaxis(u,1,-1)@P.T
    return u


@jax.jit
def _kinetic_slab(X,coef,offset,start):
    n = X.shape[0]
    rows = jax.lax.dynamic_slice_in_dim(X,start,n//32)
    return (rows@coef[:,None]+offset).reshape(len(coef),n//32,n,n,n)


@jax.jit
def _factors(V,w):
    return (V@w.T).transpose(2,1,0)


def slabs(n,call,*args):
    assert n%32==0
    # Return all full-resolution samples on device, without a second join.
    return tuple(call(*args,k) for k in range(0,n,n//32))


def chunked_kinetic(n,data,w):
    X,V,b=data
    return slabs(n,_kinetic_slab,X.reshape(n,n,-1),_factors(V,w),b)
