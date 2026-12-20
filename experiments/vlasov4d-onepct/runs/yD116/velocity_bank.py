"""Train a downward-closed velocity expansion and march all spatial coefficients."""
from functools import partial
from math import prod
from time import perf_counter
import numpy as np
from scipy.special import roots_hermitenorm
from scipy.stats import qmc
import jax
import jax.numpy as j
import wider as w
import cold
from dimensions import axis

SIGMA=.80
CAP=24
RANKS={1:[6,8,10,12,14,16,18,20,24],2:[20,36,56,80,120,160,224,320],3:[48,96,160,256,384,512,768,1024,1536,2048]}
SPACE={1:[6,8,10,12,16,20,24],2:[6,8,10,12,16],3:[6,8,10,12,16]}
SAMPLES=[64,256,1024,4096,16384,65536]
NSTEPS=16


def he(t):
    a=[np.ones_like(t),t]
    for l in range(1,CAP-1):
        a.append((a[-1]*t-a[-2]*np.sqrt(l))/np.sqrt(l+1))
    return np.array(a).T


def trial(v):
    t=(np.arange(v)*12/v-6)/SIGMA
    return he(t)*np.exp(-t[:,None]**2/2)/(SIGMA*np.sqrt(2*np.pi))


@jax.jit
def salience(y,P):
    d=(y.ndim-1)//2
    def one(h):
        a=h/j.linalg.norm(h)
        for _ in range(d): a=j.tensordot(a,P,axes=(-d,0))
        return (a*a).sum(tuple(range(d)))
    return jax.lax.map(one,y).mean(0)


def learn(data,d):
    v=data.shape[-1]
    P=he((np.arange(v)*12/v-6)/SIGMA)*(12/v)*np.linalg.norm(trial(v),axis=0)
    accum=np.mean([np.asarray(salience(h,P)) for h in data],0)
    # An ancestor must precede every active child. Break ties by total degree.
    score=accum.copy()
    for i in range(d):
        score=np.flip(np.maximum.accumulate(np.flip(score,axis=i),axis=i),axis=i)
    ids=np.indices(score.shape).reshape(d,-1).T
    order=np.lexsort((ids.sum(1),-score.ravel()))
    return ids[order],accum


def quadrature(d,rule,b):
    if rule=='Tensor':
        z,weight=roots_hermitenorm(b)
        mass=weight/np.sqrt(2*np.pi)
        z=np.broadcast_to(z,(d,b))
        mass=np.broadcast_to(mass,(d,b))
    else:
        z=24*(qmc.Sobol(d,scramble=True,seed=2026122690+d).random_base2(int(np.log2(b))).T-.5)
        mass=np.exp(-z*z/2)*24/(b*np.sqrt(2*np.pi))
    L,D=[],[]
    for t,g in zip(z,mass):
        a=he(t)
        L.append(np.r_[0.,SIGMA*(a[:,1:]*a[:,:-1]).T@(t*g)])
        D.append(np.r_[0.,np.sqrt(np.arange(1,CAP))/SIGMA*((a[:,:-1]**2).T@g)])
    return np.array(L),np.array(D)


def operators(ids,x,rule,b):
    d=ids.shape[1]
    L,D=quadrature(d,rule,b)
    index={tuple(a):i for i,a in enumerate(ids)}
    lo,hi,l,h,F=[],[],[],[],[]
    for i,unit in enumerate(np.eye(d,dtype=int)):
        a=np.array([index.get(tuple(z),-1) for z in ids-unit])
        c=np.array([index.get(tuple(z),-1) for z in ids+unit])
        lo.append(np.maximum(a,0))
        hi.append(np.maximum(c,0))
        l.append((a>=0)*L[i,ids[:,i]])
        h.append((c>=0)*L[i,np.minimum(ids[:,i]+1,CAP-1)])
        F.append((a>=0)*D[i,ids[:,i]])
    return tuple(map(np.asarray,(ids,np.array(lo),np.array(hi),np.array(l),np.array(h),np.array(F),
                                 cold.cardinal(x,x)[1],w.harmonic(d,x))))


def basis(ids,v):
    return prod(axis5(trial(v)[:,ii],i,len(ids.T)) for i,ii in enumerate(ids.T)).reshape(v**len(ids.T),-1)


def axis5(z,i,d):
    return z.reshape((1,)*i+(len(z),)+(1,)*(d-i-1)+(z.shape[1],))


def moment(h,t,ids):
    a=[j.ones_like(h),h/SIGMA]
    for k in range(1,CAP-1):
        a.append(((h/SIGMA)*a[-1]+j.sqrt(k)*((t/SIGMA)**2-1)*a[-2])/j.sqrt(k+1))
    c=j.stack(a)*((j.arange(CAP)%2)==0)
    return j.prod(c[ids],axis=-1)


def evolve(z,ops,frames,steps=NSTEPS):
    ids,lo,hi,L,H,D,B,Z=ops
    d=ids.shape[1]
    x=len(B)
    k,h,t,c=w.params(z)
    base=moment(h,t,ids)
    init=(c@Z).real.reshape((x,)*d+(1,))*base
    grad=w.grad(d,x,k)
    dt=w.T/(4*steps)
    def rhs(a):
        fields=w.electric(a[...,0],grad)
        r=0.
        for i in range(d):
            # Weak Fourier differentiation and Hermite streaming recurrence.
            dx=j.moveaxis(j.tensordot(B,a,axes=(1,i)),0,i)
            r-=k*(dx[...,lo[i]]*L[i]+dx[...,hi[i]]*H[i])
            r-=fields[i][...,None]*D[i]*(a[...,lo[i]]+base[lo[i]])
        return dt*r
    def advance(_,a):
        u=rhs(a)
        v=rhs(a+.5*u)
        g=rhs(a+.5*v)
        return a+(u+2*v+2*g+rhs(a+g))/6
    def chunk(a,_):
        a=jax.lax.fori_loop(0,steps*(4//frames),advance,a)
        return a,a
    return jax.lax.scan(chunk,init,None,length=frames)[1]


def interpolate(y,P,d):
    if P.shape[0]==P.shape[1]: return y
    for i in range(d):
        y=j.moveaxis(j.tensordot(P,y,axes=(1,1+i)),0,1+i)
    return y


def decode(a,P,V):
    d=a.ndim-2
    v=round(len(V)**(1/d))
    z=interpolate(a,P,d)
    return (z@V.T).reshape(z.shape[:-1]+(v,)*d)


def common(rho,k,P,d):
    fields=w.grad(d,len(P),k)
    r=interpolate(rho,P,d)
    def energy(f):
        return sum(j.mean(g*g) for g in w.electric(f,fields))/2
    return r,jax.vmap(energy)(r)


def observables(y,z,P):
    d=(y.ndim-1)//2
    rho=y.sum(tuple(range(1+d,y.ndim)))*(12/y.shape[-1])**d
    return common(rho,w.params(z)[0],P,d)


def metrics(y,ref):
    # normalized peak absolute-in-time error
    return j.stack([j.linalg.norm((a-b).reshape(4,-1),axis=-1).max()/j.linalg.norm(b.reshape(4,-1),axis=-1).max()
                    for a,b in zip(y,ref)])


train_evolve=jax.jit(lambda z,o:evolve(z,o,4))
train_decode=jax.jit(decode)
