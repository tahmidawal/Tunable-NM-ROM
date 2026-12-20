"""Warm, coupled counterstreams. Transfer only departures from equilibrium."""
from functools import partial
from time import perf_counter
from math import prod
import numpy as np
import jax
import jax.numpy as j
import dimensions as dm
import oblique as ob
import physics as p
import study as s
import beams
import cold
import real

T=1.2
FRAMES=4
REF=(16,24,64)
FINE=(20,32)


def waves(d):
    u=np.eye(d,dtype=int)
    q=np.vstack((u,2*u[0],u[:-1]+u[1:]))
    c=np.where((q*q).sum(1)==1,1.,.55)
    return q,c/c.sum()*np.exp(.37j*np.arange(len(q)))


def shape(d,n):
    q,c=waves(d)
    z=np.indices((n,)*d).reshape(d,-1)
    return (c@np.exp(2j*np.pi/n*(q@z))).real.reshape((n,)*d)


def marginal(v,xp=j):
    return sum(xp.exp(-.5*((v-u)/.8)**2) for u in (-1,1))/(1.6*np.sqrt(2*np.pi))


def background(d,v,xp=j):
    h=marginal(xp.arange(v)*12/v-6,xp)
    return prod(dm.axis(h,i,d) for i in range(d))


@partial(jax.jit,static_argnames=('delta',))
def initial(X,F,a,delta=False):
    return ((0. if delta else 1.)+a*X).reshape(X.shape+(1,)*X.ndim)*F


def reference(d,x,v,t,param,frames=FRAMES):
    a,k=param
    y=initial(shape(d,x),background(d,v),a)
    return dm.solve(d,False,frames,*ob.operators(y,k,T/t,'FFT'),t//frames)


def transfer(d,x,v,n,m):
    return jax.device_put((cold.cardinal(x,n)[0],cold.cardinal(v,m)[0],background(d,v),background(d,m)))


def lift(y,n,m):
    return dm.project(y,*transfer((y.ndim-1)//2,len(y[0]),y.shape[-1],n,m))


def modes(d,x):
    q,_=waves(d)
    # Include mean, second harmonic of the doubled wave, and a mixed sum.
    extra=np.stack([np.zeros(d,int),2*q[d],q[0]+q[-1]])
    z=np.indices((x,)*d).reshape(d,-1)
    return np.exp(-2j*np.pi/x*(np.vstack((q,extra))@z))


@jax.jit
def energies(y,F,P):
    def one(f):
        z=(f-F).reshape(P.shape[1],-1)
        h=P@z/P.shape[1]
        return j.sum(z*z)/P.shape[1],j.sum(abs(h)**2,1),h[:,::max(1,h.shape[1]//64)]
    return jax.lax.map(one,y)


def physics(y,d,save):
    x=y.shape[1]
    A,B,C=jax.device_get(energies(y,background(d,y.shape[-1]),modes(d,x)))
    save.update(total=A,harm=B,signal=C)
    return dict(outside=1-2*B[:,:-3].sum(1)/A,mean=B[:,-3]/A,
                harmonic=2*B[:,-2]/A,mixed=2*B[:,-1]/A)


def check(y,ref,d,save,key):
    e,b,w,sm=jax.device_get(dm.evidence(y,ref,background(d,ref.shape[-1])))
    save[key+'blocks']=b
    save[key+'sample']=sm
    save[key+'wave']=w
    return e


def pilot(r):
    params=[[.84,.39],[.9,.35]]
    r.update(family='warm',params=params,T=T,frames=FRAMES,seeds={},width=None,
             mesh=[REF,FINE],reference=REF,steps=REF[-1])
    for d in (1,2,3):
        for i,param in enumerate(params):
            save={}
            a=perf_counter()
            y=reference(d,*REF,param).block_until_ready()
            row=dict(d=d,i=i,seconds=perf_counter()-a,**physics(y,d,save))
            print(d,i,'outside',row['outside'],'mean',row['mean'],row['seconds'],flush=True)
            for name,x,v,t in [('half',16,24,32),('coarse',12,24,64),('velocity',16,20,64),('fine',20,32,64)]:
                z=reference(d,x,v,t,param)
                if name=='fine': u,b=lift(y,x,v),z
                else: u,b=lift(z,16,24) if name!='half' else z,y
                row[name]=check(u,b,d,save,name)
                print(d,i,name,row[name][:,0],flush=True)
                del z,u,b
            np.savez_compressed(p.OUT/f'd{d}c{i}.npz',**save)
            r['rows'].append(row)
            del y


def run(r,w):
    if r['panel']=='pilotL': pilot(r)
    else:
        import warm
        warm.run(r)
