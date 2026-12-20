"""Broad-family matched solver services. No test data at module load."""
from functools import partial
from time import perf_counter
from pathlib import Path
import json
import jax
import jax.numpy as j
import numpy as np
import wider as w
import wide_train as t
import velocity_bank as b
import pod_velocity as pod
import study
import cold
from physics import OUT

N=t.N
BANKS=('Tensor','Sobol')
METHODS=['FFT','FFT4','Delta','Delta4','Real']
SERVICES=['state','common','dense']


def bundle(d,spec,bank=None,memory=None):
    method,x,v,bits=spec
    f=np.float64 if bits==64 else np.float32
    def cast(a):return a.astype((np.complex128 if bits==64 else np.complex64) if np.iscomplexobj(a) else f)
    P=cast(cold.cardinal(N if method=='Lin' else x,N)[0])
    if method in BANKS:
        Q,count=bank
        return pod.factors(d,Q,x,v,method,count),P,pod.decoder(Q,N,v)
    V=cast(cold.cardinal(v,N)[0])
    if method in t.LOOK:
        return memory,P,V
    if method=='Lin':
        return (cast(w.u.waves(d)[0]),cast(w.harmonic(d,N))),P,V
    return cast(w.harmonic(d,x)),P,V


def state(z,op,steps,spec,frames):
    method,x,v,bits=spec
    if method in BANKS:return pod.evolve(z,op,frames)
    if method in t.LOOK:
        data,table=op[:2]
        vals=table[:,-1:] if frames==1 else table
        return j.tensordot(t.weights(z,data,method),vals,axes=1)
    if method=='Lin':return w.lin(z,v,steps,frames,op[0])
    return w.grid(z,op,v,steps,frames,method)


def output(z,h,args,spec,service):
    method,x,v,bits=spec
    op,P,V=args
    d=(len(z)-4)//4
    if service=='common':
        k=w.params(z)[0]
        if method in BANKS:return pod.common(h,k,P)
        if method in t.LOOK:return b.observables(h,z,P)
        if method=='Lin':
            rho=(h.sum(-1)*(12/v)**d@op[1]).real.reshape((4,)+(N,)*d)
            return b.common(rho,k,P,d)
        return b.observables(h,z,P)
    if method in BANKS:return pod.dense(h,P,V)+w.bg(z,N)
    if method=='Lin':
        h=w.lin_dense(h,op[1],d,v)
    return w.dm.project(h,P,V,0.,w.bg(z,N))


def call(z,args,steps,spec,service):
    if spec[0] in t.LOOK and service=='common':
        data,table,rho=args[0]
        return b.common(j.tensordot(t.weights(z,data,spec[0]),rho,axes=1),w.params(z)[0],args[1],(len(z)-4)//4)
    h=state(z,args[0],steps,spec,1 if service=='state' else 4)
    if service=='state':return h
    if service=='check':
        return output(z,h,args,spec,'dense'),output(z,h,args,spec,'common')
    return output(z,h,args,spec,service)


@partial(jax.jit,static_argnames=('spec','service'))
def batched(z,args,steps,spec,service):
    return jax.vmap(lambda a:call(a,args,steps,spec,service))(z)


def errors(y,c,z,ref,obs):
    d=(len(z)-4)//4
    h=y.astype(j.float64)-w.bg(z.astype(j.float64),N)
    blocks=w.blocks(h,ref)
    e=j.sqrt(blocks[:,0].sum(1)/blocks[:,1].sum(1))
    common=b.metrics(c,obs)
    raw=h[(slice(None),)+(slice(None,None,6),)*(d*2)]
    return j.concatenate((e,common)),blocks,raw


assess=jax.jit(errors)

