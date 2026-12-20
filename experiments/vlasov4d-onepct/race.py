"""Paired final-state and four-output benchmarks for coupled counterstreams."""
from functools import partial
from math import prod
from time import perf_counter
import subprocess
import numpy as np
import jax
import jax.numpy as j
import dimensions as dm
import beams
import cold
import study as s
import real
import oblique as ob
import nonlinear as u
import warm as w
import physics as p


GRID=('FFT','Delta','Real','Rank')
RANK=48
RSEED=2026122360


@partial(jax.jit,static_argnames=('method',))
def initialize(method,X,F,a,k,dt):
    f=u.initial(X,F,a,method=='Delta')
    return real.init(f,k,dt) if method=='Real' else ob.operators(f,k,dt,'FFT')


@partial(jax.jit,static_argnames=('frames','method'))
def march(method,frames,f,op,count,omega):
    # Spectral splitting in the half-step frame, following dimensions.solve.
    if method=='Real': return real.solve(frames,f,op,count)
    d=f.ndim//2
    P,grad,b,dt=op
    full=P*P
    axes=tuple(range(d,2*d))
    n,m=len(f),f.shape[-1]
    v=beams.axes(m)[1]
    F=u.background(d,m)
    def step(_,y):
        rho=j.fft.fftn(j.sum(y,axis=axes)*(12/m)**d)
        fields=[j.fft.ifftn(g*rho).real[...,None] for g in grad]
        def shape(t,i):
            return t.reshape((n,)*d+(1,)*i+(-1,)+(1,)*(d-i-1))
        q=j.fft.rfftn(y,axes=axes)
        for i,E in enumerate(fields):
            q=q*shape(j.exp(E*(b[:m//2+1] if i==d-1 else b)),i)
        z=j.fft.irfftn(q,axes=axes)
        if method=='Delta':
            def shift(E):
                t=v+dt*E
                return u.marginal(t-12*j.floor((t+6)/12))
            z=z+(prod(shape(shift(E),i) for i,E in enumerate(fields))-F)
        z=dm.drift(z,full,d)
        if method=='Rank':
            # Fixed sketch, one power iteration, truncate after every complete split.
            h=(z-F).reshape(n**d,-1)
            def basis(A): return j.linalg.qr(A,mode='reduced')[0]
            Q=basis(h@omega)
            Q=basis(h@basis(h.T@Q))
            z=(Q@(Q.T@h)).reshape(f.shape)+F
        return z
    def block(y,_):
        q=jax.lax.fori_loop(0,count,step,y)
        return q,dm.drift(q,j.conj(P),d)
    return jax.lax.scan(block,f,None,length=frames)[1]


@jax.jit
def lin_init(F,Q,c,a,k,dt):
    d=F.ndim
    m=len(F)
    v=beams.axes(m)[1]
    H=u.marginal(v)
    D=j.fft.ifft(j.fft.fft(H)*(2j*j.pi/12)*beams.frequencies(m)).real
    A=[Q[:,i].reshape((len(Q),)+(1,)*d) for i in range(d)]
    dot=sum(A[i]*dm.axis(v,i,d) for i in range(d))
    deriv=sum(A[i]*prod(dm.axis(D if l==i else H,l,d) for l in range(d)) for i in range(d))
    b=1j*dt*deriv.reshape(len(Q),-1)*(12/m)**d/(k*j.sum(Q*Q,axis=1,keepdims=True))
    half=j.exp(-.5j*dt*k*dot.reshape(len(Q),-1))
    return (a*c)[:,None]*F.ravel()*half,(half,b)


@partial(jax.jit,static_argnames=('frames',))
def linear(frames,z,op,count):
    half,b=op
    def step(_,y):
        return (y+b*j.sum(y,axis=1,keepdims=True))*half**2
    def block(y,_):
        h=jax.lax.fori_loop(0,count,step,y)
        return h,h*j.conj(half)
    return jax.lax.scan(block,z,None,length=frames)[1]


@jax.jit
def linear_output(C,P,X,F):
    d=F.ndim
    def one(c):
        h=j.concatenate([c.real,-c.imag]).reshape((2*len(c),)+(P.shape[1],)*d)
        if P.shape[1]!=len(P):
            for _ in range(d): h=j.tensordot(h,P,axes=(-d,1))
        return (X@h.reshape(2*len(c),-1)).reshape(F.shape*2)+F
    return jax.lax.map(one,C)


@jax.jit
def dense(c,X,V,C,F):
    z=j.tensordot(c,C,axes=1)
    return jax.lax.map(lambda m: (X@m@V.T).reshape(F.shape*2)+F,z)


def sketch(method,d,x,v):
    if method!='Rank': return None
    return np.random.default_rng(RSEED+d).normal(size=(v**d,min(RANK,x**d,v**d)))


def plan(spec,n,d,param,bank,frames):
    a,k=param
    method,x,v,t=spec
    G=u.background(d,n)
    if method in ('Tensor','Sparse'):
        c,L,J,H=jax.device_put(tuple(bank[method+i] for i in ('init','L','J','H')))
        X,V,C=jax.device_put((w.tables(bank['X'],d,n),w.tables(bank['V'],d,n),bank['core'][:len(c)]))
        return lambda:c*a,lambda y:w.advance(y,L,J,H,k,frames),lambda z:dense(z,X,V,C,G)
    F=u.background(d,v)
    if method=='Lin':
        q,c=u.waves(d)
        Z=np.exp(2j*np.pi/n*(q@np.indices((n,)*d).reshape(d,-1)))
        Q,c,U,V=jax.device_put((q,c,np.c_[Z.real.T,Z.imag.T],cold.cardinal(v,n)[0]))
        return (lambda:lin_init(F,Q,c,a,k,u.T/t),
                lambda y:linear(frames,*y,t//frames),lambda z:linear_output(z,V,U,G))
    X,omega=jax.device_put((u.shape(d,x),sketch(method,d,x,v)))
    if x==v==n and method!='Delta':
        output=lambda z:z
    else:
        P,Q,H,B=u.transfer(d,x,v,n,n)
        if method=='Delta': H=0.
        output=lambda z:dm.project(z,P,Q,H,B)
    return (lambda:initialize(method,X,F,a,k,u.T/t),
            lambda y:march(method,frames,*y,t//frames,omega),output)


def limit(r):
    # Do not allocate candidate fields. Measure actual XLA buffer assignments.
    size=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits']).splitlines()[0])
    r.update(mesh=[],family='warm',params=w.params(1,'dev')[:2],d=3,T=u.T,steps=8,width=None,
             seeds=w.seeds(1),memory=size*2**20)
    def memory(comp):
        z=comp.memory_analysis()
        return [z.argument_size_in_bytes,z.output_size_in_bytes,z.temp_size_in_bytes,z.alias_size_in_bytes]
    for side in (30,32,34):
        cfg={"xla_gpu_autotune_level":0} if side==34 else None
        r['mesh'].append(side)
        X=jax.ShapeDtypeStruct((side,)*3,j.float64)
        for name in GRID:
            args=(name,X,X,.87,.36,u.T/8)
            f,op=jax.eval_shape(partial(initialize,name),*args[1:])
            init=memory(initialize.lower(*args).compile(compiler_options=cfg))
            omega=jax.ShapeDtypeStruct((side**3,RANK),j.float64) if name=='Rank' else None
            cost=memory(march.lower(name,4,f,op,2,omega).compile(compiler_options=cfg))
            row=dict(side=side,method=name,init=init,march=cost,
                     peak=max(sum(t[:3])-t[3] for t in (init,cost)))
            r['rows'].append(row)
            print(name,side,row['peak']/1e9,flush=True)
    side=max(n for n in r['mesh'] if max(80*n**6,max(a['peak'] for a in r['rows'] if a['side']==n))<=.85*r['memory'])
    r['actual']=side
    r['open']=w.params(3,'dev')[:2]
    for method in GRID:
        for i,param in enumerate(r['open']):
            enc,step,out=plan((method,side,side,8),side,3,param,None,4)
            y=out(step(enc())).block_until_ready()
            sub=np.asarray(y[(slice(None),)+(slice(None,None,side//4),)*6])
            np.savez(p.OUT/f'{method}{i}.npz',sample=sub,norm=np.linalg.norm(sub.reshape(4,-1),axis=1))
            print(method,i,side,'allocated',flush=True)
            del enc,step,out,y
    # Exercise the compiled scheme on small open cases with a second implementation.
    for i,param in enumerate(r['params']):
        enc,step,out=plan(('FFT',12,16,8),12,1,param,None,4)
        h=step(enc())
        ref=u.reference(1,12,16,8,param)
        np.savez(p.OUT/f'proof{i}.npz',solver=np.asarray(h),ref=np.asarray(ref))


def run(r):
    if r['panel']=='limitL': limit(r)
    else: benchmark(r)
