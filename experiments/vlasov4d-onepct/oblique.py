"""Learning and evaluation with oblique spatial modes and full velocity tensors."""
from functools import partial
from math import prod
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.linalg as la
import jax
import jax.numpy as j
import beams
import study as s
import physics as p
import schemes as g
import dimensions as dm
import cold
import real
import long_fit

SIDES=dm.SIDES
RULES=(6,8,10,12,14,16,18,20,24,28,32,40,48)
REF=(6,24,256)
FINE=(8,32)
TRAIN=(6,24,128)
DIMS=(1,2,3)
T=3.
ARMS=('FFT','Delta','FD8','Real')


def seeds(d):
    return dict(train=2026122100+d,dev=2026122110+d,test=2026122120+d,net=2026122130+d)


def cases(d,group):
    z=np.random.default_rng(seeds(d)[group]).random((16 if group=='train' else 4,1+2*d))
    z[:,0]=.48+.04*z[:,0]
    z[:,1:d+1]=(.0008+.0004*z[:,1:d+1])/np.sqrt(d)
    z[:,1+d:]*=2*np.pi
    return z


def waves(d):
    q=np.ones((d,d))
    for i in range(1,d): q[i,i]=-1
    return q


def spatial(d,n):
    angles=np.indices((n,)*d).reshape(d,-1).T@(waves(d).T*(2*np.pi/n))
    return np.c_[np.cos(angles),np.sin(angles)]


def coefs(param):
    k=param[0]
    a,phi=np.split(param[1:],2)
    return k/np.sqrt(len(a)),np.r_[a*np.cos(phi),-a*np.sin(phi)]


@partial(jax.jit,static_argnames=('d','n','m','delta'))
def initial(d,n,m,delta,X,c):
    return ((0. if delta else 1.)+X@c).reshape((n,)*d+(1,)*d)*dm.background(d,m)


@partial(jax.jit,static_argnames=('arm',))
def operators(y,k,dt,arm):
    d=y.ndim//2
    n,m=len(y),y.shape[-1]
    h,l=g.symbols(n,arm=='FD8')
    w=j.exp(-.5j*dt*k*h[:,None]*beams.axes(m)[1])
    P=prod((w[:n//2+1] if i==d-1 else w).reshape((1,)*i+(-1,)+(1,)*(d-1)+(m,)+(1,)*(d-i-1))
           for i in range(d))
    lap=sum(dm.axis(l,i,d) for i in range(d)).at[(0,)*d].set(1.)
    grad=tuple(1j*dm.axis(h,i,d)/(k*lap) for i in range(d))
    kick=2j*j.pi/12*dt*g.symbols(m,arm=='FD8')[0]
    return dm.drift(y,P,d),(P,grad,kick,dt)


def reference(d,x,v,t,param,frames=4):
    k,c=coefs(param)
    f=initial(d,x,v,False,spatial(d,x),c)
    y=dm.solve(d,False,frames,*operators(f,k,T/t,'FFT'),t//frames)
    return f,y


@jax.jit
def project(y,X,F):
    z=y-F
    g=z.reshape(len(y),len(X),-1)
    h=(2/len(X))*j.matmul(X.T,g)
    amp=j.sum(g*g,axis=(1,2))*2/len(X)
    rem=j.sum((g-X@h)**2,axis=(1,2))*2/len(X)
    return h,amp,rem


def tx(a,P,d):
    # Last d axes are velocity axes.
    for _ in range(d): a=np.tensordot(a,P,axes=(-d,0))
    return a


def train(d,quick=False):
    start=perf_counter()
    x,v,t=TRAIN
    fields=[]
    params=cases(d,'train')
    if quick: params=params[:6]
    for z in params:
        f,y=reference(d,x,v,64 if quick else t,z,16)
        h,amp,_=jax.device_get(project(j.concatenate([f[None],y]),spatial(d,x),dm.background(d,v)))
        fields.append(h/np.sqrt(amp)[:,None,None])
        del y,f
    data=np.concatenate(fields).reshape(-1,2*d,*([v]*d))
    end=perf_counter()
    cov=np.zeros((v,v))
    for i in range(d):
        a=np.moveaxis(data,2+i,0).reshape(v,-1)
        cov+=a@a.T
    weights={}
    V=np.asarray(long_fit.fit_axis(cov,12,seeds(d)['net'],'v',weights,epochs=4 if quick else 1000))
    codes=tx(data,V,d).reshape(len(data),-1)
    u,sig,vt=la.svd(codes,full_matrices=False)
    core=vt[:min(48,len(vt))].reshape(-1,2*d,*([12]*d))
    weights.update(core=core,V=V)
    finish=perf_counter()
    meta=dict(data_seconds=end-start,fit_seconds=finish-end,frames=len(data),
              values=len(data)*(x*v)**d,projected=data.size,codes=codes.size,train=params)
    return weights,meta,dict(codes=codes,spectrum=sig,cov=cov)


def basis(bank,d,b,shift=0.):
    Q=cold.cardinal(len(bank['V']),b,shift)[0]@bank['V']
    return tx(bank['core'],Q.T,d).reshape(len(bank['core']),2*d,-1)


def tensors(bank,d,b):
    # All shifted Fourier moments form a unitary change of rows. Compute
    # their inner products by Parseval, with weak derivative on the tests.
    V=basis(bank,d,b,.375)
    v=12*(np.arange(b)+.375)/b-6
    H=np.exp(-v**2/2)/np.sqrt(2*np.pi)
    h=np.fft.fftfreq(b,12/b)
    h[b//2]=0.
    D=np.fft.ifft(2j*np.pi*h*np.fft.fft(H)).real
    coords=np.indices((b,)*d).reshape(d,-1)
    F=np.prod(H[coords],axis=0)
    dot=waves(d)@v[coords]
    deriv=waves(d)@np.stack([D[coords[i]]*np.prod(H[np.delete(coords,i,0)],axis=0) for i in range(d)])
    W=V.reshape(len(V),-1).T
    R=np.concatenate((V[:,d:],-V[:,:d]),axis=1)
    drift=-np.tile(dot,(2,1))*R
    force=np.tile(deriv,(2,1))*R.mean(-1,keepdims=True)*(12**d/d)
    mass=W.T@W
    L=W.T@drift.reshape(len(V),-1).T
    J=W.T@force.reshape(len(V),-1).T
    A=V@F
    return mass,A,L,J


def reduced(parts,w):
    M,A,L,J=parts
    M=M[:w,:w]
    cond=np.sqrt(np.linalg.cond(M))
    if not np.isfinite(cond) or cond>=1e6: return None
    # Symmetric square root via Cholesky is the thin-QR R factor.
    try: R=la.cholesky(M)
    except la.LinAlgError: return None
    return tuple(la.cho_solve((R,False),q) for q in (A[:w],L[:w,:w],J[:w,:w]))


@jax.jit
def encode(A,c):
    return A@c


@jax.jit
def march(z,L,J,k):
    B=(T/256)*(k*L+J/k)
    I=j.eye(len(z))
    U=j.linalg.solve(I-B,I+B)
    def block(c,_):
        nextc=jax.lax.fori_loop(0,32,lambda i,x:U@x,c)
        return nextc,nextc
    return jax.lax.scan(block,z,None,length=4)[1]


def forecast(op,params):
    result=[]
    for param in params:
        k,c=coefs(param)
        result.append(np.asarray(march(encode(op[0],c),*op[1:],k)))
    return np.stack(result)


def sweep(d,bank,params,dev,quick=False,archive=None):
    begin=perf_counter()
    outbasis={n:basis(bank,d,n) for n in dev}
    parts={}
    trials={}
    minimum={}
    for w in range(2,len(bank['core'])+1,2):
        for b in RULES:
            if d*b**d<w: continue
            key=f'w{w}b{b}'
            if b not in parts: parts[b]=tensors(bank,d,b)
            op=reduced(parts[b],w)
            if op is None:
                trials[key]=None
                continue
            C=forecast(op,params)
            if not np.isfinite(C).all():
                trials[key]=None
                continue
            trial={}
            if archive is not None: archive[key]=C
            for n,(h,amp,rem) in dev.items():
                V=outbasis[n][:w]
                pred=(C@V.reshape(w,-1)).reshape(h.shape)
                e=np.sqrt((np.sum((pred-h)**2,axis=(2,3))+rem)/amp)
                trial[n]=e
                if e.max()<=.01: minimum.setdefault(n,(w,b))
            trials[key]=trial
            if all(np.max(a)<=.01 for a in trial.values()):
                bank.update(width=np.array(w),rule=np.array(b),A=op[0],L=op[1],J=op[2])
                return dict(choice=[w,b],minima=minimum,trials=trials,seconds=perf_counter()-begin),C
        print('sweep',d,w,len(trials),minimum,flush=True)
    return dict(choice=None,minima=minimum,trials=trials,seconds=perf_counter()-begin),None


def projections(d,params,sides):
    data={n:[] for n in sides}
    for param in params:
        _,y=reference(d,*REF,param)
        for n in sides:
            f=dm.project(y,*dm.transfer(d,*REF[:2],n,n,'ref'))
            data[n].append(jax.device_get(project(f,spatial(d,n),dm.background(d,n))))
            del f
        del y
    return {n:tuple(map(np.stack,zip(*vals))) for n,vals in data.items()}


def development(r):
    for d in DIMS:
        s.burn()
        bank,meta,training=train(d)
        print(d,meta,flush=True)
        params=cases(d,'dev')
        dev=projections(d,params,SIDES)
        archive={}
        study,C=sweep(d,bank,params,dev,archive=archive)
        np.savez_compressed(p.OUT/f'sweep{d}.npz',**archive)
        print('selected',d,study['choice'],flush=True)
        np.savez_compressed(p.OUT/f'bank{d}.npz',**bank)
        np.savez_compressed(p.OUT/f'fit{d}.npz',**training)
        for n,(h,amp,rem) in dev.items():
            np.savez_compressed(p.OUT/f'd{d}n{n}.npz',h=h,amp=amp,rem=rem)
        if C is not None: np.savez(p.OUT/f'coef{d}.npz',C=C)
        r['rows'].append(dict(d=d,params=params,meta=meta,**study))


def run(r,w):
    if r['panel']=='symL':
        return symmetry(r,w)
    r.update(family='oblique',T=T,frames=4,seeds={d:seeds(d) for d in DIMS},
             reference=REF,fine=FINE,training=TRAIN,mesh=SIDES,steps=128,
             dimensions=[2*d for d in DIMS],rules=RULES,net=dict(rank=12,updates=1000))
    if r['panel']=='obfitL': development(r)
    else: evaluation(r)
