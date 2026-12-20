"""Same Landau initial wave on one to three position–velocity pairs."""
from functools import partial
from time import perf_counter
from math import prod
import numpy as np
import scipy.linalg as la
import jax
import jax.numpy as j
import schemes as g
import study as s
import physics as p
import beams
import neural
import cold
from diagnose import trunk

SIDES=(12,16,24)
WIDTHS=(8,16,24,32)
RULES=(40,64,96)
PRIMARY=(24,96)
MENU=[('FFT',4,48,64),('FFT',6,48,64),('Delta',4,48,64),('Delta',6,48,64),
      ('FD8',10,48,64),('Lin2',0,48,64),('Lin2',0,64,64),('Lin4',0,48,32)]


def axis(v,i,d):
    return v.reshape((1,)*i+(-1,)+(1,)*(d-i-1))


def marginal(v):
    return j.exp(-v*v/2)/j.sqrt(2*j.pi)


def H(n):
    return marginal(beams.axes(n)[1])


def background(d,m):
    return prod(axis(H(m),i,d) for i in range(d))


def initial(d,n,m,a,delta=False):
    wave=sum(axis(j.cos(beams.axes(n)[0]),i,d) for i in range(d))
    return ((0. if delta else 1.)+a*wave).reshape((n,)*d+(1,)*d)*background(d,m)


def drift(f,phase,d):
    axes=tuple(range(d))
    return j.fft.irfftn(j.fft.rfftn(f,axes=axes)*phase,axes=axes)


@partial(jax.jit,static_argnames=('d','n','m','method'))
def encode(d,n,m,method,a,k,steps):
    fd=method=='FD8'
    h,l=g.symbols(n,fd)
    dt=16./steps
    w=j.exp(-.5j*dt*k*h[:,None]*beams.axes(m)[1])
    P=prod((w[:n//2+1] if i==d-1 else w).reshape((1,)*i+(-1,)+(1,)*(d-1)+(m,)+(1,)*(d-i-1))
           for i in range(d))
    lap=sum(axis(l,i,d) for i in range(d)).at[(0,)*d].set(1.)
    grad=tuple(1j*axis(h,i,d)/(k*lap) for i in range(d))
    b=2j*j.pi/12*dt*g.symbols(m,fd)[0]
    return drift(initial(d,n,m,a,method=='Delta'),P,d),(P,grad,b,dt)


@partial(jax.jit,static_argnames=('d','delta','frames'))
def solve(d,delta,frames,f,op,count):
    P,grad,b,dt=op
    full=P*P
    axes=tuple(range(d,2*d))
    n,m=len(f),f.shape[-1]
    v=beams.axes(m)[1]
    def step(_,y):
        rho=j.fft.fftn(j.sum(y,axis=axes)*(12/m)**d)
        fields=[j.fft.ifftn(g*rho).real[...,None] for g in grad]
        def shape(t,i):
            return t.reshape((n,)*d+(1,)*i+(-1,)+(1,)*(d-i-1))
        q=j.fft.rfftn(y,axes=axes)
        for i,E in enumerate(fields):
            q=q*shape(j.exp(E*(b[:m//2+1] if i==d-1 else b)),i)
        z=j.fft.irfftn(q,axes=axes)
        if delta:
            def shift(E):
                u=v+dt*E
                return marginal(u-12*j.floor((u+6)/12))
            z=z+(prod(shape(shift(E),i) for i,E in enumerate(fields))-background(d,m))
        return drift(z,full,d)
    def block(y,_):
        q=jax.lax.fori_loop(0,count,step,y)
        return q,drift(q,j.conj(P),d)
    return jax.lax.scan(block,f,None,length=frames)[1]


def truth(d,x,v,steps,a,k,frames=4):
    seed,ops=encode(d,x,v,'FFT',a,k,steps)
    return solve(d,False,frames,seed,ops,steps//frames)


@jax.jit
def project(y,P,Q,F,G):
    d=(y.ndim-1)//2
    def one(f):
        a=f-F
        for A in [P]*d+[Q]*d:
            a=j.tensordot(a,A,axes=(0,1)) if len(A)!=A.shape[1] else j.moveaxis(a,0,-1)
        return a+G
    return jax.lax.map(one,y)


def transfer(d,x,v,u,m,mode):
    return jax.device_put((cold.cardinal(x,u)[0],cold.cardinal(v,m)[0],
            background(d,v) if mode=='ref' else 0.,background(d,m) if mode!='FFT' else 0.))


def space(z):
    return np.stack([np.ones_like(z),np.sqrt(2)*np.cos(z),np.sqrt(2)*np.cos(2*z),
                     np.sqrt(2)*np.sin(z),np.sqrt(2)*np.sin(2*z)],1)


def fit(w):
    X=space(np.arange(16)*2*np.pi/16)
    Z=np.asarray(trunk(w,64))
    V,R=la.qr(Z,mode='economic')
    data=[]
    for a,k in p.cases('L',False):
        f=np.concatenate((np.asarray(initial(1,16,64,a))[None],np.asarray(truth(1,16,64,512,a,k,32))))
        h=f-np.asarray(H(64))
        h/=np.linalg.norm(h,axis=(1,2),keepdims=True)
        data.append(X.T@h@V/4)
    data=np.concatenate(data).reshape(330,-1)
    _,spec,vt=la.svd(data,full_matrices=False)
    core=(vt[:32].reshape(32,5,40)@la.inv(R).T)*8
    return Z,core,spec,data


def assemble(Z,core,width,b):
    # Marginal weak form with shifted samples and QR-compressed Fourier tests.
    v0=np.arange(64)*12/64-6
    base=core[:width]@Z.T
    A=(base@neural.fourier(v0)[0]/64).reshape(width,-1).T
    power=A*A
    ids=np.argsort(-power.sum(1),kind='stable')
    coverage=np.cumsum(power[ids],0).min(1)
    M=max(4*width,4*((np.flatnonzero(coverage>=.98)[0]+4)//4))
    z=(np.arange(7)+.375)*2*np.pi/7
    v=(np.arange(b)+.375)*12/b-6
    G,D=neural.fourier(v)
    X=space(z)
    dX=X[:,[0,3,4,1,2]]*np.array([0,-1,-2,1,2])
    V=base@cold.cardinal(64,b,.375)[0].T
    tested=(V@G/b).reshape(width,-1).T[ids[:M]]
    Q,R=la.qr(tested,mode='economic')
    P=np.zeros((width,5*64))
    P[:,ids[:M]]=la.solve_triangular(R,Q.T)
    P=P.reshape(width,5,64)
    T=X@P@G.T
    dx=dX@P@G.T
    dv=X@P@D.T
    W=X@V
    E=dX@(12*V.mean(2)/np.array([1,1,4,1,4])).T
    F=np.exp(-v*v/2)/np.sqrt(2*np.pi)
    cold0=np.zeros((width,2))
    cold0[:,1]=np.mean(T*np.cos(z)[None,:,None]*F,axis=(1,2))
    L=np.einsum('ixv,jxv,v->ij',dx,W,v)/(7*b)
    J=-np.einsum('ixv,xj,v->ij',dv,E,F)/(7*b)
    quad=-np.einsum('ixv,jxv,xk->ijk',dv,W,E,optimize=True)/(7*b)
    return jax.device_put((cold0,L,J,quad)),dict(M=M,m=7*b,coverage=coverage[M-1])


def extend(h,H,d):
    n=len(H)
    z=[axis(H,d+i,2*d) for i in range(d)]
    return prod(z)+sum(h.reshape((1,)*i+(n,)+(1,)*(d-1)+(n,)+(1,)*(d-i-1))*
                       prod(z[:i]+z[i+1:]) for i in range(d))


@partial(jax.jit,static_argnames=('d',))
def decode(d,C,X,Z,P,core,F):
    V=P@Z
    return jax.lax.map(lambda c:extend(X@j.tensordot(c,core,axes=1)@V.T,F,d),C)


@partial(jax.jit,static_argnames=('d',))
def linear_decode(d,C,P,F,z):
    def one(c):
        h=j.real(z[:,None]*(P@c))
        return extend(h,F,d)
    return jax.lax.map(one,C)


def query(d,n,spec,a,k,bank):
    arm,x,v,steps=spec
    if arm=='Bank':
        Z,core,ops=bank
        tab=jax.device_put((space(np.arange(n)*2*np.pi/n),Z,cold.cardinal(64,n)[0],core[:PRIMARY[0]],H(n)))
        init=lambda:cold.encode(ops[0],a)
        advance=lambda c:s.march(ops[1:],c,k,steps)
        output=lambda t:decode(d,t[0],*tab)
    elif arm.startswith('Lin'):
        fourth=arm=='Lin4'
        tab=jax.device_put((cold.cardinal(v,n)[0],H(n),j.exp(1j*beams.axes(n)[0])))
        init=lambda:g.linear_init('L',v,fourth,a,k,16./steps)
        advance=lambda st:g.linear_steps(fourth,4,*st,steps//4)
        output=lambda C:linear_decode(d,C,*tab)
    else:
        init=lambda:encode(d,x,v,arm,a,k,steps)
        advance=lambda st:solve(d,arm=='Delta',4,*st,steps//4)
        tab=transfer(d,x,v,n,n,'Delta' if arm=='Delta' else 'FFT')
        output=lambda y:project(y,*tab) if (x,v)!=(n,n) or arm=='Delta' else y
    def invoke():
        start=perf_counter()
        z=jax.block_until_ready(init())
        a1=perf_counter()
        y=jax.block_until_ready(advance(z))
        a2=perf_counter()
        f=output(y).block_until_ready()
        end=perf_counter()
        if arm=='Bank': assert float(y[1])<=1e-10
        return [end-start,a1-start,a2-a1,end-a2],f,y[0] if arm=='Bank' else y if arm.startswith('Lin') else None
    return invoke


@jax.jit
def evidence(y,ref,F):
    d=(y.ndim-1)//2
    axes=tuple(range(2,2*d+1))
    def norm(x): return j.sqrt(j.sum(x*x,axis=(1,)+axes))
    err=norm(y-ref)
    e=j.stack([err/norm(ref-F),err/norm(ref)],1)
    blocks=j.stack([j.sum(v*v,axis=axes) for v in [y-ref,ref-F,ref]],1)
    # Marginal along x1 and all other coordinates integrated out.
    wave=2*12**d*j.fft.fft(y.mean(axis=axes),axis=1,norm='forward')[:,1].real
    sample=y[(slice(None),)+(slice(None,None,max(1,y.shape[1]//4)),)*(2*d)]
    return e,blocks,wave,sample


@jax.jit
def project_wave(y,F,h):
    d=(y.ndim-1)//2
    a=y-F
    result=0.
    for i in range(d):
        z=a.sum(axis=tuple(j+1 for j in range(d) if j!=i))
        # z has shape time, position i, velocities
        for q in reversed(range(d)):
            if q!=i: z=j.tensordot(z,h,axes=(2+q,0))
        result=result+z
    return result,j.sum(a*a,axis=tuple(range(1,y.ndim)))


def residual(h,proj,amp,H,d):
    q=len(H)*(H@H)
    norm=d*q**(d-1)*np.sum(h*h,axis=(1,2))
    norm+=d*(d-1)*q**(d-2)*np.sum(h*H,axis=(1,2))**2
    return np.sqrt(np.maximum(0,1+(norm-2*np.sum(h*proj,axis=(1,2)))/amp))


def measure(d,n,invoke,y,archive,key):
    invoke()
    times=[]
    F=background(d,n)
    for rep in range(3):
        s.burn()
        t,f,C=invoke()
        e,b,w,sm=jax.device_get(evidence(f,y,F))
        times.append(t)
        if rep==0:
            archive[key+'_blocks']=b
            archive[key+'_wave']=w
            archive[key+'_sample']=sm
            if C is not None: archive[key+'_C']=np.asarray(C)
        else:
            np.testing.assert_allclose(b,archive[key+'_blocks'],rtol=1e-11,atol=1e-14)
            np.testing.assert_allclose(sm,archive[key+'_sample'],atol=1e-13)
        del f
    return dict(times=times,error=e,wave=w)


def ladder(n):
    return [('Bank',n,n,512)]+[(m,n,n,64) for m in ('FFT','Delta','FD8')]+MENU


def run(r,w):
    Z,core,spec,data=fit(w)
    ops={}
    settings={}
    for width in WIDTHS:
        for b in RULES:
            ops[width,b],settings[f'{width}_{b}']=assemble(Z,core,width,b)
    np.savez_compressed(p.OUT/'readout.npz',Z=Z,core=core,spectrum=spec,coordinates=data)
    r.update(seeds=dict(train=2026121801,net=20261218,test=2026121975),train=p.cases('L',False),
             family='L',T=16.,frames=4,settings=settings,steps=512,width=24,rule=96,
             reference=[6,48,1024],fine=[8,64],mesh=SIDES,dimensions=[2,4,6],
             menu={str(n):ladder(n) for n in SIDES})
    params=np.random.default_rng(r['seeds']['test']).uniform(*p.KINDS['L'][1:3],(4,2))
    assert len(set(map(tuple,np.vstack([params,r['train'],s.cohort(dict(family='L',**s.plan('L')))]).round(12))))==18
    r.update(params=params)
    for i,(a,k) in enumerate(params):
        dct={}
        for key,system in ops.items():
            C,res,_=neural.evolve(system,a,k,512,1e-10)
            if np.isfinite(C).all() and float(res)<=1e-10:
                dct[f'w{key[0]}_{key[1]}']=np.asarray(C)
        assert 'w24_96' in dct
        np.savez(p.OUT/f'sweep{i}.npz',**dct)
        for d in (1,2,3):
            y=truth(d,*r['reference'],a,k)
            row=dict(case=i,pairs=d,checks={},panels={})
            audit={}
            for label,x,v,t in [('fine',8,64,1024),('half',6,48,512)]:
                f=truth(d,x,v,t,a,k)
                A=project(y,*transfer(d,6,48,x,v,'ref')) if label=='fine' else y
                u,z=(A,f) if label=='fine' else (f,A)
                e,b,w,_=jax.device_get(evidence(u,z,background(d,v)))
                row['checks'][label]=e
                audit[label]=b
                del f,A,u,z
            np.savez_compressed(p.OUT/f'ref{i}d{d}.npz',**audit)
            for n in SIDES:
                dest=project(y,*transfer(d,6,48,n,n,'ref'))
                pr,amp=jax.device_get(project_wave(dest,background(d,n),H(n)))
                store=dict(proj=pr,amp=amp)
                scores={}
                X=space(np.arange(n)*2*np.pi/n)
                V=cold.cardinal(64,n)[0]@Z
                for tag,C in dct.items():
                    h=X@np.tensordot(C,core[:C.shape[1]],axes=1)@V.T
                    scores[tag]=residual(h,pr,amp,np.asarray(H(n)),d)
                cells={}
                for spec in ladder(n):
                    tag='_'.join(map(str,spec))
                    invoke=query(d,n,spec,a,k,(Z,core,ops[PRIMARY]))
                    cells[tag]=measure(d,n,invoke,dest,store,tag)
                    del invoke
                row['panels'][str(n)]=dict(scores=scores,cells=cells)
                np.savez_compressed(p.OUT/f'c{i}d{d}n{n}.npz',**store)
                print(i,d,n,max(scores['w24_96']),flush=True)
                del dest
            r['rows'].append(row)
            del y
