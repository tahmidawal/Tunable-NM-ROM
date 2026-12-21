"""Dimension-specific learned coordinate tables and full nonlinear weak equations."""
from functools import partial
from math import prod
from time import perf_counter
import numpy as np
import scipy.linalg as la
from scipy.stats import qmc
import jax
import jax.numpy as j
import nonlinear as u
import physics as p
import study as s
import cold
import long_fit
from oblique import tx

REF={1:(32,40,64),2:(20,32,64),3:(16,24,64)}
FINE={1:(40,48),2:(24,40),3:(20,32)}
BOX=[[.862,.353],[.899,.370]]
WIDTHS=tuple(range(2,25,2))
TENSOR=(6,8,10,12,14,16,18,20,24,28,32,36,40,48)
SPARSE=tuple(2**k for k in range(10,23,2))


def seeds(d):
    return {name:2026122300+10*i+d for i,name in enumerate(['train','dev','test','net','pca','sobol'])}


def params(d,name):
    return np.random.default_rng(seeds(d)[name]).uniform(*BOX,(4 if name=='test' else 8,2))


def tables(z,d,b,shift=0.,length=2*np.pi,grad=False):
    n=round(len(z)**(1/d))
    P,D=cold.cardinal(n,b,shift,length)
    def expand(index):
        y=z.T.reshape(len(z.T),*([n]*d))
        for i in range(d):
            y=np.tensordot(y,(D if i==index else P).T,axes=(-d,0))
        return y.reshape(len(z.T),-1).T.copy()
    return (expand(None),[expand(i) for i in range(d)]) if grad else expand(None)


def fit(d,quick=False,caps=(96,128)):
    start=perf_counter()
    x,v,t=REF[d]
    nx,nv=x**d,v**d
    F=u.background(d,v)
    samples=[]
    training=params(d,'train')[:3 if quick else 8]
    for param in training:
        y=u.reference(d,x,v,t,param,8)
        z=j.concatenate([u.initial(u.shape(d,x),F,param[0])[None],y])
        h=(z-F).reshape(9,nx,nv)
        h=(h/j.linalg.norm(h,axis=(1,2),keepdims=True)).block_until_ready()
        samples.append(h)
        del z,y,h
    a=perf_counter()
    cov=sum(j.einsum('txv,tyv->xy',g,g) for g in samples)
    r=min(nx,caps[0])
    lam,X=la.eigh(np.asarray(cov),subset_by_index=(nx-r,nx-1))
    X=X[:,::-1].copy()
    data=np.concatenate([np.asarray(j.asarray(X.T)@g) for g in samples])
    del samples,cov
    unfolded=data.reshape(len(data),r,*([v]*d))
    cov=np.zeros((v,v))
    for i in range(d):
        z=np.moveaxis(unfolded,i+2,0).reshape(v,-1)
        cov+=z@z.T
    weights={}
    Q=np.asarray(long_fit.fit_axis(cov,20,seeds(d)['net'],'v',weights,epochs=3 if quick else 1000))
    projected=tx(unfolded,Q,d).reshape(len(data)*r,-1)
    l=min(caps[1],projected.shape[1])
    Y=j.asarray(projected)
    omega=np.random.default_rng(seeds(d)['pca']).normal(size=(len(Y),min(l+32,Y.shape[1])))
    B=Y.T@j.asarray(omega)
    B=Y.T@(Y@j.linalg.qr(B)[0])
    R=j.linalg.qr(B)[0]
    Z=np.asarray(Y@R)
    V0=np.asarray(R)@la.eigh(Z.T@Z)[1][:,::-1][:,:l]
    V=tx(V0.T.reshape(l,*([20]*d)),Q.T,d).reshape(l,nv).T.copy()
    codes=(projected@V0).reshape(len(data),r*l)
    _,spec,vt=la.svd(codes,full_matrices=False)
    C=vt[:24].reshape(-1,r,l)
    ids=np.argsort(-np.sum(vt[:24]**2,0),kind='stable')[:512]
    weights.update(X=X,V=V,core=C,ids=ids,Q=Q,V0=V0)
    info=dict(data_seconds=a-start,fit_seconds=perf_counter()-a,values=len(data)*nx*nv,
              frames=len(data),codes=codes.size,coverage=np.min(np.sum(vt[:24,ids]**2,1)))
    return weights,dict(codes=codes,spec=spec,spatial=lam,cov=cov),info


@jax.jit
def project(y,F,X,V):
    def one(f):
        h=(f-F).reshape(len(X),len(V))
        a=X.T@h@V
        return a,j.sum(h*h),j.sum((h-X@a@V.T)**2)
    return jax.lax.map(one,y)


def development(bank,d,parameters):
    x,v,t=REF[d]
    F=u.background(d,v)
    X,V=jax.device_put((bank['X'],bank['V']))
    data=[]
    for param in parameters:
        y=u.reference(d,x,v,t,param)
        data.append(jax.device_get(project(y,F,X,V)))
        del y
    return tuple(map(np.stack,zip(*data)))


def factors(bank,d,b):
    X,dx=tables(bank['X'],d,b,.375,grad=True)
    V,dv=tables(bank['V'],d,b,.375,12.,True)
    z=(np.arange(b)+.375)*2*np.pi/b
    v=12*(np.arange(b)+.375)/b-6
    coords=np.indices((b,)*d).reshape(d,-1)
    q,c=u.waves(d)
    wave=(c@np.exp(1j*(q@z[coords]))).real
    return X,dx,V,dv,v[coords],np.prod(u.marginal(v[coords],np),0),wave


def fields(C,X,avg,b,d):
    rho=(X@(C@avg).T).T.reshape((len(C),)+(b,)*d)*12**d
    axes=tuple(range(1,d+1))
    h=np.fft.fftfreq(b)*b
    lap=sum(u.dm.axis(h*h,i,d) for i in range(d))
    lap.flat[0]=1
    h[b//2]=0
    phi=1j*np.fft.fftn(rho,axes=axes)/lap
    return [np.fft.ifftn(phi*u.dm.axis(h,i,d),axes=axes).real.reshape(len(C),-1).T.copy() for i in range(d)]


def tensor(bank,d,b):
    C=bank['core']
    X,dx,V,dv,v,F,wave=factors(bank,d,b)
    E=fields(C,X,V.mean(0),b,d)
    ix,iv=np.unravel_index(bank['ids'],C.shape[1:])
    U=X[:,ix].T/len(X)
    W=V[:,iv].T/len(V)
    gx=U@X
    gv=W@V
    def prod3(A,B):
        return np.einsum('mi,rij,mj->mr',A,C,B,optimize=True)
    G=prod3(gx,gv)
    a0=(U@wave)*(W@F)
    L,J=np.zeros_like(G),np.zeros_like(G)
    H=np.zeros((len(ix),len(C),len(C)))
    for i in range(d):
        L+=prod3(dx[i][:,ix].T@X/len(X),W@(V*v[i,:,None]))
        D=dv[i][:,iv].T/len(V)
        J-=(U@E[i])*(D@F)[:,None]
        # Integral of test x field x spatial mode.
        A=(X.T[None]@(E[i].T[:,:,None]*X[None]))/len(X)
        CV=(C@(D@V).T).transpose(2,0,1)
        H-=CV@A[:,ix].transpose(1,2,0)
    return G,a0,L,J,H


@jax.jit
def integrate(idx,weight,angular,vel,C,ix,iv):
    X,dx,E,wave=angular
    V,dv,v,F=vel
    x,y=idx
    Z=X[x][:,ix]
    W=V[y][:,iv]
    B=j.einsum('ax,rxy,ay->ar',X[x],C,V[y],optimize='optimal')
    P=(Z*W*weight[:,None]).T
    G=P@B
    a=P@(wave[x]*F[y])
    L,J=j.zeros_like(G),j.zeros_like(G)
    H=0.
    for i in range(len(dx)):
        D=(Z*dv[i][y][:,iv]*weight[:,None]).T
        L+=(dx[i][x][:,ix]*W*(weight*v[i,y])[:,None]).T@B
        J-=D@(E[i][x]*F[y,None])
        H-=D@(B[:,:,None]*E[i][x,None,:]).reshape(len(y),-1)
    return G,a,L,J,H.reshape(len(ix),len(C),len(C))


def sparse(bank,d):
    b=32
    X,dx,V,dv,v,F,wave=factors(bank,d,b)
    C=bank['core']
    ix,iv=np.unravel_index(bank['ids'],C.shape[1:])
    density=u.marginal((np.arange(b)+.375)*12/b-6,np)
    prob=.75*density/density.sum()+.25/b
    cdf=prob.cumsum()
    for m in SPARSE:
        z=qmc.Sobol(2*d,scramble=True,seed=seeds(d)['sobol']).random_base2(int(np.log2(m)))
        x=np.ravel_multi_index((z[:,:d]*b).astype(int).T,(b,)*d)
        jj=np.searchsorted(cdf,z[:,d:])
        y=np.ravel_multi_index(jj.T,(b,)*d)
        w=1/(m*np.prod(prob[jj]*b,1))
        avg=np.bincount(y,weights=w,minlength=b**d)@V
        E=fields(C,X,avg,b,d)
        args=jax.device_put(((X,dx,E,wave),(V,dv,v,F),C,ix,iv))
        accum=None
        for k in range(0,m,8192):
            sl=slice(k,k+8192)
            z0=integrate((x[sl],y[sl]),w[sl],*args)
            accum=z0 if accum is None else tuple(a+b0 for a,b0 in zip(accum,z0))
            if k%(8192*8)==0: jax.block_until_ready(accum)
        yield m,tuple(map(np.asarray,accum))


def reduce(ops,w):
    G,a0,L,J,H=ops
    Q,R=la.qr(G[:,:w],mode='economic')
    if np.linalg.cond(R)>1.e6: return
    P=la.solve_triangular(R,Q.T)
    return P@a0,P@L[:,:w],P@J[:,:w],(P@H[:,:w,:w].reshape(len(G),-1)).reshape(w,w,w)


@partial(jax.jit,static_argnames=('frames',))
def advance(c,L,J,H,k,frames=4):
    A=(k*L+J/k)*(u.T/32)
    B=H*(u.T/32/k)
    def rhs(x): return A@x+(B@x)@x
    def step(_,x):
        a=rhs(x)
        b=rhs(x+.5*a)
        t=rhs(x+.5*b)
        h=rhs(x+t)
        return x+(a+2*b+2*t+h)/6
    def block(x,_):
        f=jax.lax.fori_loop(0,32//frames,step,x)
        return f,f
    return jax.lax.scan(block,c,None,length=frames)[1]


def sweep(bank,d,dev,parameters,quick=False):
    h,amp,rem=dev
    trials={}
    archive={}
    choice={}
    for name,stream in [('Tensor',((b,tensor(bank,d,b)) for b in TENSOR)),('Sparse',sparse(bank,d))]:
        candidates=[]
        for b,ops in stream:
            start=perf_counter()
            for w in WIDTHS:
                label=f'{name}_{w}_{b}'
                system=reduce(ops,w)
                if system is None: trials[label]=None;continue
                c0,L,J,H=system
                C=np.stack([np.asarray(advance(c0*a,L,J,H,k)) for a,k in parameters])
                if not np.isfinite(C).all() or np.max(abs(C))>1e9:
                    trials[label]=None
                    continue
                pred=(C@bank['core'][:w].reshape(w,-1)).reshape(h.shape)
                e=np.sqrt((np.sum((pred-h)**2,axis=(-1,-2))+rem)/amp)
                trials[label]=e
                archive[label]=C
                candidates.append((np.max(e),w,b,system))
            print(name,d,b,'best',min([z[0] for z in candidates if z[2]==b],default=None),
                  'sweep s',perf_counter()-start,flush=True)
            if quick: break
        eligible=[z for z in candidates if z[0]<=.01]
        e,w,b,system=min(eligible,key=lambda z:z[1:3]) if eligible else min(candidates,key=lambda z:z[0])
        for label,val in zip(('init','L','J','H'),system): bank[name+label]=val
        choice[name]=dict(width=w,rule=b,nodes=b**(2*d) if name=='Tensor' else b,peak=e,passed=bool(eligible))
    return choice,trials,archive


def learn(r):
    d=int(r['panel'][-1])
    r.update(family='warm',d=d,seeds=seeds(d),T=u.T,steps=32,reference=REF[d],mesh=REF[d][:2],
             train=params(d,'train'),params=params(d,'dev'),tensor=TENSOR,sparse=SPARSE)
    s.burn()
    r['caps']={'learnL13':(192,128),'learnL23':(192,192)}.get(r['panel'],(96,128))
    bank,proof,r['training']=fit(d,caps=r['caps'])
    print('fit',r['training'],flush=True)
    dev=development(bank,d,r['params'])
    start=perf_counter()
    r['choice'],r['trials'],archive=sweep(bank,d,dev,r['params'])
    r.update(search_seconds=perf_counter()-start,width=WIDTHS)
    print('choices',r['choice'],flush=True)
    np.savez_compressed(p.OUT/'bank.npz',**bank)
    np.savez_compressed(p.OUT/'train.npz',**proof)
    np.savez_compressed(p.OUT/'dev.npz',h=dev[0],amp=dev[1],rem=dev[2])
    np.savez_compressed(p.OUT/'codes.npz',**archive)


def run(r):
    if r['panel'].startswith('learn'): learn(r)
    else:
        import race
        race.run(r)
