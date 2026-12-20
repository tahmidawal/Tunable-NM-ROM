"""Data-adapted product velocity bank. The constant test preserves mass."""
from functools import partial
from math import prod
import numpy as np
import jax
import jax.numpy as j
from scipy.stats import qmc
import cold
import wider as w
import velocity_bank as b

RANKS=[8,10,12,14,16,18,20,24]
RULES=[64,256,1024,4096,16384,65536]


@jax.jit
def covariance(y):
    p=(y.ndim-1)//2
    v=y.shape[-1]
    def one(h):
        def gram(i):
            a=j.moveaxis(h,p+i,0).reshape(v,-1)
            return a@a.T
        return sum(gram(i) for i in range(p))/(p*j.sum(h*h))
    return jax.lax.map(one,y).mean(0)


def learn(y):
    v=y[0].shape[-1]
    C=np.mean([np.asarray(covariance(h)) for h in y],0)
    U=np.linalg.qr(np.column_stack([np.ones(v),np.eye(v)[:,1:]]))[0][:,1:]
    lam,V=np.linalg.eigh(U.T@C@U)
    Q=np.column_stack([np.ones(v),np.sqrt(v)*U@V[:,::-1]])
    return Q,C


def factors(d,Q,x,m,rule,n):
    v=len(Q)
    Z=Q[:,:m]
    if rule=='Tensor': z=np.arange(n)/n
    else: z=qmc.Sobol(d,scramble=True,seed=2026122690+d).random_base2(int(np.log2(n)))
    mult,der=[],[]
    for i in range(d):
        u=z if z.ndim==1 else z[:,i]
        theta=2*np.pi*(u[:,None]-np.arange(v)/v)
        l=np.arange(1,v//2+1)
        a=np.full_like(l,2)
        a[-1]=1
        arg=theta[:,:,None]*l
        Y=(1+np.cos(arg)@a)@Z/v
        D=-(np.sin(arg)@(a*l))@Z*(2*np.pi/(12*v))
        if np.linalg.cond(Y)>1e5:return
        G=np.linalg.pinv(Y)
        mult.append(G@((12*u-6)[:,None]*Y))
        der.append(G@D)
    return (Z,np.array(mult),np.array(der),cold.cardinal(x,x)[1],w.harmonic(d,x))


def evolve(z,ops,frames,steps=16,interval=None):
    Q,U,D,B,Z=ops
    k,h,t,c=w.params(z)
    p=len(U)
    m=Q.shape[1]
    x=len(B)
    v=len(Q)
    g=w.marginal(j.arange(v,dtype=z.dtype)*12/v-6,h,t)@Q/v
    F=prod(w.dm.axis(g,i,p) for i in range(p))
    y=(c@Z).real.reshape((x,)*p+(1,)*p)*F
    G=w.grad(p,x,k)
    def axisop(A,y,i):
        return j.moveaxis(j.tensordot(A,y,axes=(1,i)),0,i)
    def rhs(y):
        rho=y[(...,)+(0,)*p]*12**p
        E=w.electric(rho,G)
        out=0.
        for i in range(p):
            out-=k*axisop(B,axisop(U[i],y,p+i),i)
            out+=E[i].reshape((x,)*p+(1,)*p)*axisop(D[i],y+F,p+i)
        return out*j.asarray(w.T/(steps*4 if interval is None else interval*frames),z.dtype)
    def step(_,a):
        u=rhs(a)
        v=rhs(a+.5*u)
        g=rhs(a+.5*v)
        return a+(u+2*v+2*g+rhs(a+g))/6
    def chunk(a,_):
        a=jax.lax.fori_loop(0,steps*(4//frames) if interval is None else interval,step,a)
        return a,a
    return jax.lax.scan(chunk,y,None,length=frames)[1]


def decoder(Q,n,m):
    return cold.cardinal(len(Q),n)[0]@Q[:,:m]


def dense(a,P,V):
    p=(a.ndim-1)//2
    y=b.interpolate(a,P,p)
    for i in range(p):y=j.tensordot(y,V,axes=(-p,1))
    return y


def common(a,k,P):
    p=(a.ndim-1)//2
    return b.common(a[(...,)+(0,)*p]*12**p,k,P,p)


advance=jax.jit(lambda z,o:evolve(z,o,4))
expand=jax.jit(dense)
moments=jax.jit(common)


def search(p,dev,refs,obs,Q,r,archive,n):
    from wide_train import metric
    tests={}
    choice={}
    def attempt(x,m,method,num):
        label=f'{method}_{x}_{m}_{num}'
        if label in tests:return tests[label]
        ops=factors(p,Q,x,m,method,num)
        if ops is None:
            tests[label]=None
            return
        ops=jax.device_put(ops)
        P,V=jax.device_put((cold.cardinal(x,n)[0],decoder(Q,n,m)))
        data=[]
        rows=[]
        for i,z in enumerate(dev):
            a=advance(z,ops)
            y=expand(a,P,V)
            o=moments(a,w.params(z)[0],P)
            z0=np.asarray(w.blocks(y,refs[i]))
            e=np.r_[np.sqrt(z0[:,0].sum(1)/z0[:,1].sum(1)),np.asarray(metric(o,obs[i]))]
            if not np.isfinite(e).all():break
            data.append(np.r_[z0.ravel(),np.asarray(o[0]).ravel(),np.asarray(o[1])])
            rows.append(e)
            if max(e)>.01:break
        tests[label]=np.stack(rows) if rows else None
        if rows:archive[label]=np.stack(data)
        print(label,len(rows),np.max(rows) if rows else None,flush=True)
        return tests[label]
    def passed(e):return e is not None and len(e)==len(dev) and np.max(e)<=.01
    for width,x,m in sorted(((x*m)**p,x,m) for m in RANKS for x in b.SPACE[p]):
        e=attempt(x,m,'Tensor',len(Q))
        if passed(e):break
    for name,counts in [('Tensor',sorted(set([k for k in RANKS if m<=k<len(Q)]+[len(Q)]))),('Sobol',RULES)]:
        for count in counts:
            e=attempt(x,m,name,count)
            if passed(e):
                choice[name]=dict(x=x,m=m,width=width,b=count,peak=e.max())
                break
    if not choice:choice['failed']=dict(x=x,m=m,b=len(Q),width=width)
    r.update(choices=choice,trials=tests)
    @jax.jit
    def floor(y,P,S):
        def one(h):
            a=h
            for _ in range(p):a=j.tensordot(a,P,axes=(0,0))
            z=a
            for _ in range(p):z=j.tensordot(z,S,axes=(0,0))
            return j.stack([j.sum(u*u) for u in (h,a,z)])
        return jax.lax.map(one,y)
    P=np.linalg.qr(cold.cardinal(x,n)[0])[0]
    S=np.linalg.qr(decoder(Q,n,m))[0]
    archive['floor']=np.stack([np.asarray(floor(h,P,S)) for h in refs])
