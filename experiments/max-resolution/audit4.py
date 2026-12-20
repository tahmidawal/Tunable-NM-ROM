"""Independent quadrature samples and saved-state reconstruction for A4."""
from functools import lru_cache
import math
import numpy as np


def grids(cfg,n):
    s=cfg['score']
    assert n%s==0
    wall=cfg['name'].startswith('Burgers')
    yield 0,n//s,s+int(wall)
    if n>s:
        stride=n//(s//2)
        shift=min((i for i in range(1,stride) if math.gcd(i,n)==1),
                  key=lambda i:abs(i-stride/3))
        yield shift,stride,s//2


def coords(cfg,n):
    return [(a+h*np.arange(k))/n for a,h,k in grids(cfg,n)]


def combine(parts):
    return np.ascontiguousarray(np.concatenate([z.reshape(len(z),-1) for z in parts],axis=1))


def pieces(z,cfg):
    wall=cfg['name'].startswith('Burgers')
    d=cfg['d']
    k=(cfg['score']+int(wall))**d*(1 if wall or d==4 else d)
    return [z[...,:k]]+([z[...,k:]] if z.shape[-1]>k else [])


def relative(y,r,eq,cfg):
    out=[]
    for i,(x,f) in enumerate(zip(pieces(y,cfg),pieces(r,cfg))):
        den=np.linalg.norm(f[0]) if eq is None else np.linalg.norm(f-pieces(eq,cfg)[i],axis=1)
        out.append(np.linalg.norm(x-f,axis=1)/den)
    return np.array(out)


def card(m,x,wall,limit=None):
    """Lagrange weights or independent real trigonometric cardinal series."""
    if wall:
        j=x*m
        t=np.clip(np.floor(j).astype(int)-1,0,m-3)[:,None]+np.arange(4)
        a=np.zeros((len(x),m+1))
        for i in range(4):
            a[np.arange(len(x)),t[:,i]]=np.prod([(j-t[:,k])/(i-k) for k in range(4) if k!=i],axis=0)
        return a
    if limit is None:
        # Periodic Dirichlet kernel, even m with half weight at Nyquist.
        delta=x[:,None]-np.arange(m)[None,:]/m
        angle=np.pi*delta
        u=np.divide(np.sin(m*angle),m*np.tan(angle),out=np.ones_like(angle),where=angle!=0)
        return u
    k=np.arange(1,limit//2)
    a=lambda t:np.exp(2j*np.pi*t[:,None]*k)
    return (1+2*(a(x)@a(np.arange(m)/m).conj().T).real)/m


def project(y,d,P):
    z=y
    for _ in range(d):
        z=np.moveaxis(z,-d,-1)@P.T
    return z


def reference(y,cfg,n):
    m=cfg['ref'][0]
    d=cfg['d']
    wall=cfg['name'].startswith('Burgers')
    vals=[]
    for x in coords(cfg,n):
        if np.max(abs(x*m-np.rint(x*m)))<1e-12:
            z=y
            for i in range(-d,0):
                z=np.take(z,np.rint(x*m).astype(int),axis=i)
        else:
            z=project(y,d,card(m,x,wall))
        vals.append(z)
    return combine(vals)


def velocity(kind,x):
    v=12*x-6
    h=lambda u,s:np.exp(-.5*(u/s)**2)/(s*np.sqrt(2*np.pi))
    return h(v,1) if kind=='L' else .5*(h(v-1.9,.65)+h(v+1.9,.65))


def equilibrium(kind,x):
    a=velocity(kind,x)
    return np.broadcast_to(np.outer(a,a),(1,)+(len(x),)*4)


def plasma(p,w,m,x,direct):
    import bank
    t=x if direct else np.arange(m)/m
    h=np.outer(12*t-6,np.arange(1,15))*np.pi/6
    h=np.c_[np.cos(h),np.sin(h)]
    for i in range(3):
        h=h@p.weights[f'w{i}']+p.weights[f'b{i}']
        if i<2:
            h=h/(1+np.exp(-h))
    v=velocity(p.kind,t)
    k=bank.WAVE
    trig=np.exp(2j*np.pi*t[:,None]*k[:,0])
    oth=np.exp(2j*np.pi*t[:,None]*k[:,1])
    if not direct:
        P=card(m,x,False)
        h,v,trig,oth=P@h,P@v,P@trig,P@oth
    z=(trig[:,None]*oth[None]).reshape(len(x)**2,-1)
    X=np.c_[np.ones(len(z)),np.sqrt(2)*z.real,np.sqrt(2)*z.imag]
    core=np.tensordot(w,p.weights['core'][:w.shape[1]],axes=1)
    modes=(h@core@h.T)*64
    return (X@modes.reshape(len(w),13,-1)).reshape(len(w),len(z),-1)+np.outer(v,v).ravel()


def planar(p,w,c,m,x):
    k=p.k
    a=w@p.G.T
    z=-1j*a if p.tag=='shear' else a[:,::2]-1j*a[:,1::2]
    z*=np.exp(-2j*np.pi*(c@k.T))/np.sqrt(2.)
    # Sum independent sine/cosine modes after clipping the source.
    valid=np.max(abs(k),axis=1)<m//2
    k=k[valid]
    z=z[:,valid]
    direction=k[:,::-1]*[1.,-1.]/np.linalg.norm(k,axis=1)[:,None]
    u,ix=np.unique(k[:,0],return_inverse=True)
    v,iy=np.unique(k[:,1],return_inverse=True)
    h=np.zeros((len(w),2,len(u),len(v)),complex)
    h[:,:,ix,iy]=z[:,None,:]*direction.T
    a,b=[np.exp(2j*np.pi*np.outer(x,t)) for t in (u,v)]
    return 2*(a@h@b.T).real


def cube(p,w,c,m,x):
    k=p.bank_n
    step=p.cfg['steps']//5
    center=(c[0]+np.cumsum(w[:,-3:],axis=0))%1.
    np.testing.assert_allclose(np.exp(2j*np.pi*c),np.exp(2j*np.pi*center),atol=1e-10,rtol=0)
    freq=np.fft.fftfreq(k)*k
    P=card(k,x,False,None if k==m else min(k,m))
    y=[]
    for a,t in zip(w[::step],center[::step]):
        v=(p.G@a[:-3]).reshape(3,k,k,k)
        f=np.fft.fftn(v,axes=(-3,-2,-1))
        for j in range(3):
            f*=np.exp(-2j*np.pi*freq*t[j]).reshape((k,)+(1,)*(2-j))
        y.append(project(np.fft.ifftn(f,axes=(-3,-2,-1)).real,3,P))
    return np.stack(y)


def replay(p,cfg,n,m,mode,w,c=None):
    direct=mode in ('direct','float32')
    d=cfg['d']
    xs=coords(cfg,n)
    if cfg['name'].startswith('Burgers'):
        from delivery import network
        if direct:
            y=[network(p,t,w) for t in xs]
        else:
            src=network(p,np.arange(m+1)/m,w)
            mid=cfg.get('interface',m)
            if m!=mid:
                src=project(src,d,card(m,np.arange(mid+1)/mid,True))
            y=[project(src,d,card(mid,x,True)) for x in xs]
    elif d==4:
        y=[plasma(p,w,m,x,direct) for x in xs]
    elif d==3:
        y=[cube(p,w,c,m,x) for x in xs]
    else:
        y=[planar(p,w,c,m,x) for x in xs]
        if p.cfg['steps']%5:
            j=np.linspace(0,p.cfg['steps'],6)
            y=[z[np.floor(j).astype(int)]*(1-(j%1))[:,None,None,None]+
               z[np.ceil(j).astype(int)]*(j%1)[:,None,None,None] for z in y]
    return combine(y)
