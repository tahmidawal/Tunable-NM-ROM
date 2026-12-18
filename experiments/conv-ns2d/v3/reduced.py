"""Unweighted implicit midpoint in the moving span, ported from unified-head-span/ns."""
from functools import lru_cache
import numpy as np
from bank import polar
from flow import jax, j, cfg, tau
from lm import lm


def rules(G):
    cap = np.cumsum(G**2,axis=0)
    r = G.shape[1]
    m = next(i for i in range(4,len(G)+1,4) if cap[i-1].min()>=cfg['energy'])
    return m,float(cap[m-1].min())


def nodes(q, periodic=False):
    if periodic:
        x,w = np.arange(q)/q,np.ones(q)/q
    else:
        x,w = np.polynomial.legendre.leggauss(q)
        x,w = (x+1)/2,w/2
    return np.stack(np.meshgrid(x,x,indexing='ij'),-1).reshape(-1,2),np.outer(w,w).ravel()


@jax.jit
def tensor(G,k,x,w,A):
    # omega of a field with real amplitudes (c,s) is |2 pi k| (c sin - s cos).
    phase = tau*(x@k.T)
    f = np.sqrt(2.)*j.stack([j.cos(phase),j.sin(phase)],-1)
    omega = (f[...,::-1]*j.array([1.,-1.])*tau*j.linalg.norm(k.astype(float),axis=1)[None,:,None])
    om = omega.reshape(len(x),-1)@G
    uv = (f[:,:,:,None]*polar(k)[None,:,None,:]).reshape(len(x),-1,2)
    ux,uy = uv[:,:,0]@G,uv[:,:,1]@G
    m,r = A.shape
    def part(test,u):
        return (test.T@(w[:,None]*(u[:,:,None]*om[:,None,:]).reshape(len(x),-1))).reshape(m,r,r)
    T = part(uv[:,:m,0],uy)-part(uv[:,:m,1],ux)
    return (T+T.swapaxes(1,2))*0.5


def operators(G,k,q,periodic=False):
    m,_ = rules(G)
    A = G[:m]
    d = np.repeat(tau*k[:m//2],2,0)
    D = d[:,:,None]*(A.reshape(-1,2,G.shape[1])[:,::-1,:]*np.array([1.,-1.])[None,:,None]).reshape(A.shape)[:,None,:]
    T = tensor(G,k,*nodes(q,periodic),A)
    return tuple(map(j.asarray,(A,np.sum(d*d,1)[:,None]*A,D,T)))


def residual(x,a,dt,nu,ops):
    A,L,D,T = ops
    v = a+x[:-2]*0.5
    Tv = T@v
    shift = j.einsum('mdr,d->mr',D,x[-2:])
    frame = -(D@v)
    r = A@x[:-2] + dt*((nu*L-Tv)@v) - shift@v
    J = j.concatenate([A+0.5*(dt*(nu*L-2*Tv)-shift),frame],axis=1)
    return r,J


def tangent(x,a,dt,nu,ops):
    r,J = residual(x,a,dt,nu,ops)
    P = j.concatenate([ops[0],J[:,-2:]],axis=1)
    extra = -0.5*j.einsum('mdr,m->dr',ops[2],r)
    return P.T@r,(P.T@J).at[-2:,:-2].add(extra),j.linalg.norm(P,axis=0)


def newton(evaluate,x,tol,scale):
    def check(y):
        g,J,n = evaluate(y)
        stat = j.max(abs(g)/j.maximum(n,1e-30))/scale
        return g,J,stat
    def advance(state):
        it,y,g,J,_ = state
        y = y+j.linalg.solve(J,-g)
        return (it+1,y,*check(y))
    def cond(state):
        return (state[0]<cfg['maxiter']) & (state[-1]>tol)
    it,y,_,_,st = jax.lax.while_loop(cond,advance,(0,x,*check(x)))
    return y,j.array([it,j.where(st<=tol,1,4),st],dtype=j.float64)


@lru_cache(None)
def evolve(method,steps,outputs=cfg["outputs"]):
    assert steps%outputs==0 and method in cfg['methods']
    dt = cfg['T']/steps
    @jax.jit
    def run(a0,c0,nu,ops,tol):
        def one(carry,_):
            a,c,guess = carry
            if method=='GAL':
                x,stat = newton(lambda y:tangent(y,a,dt,nu,ops),guess,tol,dt*j.linalg.norm(a))
            else:
                x,stat = lm(lambda y:residual(y,a,dt,nu,ops),guess,tol,cfg['maxiter'])
            return (a+x[:-2],c+x[-2:],x),stat
        def block(carry,_):
            st,info = jax.lax.scan(one,carry,None,length=steps//outputs)
            return st,(st[0],st[1],info)
        _,(a,c,st) = jax.lax.scan(block,(a0,c0,j.zeros(a0.size+2)),None,length=outputs)
        return j.vstack([a0,a]),j.vstack([c0,c]),st.reshape(-1,3)
    return run
