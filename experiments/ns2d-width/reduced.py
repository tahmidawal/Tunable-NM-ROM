"""Parity-reduced unweighted span midpoint with a shifted product rule."""
from functools import lru_cache
import numpy as np
from flow import jax,j,fft,ifft,tau,cfg
from lm import lm
from bank import geom

def rules(G):
    cap=np.cumsum(G**2,axis=0)
    m=next(i for i in range(2,len(G)+1,2) if cap[i-1].min()>=cfg['energy'])
    assert m>G.shape[1]
    return m,float(cap[m-1].min())

@lru_cache(None)
def tensor_fn(q,m):
    nx,ny=q//16,q
    @jax.jit
    def assemble(G,k):
        h=k[:,0]//8
        l=k[:,1]
        phase=j.exp(1j*np.pi*(h/nx+l/ny))
        def field(z):
            f=j.zeros((G.shape[1],nx,ny),complex)
            a=G.T*(phase*z/np.sqrt(2.))
            f=f.at[:,h%nx,l%ny].add(a)
            f=f.at[:,(-h)%nx,(-l)%ny].add(a.conj())
            return ifft(f)
        polar=geom(k)
        x,y=field(-1j*polar[:,0]),field(-1j*polar[:,1])
        om=field(-tau*j.linalg.norm(k.astype(j.float64),axis=1))
        def part(inputs):
            u,v=inputs
            f=fft(v*om)[:,h[:m]%nx,l[:m]%ny]*polar[:m,0]
            f-=fft(u*om)[:,h[:m]%nx,l[:m]%ny]*polar[:m,1]
            return -np.sqrt(2.)*(f*phase[:m].conj()).imag
        raw=jax.lax.map(part,(x,y)).transpose(2,0,1)
        return (raw+raw.swapaxes(1,2))*.5
    return assemble

def operators(net,r,q,check=False,full=False):
    k,G=net['k'],net['G'][:,:r]
    m,seen=(len(G),1.) if full else rules(G)
    T=tensor_fn(q,m)(G,k)
    A=j.asarray(G[:m])
    L=j.asarray(tau**2*np.sum(k[:m]**2,axis=1)[:,None])*A
    s=net['singular'][:r]/net['singular'][0]
    i,h=np.triu_indices(r)
    top=np.argsort(-(s[i]*s[h]),kind='stable')[:256]
    B=j.concatenate([A,L,T[:,i[top],h[top]]],axis=1)
    U,_=j.linalg.qr(B,mode='reduced')
    def restrict(Q):
        return Q.T@A,Q.T@L,(Q.T@T.reshape(m,-1)).reshape(-1,r,r)
    ops={'GAL':restrict(A),'LSPG':restrict(U)}
    meta=dict(M=2*m,rows=U.shape[1],seen=seen)
    if check:
        fine=tensor_fn(q+128,m)(G,k)
        gap=float(j.linalg.norm(T-fine)/j.linalg.norm(fine))
        assert gap<1e-9,gap
        wt=j.asarray(s[None,:]*s[:,None])
        t=ops['LSPG'][2]
        diff=T-(U@t.reshape(len(t),-1)).reshape(T.shape)
        meta.update(gap=gap,discard=float(j.linalg.norm(diff*wt)/j.linalg.norm(T*wt)))
    return ops,meta

def residual(x,a,dt,nu,ops):
    A,L,T=ops
    v=a+x*.5
    tv=T@v
    return A@x+dt*((nu*L-tv)@v),A+.5*dt*(nu*L-2*tv)

def newton(fun,x,tol,scale):
    def check(y):
        g,J=fun(y)
        return g,J,j.max(abs(g))/scale
    def step(state):
        it,y,g,J,_=state
        y=y+j.linalg.solve(J,-g)
        return (it+1,y,*check(y))
    it,y,_,_,st=jax.lax.while_loop(lambda s:(s[0]<cfg['maxiter'])&(s[-1]>tol),
                                     step,(0,x,*check(x)))
    return y,j.array([it,j.where(st<=tol,1,4),st],dtype=j.float64)

@lru_cache(None)
def evolve(method,steps,outputs=20,*,horizon_steps=None):
    assert steps%outputs==0
    dt=cfg["T"]/(steps if horizon_steps is None else horizon_steps)
    @jax.jit
    def run(a0,nu,ops,tol):
        def one(carry,_):
            a,guess=carry
            fun=lambda x:residual(x,a,dt,nu,ops)
            if method=='GAL': x,st=newton(fun,guess,tol,dt*j.linalg.norm(a))
            else: x,st=lm(fun,guess,tol,cfg['maxiter'])
            return (a+x,x),st
        def block(carry,_):
            st,info=jax.lax.scan(one,carry,None,length=steps//outputs)
            return st,(st[0],info)
        _,(a,info)=jax.lax.scan(block,(a0,j.zeros_like(a0)),None,length=outputs)
        return j.vstack([a0,a]),info.reshape(-1,3)
    return run
