"""Held-out evaluation, after the menu and neural checkpoint have been frozen."""
import numpy as np
from functools import lru_cache
import flow as f
from flow import jax,j,fft,ifft,tau,truth,velocity,init_hat
from run import addfield,pack,measure
from plan import C
N=C['output']
S=C['reference']

def reference(p):
    return truth(p,C['ref_grid'],S)

@lru_cache(None)
def arakawa(n,steps):
    dt=C['T']/steps
    @jax.jit
    def solve(w,nu):
        x=tau*j.fft.fftfreq(n//8)[:,None]
        y=tau*j.fft.fftfreq(n)[None,:]
        lam=n*n*(4-2*j.cos(x)-2*j.cos(y))
        inv=1./lam.at[0,0].set(1.).at[0,0].set(j.inf)
        a=0.5*dt*nu*lam
        def rhs(w):
            return fft(f.fd.arakawa(ifft(w*inv),ifft(w),n))
        def step(carry,_):
            w,old=carry
            cur=rhs(w)
            return (((1-a)*w+dt*(1.5*cur-.5*old))/(1+a),cur),None
        def block(carry,_):
            st,_=jax.lax.scan(step,carry,None,length=steps//20)
            return st,st[0]
        _,ws=jax.lax.scan(block,(w,rhs(w)),None,length=20)
        psi=j.concatenate([w[None],ws])*inv
        return j.stack([1j*n*j.sin(y)*psi,-1j*n*j.sin(x)*psi],axis=1)
    return solve

def band(fhat):
    v=fhat.copy()
    v[...,v.shape[-2]//2,:]=0.
    v[...,v.shape[-1]//2]=0.
    return v

def classical(rows,z,W,params):
    for i,p in enumerate(params):
        ref=reference(p)
        addfield(z,f'ref/{i}',pack(ref))
        def store(key,e,n,s,**kw):
            rows[f'{key}/{i}']=dict(mesh=n,steps=s,valid=True,scores=e.tolist(),**kw)
        for key,n,s in [('spaceGap',C['check_grid'],S),('timeGap',C['ref_grid'],2*S)]+[(f'space/{n}',n,S) for n in C['spectral']]:
            u=truth(p,n,s)
            addfield(z,f'{key}/{i}',pack(u))
            store(key,measure(u,ref),n,s)
        for s in C['fom_time']:
            u=truth(p,N,s)
            addfield(z,f'ps/{s}/{i}',pack(u))
            if s!=C['fom_time'][0]: store(f'time/{s//2}',measure(prev,u),N,s//2)
            prev=u
        vref=velocity(ref)
        def savefd(key,v,n,s,b=None,**kw):
            v=band(v)
            addfield(z,f'{key}/{i}',v[...,:n//2])
            if b is None:
                x,y=f.modes(n//8)[:,None],f.modes(n)[None,:]
                diff=-vref.copy()
                diff[:,:,x,y]+=v
                e=np.linalg.norm(diff.reshape(len(v),-1),axis=1)/np.linalg.norm(vref[0])
            else:
                e=np.linalg.norm((v-b).reshape(len(v),-1),axis=1)/np.linalg.norm(b[0])
            store(key,e,n,s,**kw)
        s=C['fd_reference']
        for n in C['fd']:
            savefd(f'fdSpace/{n}',np.asarray(arakawa(n,s)(init_hat(p,n),p[-1])),n,s)
        n=512
        for s in C['fd_time']:
            u=band(np.asarray(arakawa(n,s)(init_hat(p,n),p[-1])))
            if s!=C['fd_time'][0]: savefd(f'fdTime/{s//2}',prev,n,s//2,u)
            prev=u
        addfield(z,f'fdFine/{i}',prev[...,:n//2])
        n=C['newton_grid']
        omega=np.tile(np.fft.ifft2(init_hat(p,n),norm='forward').real,(8,1))
        u,its,res=f.finite_difference(n,80)(omega,p[-1])
        assert float(res.max())<=C['newton']
        u=np.asarray(u)
        assert np.max(abs(u-np.tile(u[:,:,:n//8],(1,1,8,1))))<1e-9
        savefd('newton',np.fft.fft2(u[:,:,:n//8],norm='forward'),n,80,
               max_res=float(res.max()),iters=int(its.sum()))
        print('classical case',i,len(rows),flush=True)
    return dict(ref=C['ref_grid'],steps=S)
