"""Held-out evaluation, after the menu and neural checkpoint have been frozen."""
import numpy as np
from functools import lru_cache
import flow as f
from flow import jax,j,fft,ifft,tau,truth,velocity,init_hat
from run import addfield,pack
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

def refgrid(ref,n):
    # Open Nyquist box and no sampling alias when truncating a verified field.
    return np.fft.ifft2(band(velocity(ref,n)),norm='forward').real

@jax.jit
def score(u,b):
    return j.sqrt(j.sum((u-b)**2,axis=(1,2,3))/j.sum(b[0]**2))

def model_record(W,key,a,c,info,**extra):
    a,c,info=map(np.asarray,(a,c,info))
    assert np.isfinite(a).all() and np.isfinite(info).all()
    W[key]=np.column_stack([a,np.tile(c,(len(a),1))])
    W['step/'+key]=info
    return dict(width=a.shape[1],steps=len(info),valid=bool((info[:,1]==1).all()),
        max_stat=float(info[:,2].max()),failed=int((info[:,1]!=1).sum()),iters=int(info[:,0].sum()),**extra)


import bank,reduced
from plan import series

def alternate(net,r,q):
    """Independent quadrature density, same GAL projection."""
    G=net['G'][:,:r]
    m,_=reduced.rules(G)
    T=reduced.tensor_fn(q,m)(G,net['k'])
    return (j.asarray(G[:m]).T@T.reshape(m,-1)).reshape(r,r,r)

def diagnostics(G,ops,alternates,states,nu):
    dt=C['T']/C['mesh_steps']
    A,L,T=map(np.asarray,ops)
    a=np.asarray(states)
    def blocks(t):
        tv=(np.asarray(t).reshape(len(a[0])**2,-1)@a.T).T.reshape(len(a),*A.shape)
        res=dt*((nu*L-tv)@a[:,:,None])[:,:,0]
        jac=A+.5*dt*(nu*L-2*tv)
        return res,jac,float(abs((a*((tv@a[:,:,None])[:,:,0])).sum(1)).max())
    g,J,power=blocks(T)
    scaled=A.copy()
    scaled[-1]*=1.e-4
    scaled[:,-1]*=1.e-4
    ans=dict(gram=float(np.linalg.cond(G.T@G)),mass=float(np.linalg.cond(A)),
             jac=float(np.linalg.cond(J).max()),bad=float(np.linalg.cond(scaled)),power=power)
    def rel(x,y):
        return float((np.linalg.norm((x-y).reshape(len(x),-1),axis=1)/
                      np.linalg.norm(y.reshape(len(x),-1),axis=1)).max())
    for label,t in alternates.items():
        v,M,_=blocks(t)
        ans[label]=[rel(v,g),rel(M,J)]
    return ans

def restart(projected,nu,ops):
    one=reduced.evolve('GAL',32,1,horizon_steps=640)
    pairs=[one(a,nu,ops,C['tight']) for a in projected[:-1]]
    return j.vstack([projected[0]]+[x[0][-1] for x in pairs]),j.concatenate([x[1] for x in pairs])

def study(task,rows,z,W,params):
    from run import out
    dev=task in ('original','refit')
    net=dict(np.load('frozen.npz'))
    meta=dict(bank={},diagnostics={},norms=[])
    if task=='refit':
        from refit import fit
        net,meta['training']=fit(net)
        np.savez(out/'bank.npz',**net)
    k=j.asarray(net['k'])
    ops={}
    alt={}
    for r in C['widths']:
        for test in (['active','full'] if dev else ['fixed']):
            full=test=='full' or (test=='fixed' and C['full'])
            ops[test,r],rec=reduced.operators(net,r,C['rule'],check=True,full=full)
            meta['bank'][f'{test}/{r}']=rec
            print('operators',test,r,rec,flush=True)
        alt[r]={}
        if task=='original':
            alt[r]={key:np.asarray(alternate(net,r,q)) for key,q in [('dense',1152),('coarse',384)]}
    for i,p in enumerate(params):
        ref=reference(p)
        addfield(z,f'ref/{i}',pack(ref))
        b=j.asarray(refgrid(ref,N))
        meta['norms'].append(float(j.sqrt(j.mean(j.sum(b[0]**2,axis=0)))))
        u=j.asarray(f.initial(N,p))
        for r in C['widths']:
            G=j.asarray(net['G'][:,:r])
            a0,c=bank.project(u,k,G)
            # Fixed phase. Each centered spectral velocity gives an orthogonal projection.
            v=fft(b)[:,:,k[:,0]//8,k[:,1]]
            a=-np.sqrt(2.)*(j.sum(v*bank.geom(k).T,axis=1)*j.exp(1j*tau*(k@c))).imag@G
            def record(tag,x,info=None,lev=None):
                key=f'{tag}/{i}'
                scores=score(bank.decoder(N,False)(x,c,k,G),b).tolist()
                if info is None:
                    W[key]=np.column_stack([np.asarray(x),np.tile(c,(len(x),1))])
                    rows[key]=dict(width=r,mesh=N,scores=scores,valid=True,steps=0)
                else:
                    rows[key]=model_record(W,key,x,c,info,level=lev,mesh=N,scores=scores)
            record(f'best/{r}',a)
            if dev:
                record(f'omit/{r}',a.at[:,0].set(0.))
                for test in ('active','full'):
                    meta['diagnostics'][f'{test}/{r}/{i}']=diagnostics(
                        net['G'][:,:r],ops[test,r]['GAL'],alt[r] if test=='active' else {},a,p[-1])
            for test,m,s,lev in series(task):
                if m=='restart':
                    x,info=restart(a,p[-1],ops[test,r]['GAL'])
                    if i==0:
                        baseline,_=reduced.evolve('GAL',640)(a[0],p[-1],ops[test,r]['GAL'],C[lev])
                        gap=float(j.max(abs(x[1]-baseline[1])))
                        assert gap < 1.e-12, gap
                        meta.setdefault('first_block',{})[f'{test}/{r}']=gap
                else:
                    x,info=reduced.evolve(m,s)(a0,p[-1],ops[test,r][m],C[lev])
                record(f'{test}/{r}/{m}/{s}/{lev}',x,info,lev)
        print('case',i,len(rows),flush=True)
    return meta
