"""Dense odd velocity bank, using training-derived mixing of even potential features."""
import numpy as np
from scipy.optimize import minimize
import optax
from jax.flatten_util import ravel_pytree
from flow import jax,j,truth,tau,strip,init_hat
from plan import C

def waves(h,d):
    return np.array(sorted([(8*i,y) for i in range(h+1) for y in range(-d,d+1) if i or y>0],
                           key=lambda k:(k[0]**2+k[1]**2,k)),int)

def train(rec,z,W,params):
    from run import out,addfield
    k=waves(*C['band'])
    n=C['train_grid']
    x,y=k.T
    K=tau*np.linalg.norm(k,axis=1)
    @jax.jit
    def one(u,phase,nu,x,y,K):
        w=strip(n,C['train_steps'])(u,nu)
        a=-np.sqrt(2.)*(w[:,x//8,y]*phase).real/K
        return a/j.linalg.norm(a[0])
    snap=[]
    for i,p in enumerate(params):
        phase=np.exp(1j*tau*(k@p[:2]))
        snap.append(one(init_hat(p,n),phase,p[-1],x,y,K))
        if i%50==0: print('generated',i,float(j.linalg.norm(snap[-1])),flush=True)
    X=j.concatenate(snap).T
    net,meta=fit(X,k,*C['network_grid'],C['hidden'],C['components'],max(C['widths']),C['adam'],C['lbfgs'])
    np.savez(out/'bank.npz',**net)
    for i in range(2):
        a=np.asarray(snap[i])
        key=f'projection/{i}'
        addfield(z,key,a)
        W[key]=a@net['G']
        err=np.linalg.norm(W[key]@net['G'].T-a,axis=1)/np.linalg.norm(a[0])
        rec[key]=dict(valid=True,scores=err.tolist(),mesh=n,width=max(C['widths']))
    return meta

def fit(X,k,nx,ny,h,d,r,adam,lb):
    rng=np.random.default_rng(C['net_seed'])
    Q,_=j.linalg.qr(X@j.asarray(rng.normal(size=(X.shape[1],d))))
    B=Q.T@X
    ev,V=j.linalg.eigh(B@B.T)
    U=Q@V[:,::-1]
    Z=U*j.sqrt(j.maximum(ev[::-1],0))
    modes=j.asarray(k)
    K=tau*j.linalg.norm(modes,axis=1)
    # Pooled Fourier potentials, defined analytically at arbitrary coordinates.
    pool=U[:,:h//2]
    F=j.zeros((h//2,nx,ny),complex)
    F=F.at[:,k[:,0]//8,k[:,1]].set(-pool.T*np.sqrt(2.)/K)
    A=j.fft.ifft2(F,norm='forward').real.reshape(h//2,-1).T*5
    params=[]
    I=np.eye(h//2)
    for i in range(C['layers']):
        w=np.c_[I,-I]
        if i: w=np.vstack([w,-w])
        w+=rng.normal(size=w.shape)*.0003/np.sqrt(h)
        params.append((j.asarray(w),j.zeros(h)))
    read=np.vstack([I,-I])[:,:r]/5
    params=(params,j.asarray(read))
    def bank(p,A,modes,K):
        for w,b in p[0]:
            A=jax.nn.silu(A@w+b)
        B=(A@p[1]).T.reshape(r,nx,ny)
        f=j.fft.fft2(B,norm='forward')
        return -np.sqrt(2)*K[:,None]*f[:,modes[:,0]//8,modes[:,1]].real.T
    def terms(p,A,modes,K,Z):
        G=bank(p,A,modes,K)
        gram=G.T@G
        e=Z-G@j.linalg.solve(gram,G.T@Z)
        tail=j.max(abs(modes),axis=1)>C['tail']
        return j.array([j.sum(e**2)/j.sum(Z**2),j.sum(tail[:,None]*G**2)/j.sum(G**2),j.sum((gram-j.eye(r))**2)])
    def loss(p,t,*data):
        return j.array([1.,1.,t])@terms(p,*data)
    data=(A,modes,K,Z)
    stages=[]
    def note(name):
        vals=np.asarray(terms(params,*data))
        print(name,vals,flush=True)
        stages.append(dict(stage=name,terms=vals.tolist()))
    note('initial')
    opt=optax.adam(C['lr'])
    state=opt.init(params)
    @jax.jit
    def step(p,state,*data):
        v,g=jax.value_and_grad(loss)(p,0.,*data)
        change,state=opt.update(g,state,p)
        return optax.apply_updates(p,change),state,v
    best=(np.inf,params)
    curve=[]
    for i in range(adam):
        nxt,state,v=step(params,state,*data)
        curve.append(float(v))
        if curve[-1]<best[0]: best=(curve[-1],params)
        params=nxt
        if i%100==0: print('Adam',i,curve[-1],flush=True)
    params=best[1]
    note('Adam')
    _,unpack=ravel_pytree(params)
    @jax.jit
    def fg(a,t,*data):
        return jax.value_and_grad(lambda y:loss(unpack(y),t,*data))(a)
    for stage in range(2):
        if stage:
            _,R=j.linalg.qr(bank(params,A,modes,K))
            params=(params[0],params[1]@j.linalg.inv(R))
            note('QR')
        def fun(a):
            v,g=fg(j.asarray(a),stage*C['orth'],*data)
            curve.append(float(v))
            return float(v),np.asarray(g)
        res=minimize(fun,np.asarray(ravel_pytree(params)[0]),jac=True,method='L-BFGS-B',
                     options=dict(maxiter=lb,ftol=1e-15,gtol=1e-13,maxls=30,maxcor=8))
        params=unpack(j.asarray(res.x))
        note(f'LBFGS-{stage}')
        stages[-1].update(iterations=int(res.nit),termination=str(res.message))
    Q,R=j.linalg.qr(bank(params,A,modes,K))
    proj=X.T@Q
    _,s,v=j.linalg.svd(proj/j.linalg.norm(proj,axis=1)[:,None],full_matrices=False)
    H=v.T*j.sign(v[j.arange(r),j.argmax(abs(v),axis=1)])
    G=Q@H
    net=dict(k=k,pool=pool,G=G,singular=s,W=params[1],T=j.linalg.solve(R,H),loss=curve,grid=[nx,ny])
    for i,(w,b) in enumerate(params[0]):net[f'w{i}'],net[f'b{i}']=w,b
    def errors(g):
        return [float(j.linalg.norm(X-g[:,:m]@(g[:,:m].T@X))/j.linalg.norm(X)) for m in C['widths']]
    assert np.isfinite(curve).all() and float(j.max(abs(G.T@G-j.eye(r))))<1e-10
    return {a:np.asarray(v) for a,v in net.items()},dict(stages=stages,pod=errors(U),learned=errors(G))

if __name__=='__main__':
    from audit import network
    k=waves(2,8)
    X=j.asarray(np.random.default_rng(44).normal(size=(len(k),40)))
    net,_=fit(X,k,12,32,32,24,8,2,1)
    gap=network(net)
    print('curl check',gap,flush=True)
    assert gap<1e-9 and jax.default_backend()=='gpu'
