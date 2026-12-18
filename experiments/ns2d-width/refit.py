"""Fit the linear readout over frozen nonlinear features using only v3 training cases."""
import numpy as np
from flow import jax,j,strip,init_hat,draw,tau
from plan import C


def features(pool,k,nx,ny,depth,seed):
    rng=np.random.default_rng(seed)
    d=pool.shape[1]
    K=tau*j.linalg.norm(j.asarray(k),axis=1)
    f=j.zeros((d,nx,ny),complex)
    f=f.at[:,k[:,0]//8,k[:,1]].set(-pool.T*np.sqrt(2.)/K)
    a=j.fft.ifft2(f,norm='forward').real.reshape(d,-1).T*5
    params={}
    for i in range(depth):
        w=np.c_[np.eye(d),-np.eye(d)]
        if i: w=np.vstack([w,-w])
        w+=rng.normal(size=w.shape)*0.0003/np.sqrt(2*d)
        params[f'w{i}'],params[f'b{i}']=w,np.zeros(2*d)
        a=jax.nn.silu(a@w)
    h=j.fft.fft2(a.T.reshape(2*d,nx,ny),norm='forward')
    curl=-np.sqrt(2)*K[:,None]*h[:,k[:,0]//8,k[:,1]].real.T
    return curl,params


def readout(pool,k,grid,X,r):
    curl,params=features(pool,k,*grid,C['layers'],C['net_seed'])
    U,s,Vh=j.linalg.svd(curl,full_matrices=False)
    d=int(j.sum(s>=1.e-6*s[0]))
    assert d>=r
    U=U[:,:d]
    Y=U.T@X
    # Direct SVD avoids squaring the condition of the projected snapshot matrix.
    H,sigma,_=j.linalg.svd(Y,full_matrices=False)
    H=H[:,:r]
    W=Vh[:d].T@(H/s[:d,None])
    G=U@H
    assert float(j.max(abs(G.T@G-j.eye(r))))<1.e-10
    net=dict(pool=pool,k=k,grid=grid,G=G,singular=sigma[:r],W=W,T=np.eye(r),**params)
    return {key:np.asarray(v) for key,v in net.items()},dict(rank=d,condition=float(s[0]/s[d-1]))


def fit(net):
    k=net['k']
    x,y=k.T
    K=tau*np.linalg.norm(k,axis=1)
    n=C['train_grid']
    @jax.jit
    def one(u,phase,nu,x,y,K):
        w=strip(n,C['train_steps'])(u,nu)
        a=-np.sqrt(2.)*(w[:,x//8,y]*phase).real/K
        return a/j.linalg.norm(a[0])
    snapshots=[]
    for i,p in enumerate(draw(C['train_seed'],C['train_count'])):
        phase=np.exp(1j*tau*(k@p[:2]))
        snapshots.append(one(init_hat(p,n),phase,p[-1],x,y,K))
        if i%100==0: print('training',i,float(j.linalg.norm(snapshots[-1])),flush=True)
    return readout(net['pool'],k,net['grid'],j.concatenate(snapshots).T,max(C['widths']))
