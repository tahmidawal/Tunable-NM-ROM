import numpy as np
from train import waves
from flow import jax,j,tau
from bank import decoder,project
from reduced import tensor_fn,residual,evolve,operators
assert jax.default_backend()=='gpu'
k=waves(2,8)
G=np.linalg.qr(np.random.default_rng(1).normal(size=(len(k),6)))[0]
net={'k':k,'G':G,'singular':np.arange(6,0,-1)}
ops,meta=operators(net,6,128,True)
m=meta['M']//2
a=np.random.default_rng(7).normal(size=6)
uv=decoder(128,False)(a[None],np.zeros(2),k,G)[0]
X,Y=np.meshgrid(np.arange(16)/128,np.arange(128)/128,indexing='ij')
theta=tau*(X[...,None]*k[:,0]+Y[...,None]*k[:,1])
om=-np.sqrt(2)*np.cos(theta)@(tau*np.linalg.norm(k,axis=1)*(G@a))
pol=k[:,::-1]*[1,-1]/np.linalg.norm(k,axis=1)[:,None]
t=np.sqrt(2.)*np.mean(np.sin(theta)*(uv[1,...,None]*pol[:,0]-uv[0,...,None]*pol[:,1])*om[...,None],axis=(0,1))
err=np.max(abs(t[:m]-(tensor_fn(128,m)(G,k)@a)@a))
assert err<1e-10,err
for method in ('GAL','LSPG'):
    f=lambda b:residual(b,a,.001,1e-4,ops[method])
    assert j.max(abs(f(a)[1]-jax.jacfwd(lambda b:f(b)[0])(j.asarray(a))))<1e-10
    u,st=evolve(method,20)(j.asarray(a)*1e-3,.00002,ops[method],1e-7)
    assert (st[:,1]==1).all()
print('quadrature direct check',float(err),'Jacobian and both midpoint solves passed')
from audit import reference_parts,uv
from run import pack
import flow as f
from trials import refgrid
p=f.draw(57,1)[0]
w=f.truth(p,128,40)
v,rem,den=reference_parts(pack(w),k,128)
a0,c=project(f.initial(128,p),k,G)
aa=j.tile(a0,(len(w),1))
u=decoder(128,False)(aa,c,k,G)
b=refgrid(w,128)
physical=np.linalg.norm((u-b).reshape(len(w),-1),axis=1)/np.linalg.norm(b[0])
analytic=np.hypot(np.linalg.norm((aa@G.T)*np.exp(-2j*np.pi*(c@k.T))-v,axis=1),rem)/den
assert max(abs(physical-analytic))<1e-12
print('shifted spectral audit',float(max(abs(physical-analytic))))
