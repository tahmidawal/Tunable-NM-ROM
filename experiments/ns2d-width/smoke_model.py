import numpy as np
def waves(h,d):
    return np.array(sorted([(8*i,y) for i in range(h+1) for y in range(-d,d+1) if i or y>0],key=lambda k:(k[0]**2+k[1]**2,k)),int)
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
from refit import readout
from audit import network
from trials import diagnostics,restart
rng=np.random.default_rng(1234)
pool=np.linalg.qr(rng.normal(size=(len(k),12)))[0]
net,meta=readout(pool,k,[12,32],rng.normal(size=(len(k),30)),6)
gap=network(net)
assert gap<1.e-9
ops,_=operators(net,6,128,True,True)
d=diagnostics(net['G'],ops['GAL'],{'same':ops['GAL'][2]},np.asarray(aa),.00002)
assert d['bad']>1.e6 and d['power']<1.e-9 and max(d['same'])==0
x,info=restart(aa*.01,.00002,ops['GAL'])
assert x.shape==aa.shape and np.asarray(info[:,1]==1).all()
print('readout, full tests, restart and conditioning passed',meta,'curl',gap,'backend',jax.default_backend())
continuous,_=evolve('GAL',640)(aa[0]*.01,.00002,ops['GAL'],1.e-9)
err=float(j.max(abs(x[1]-continuous[1])))
assert err<1.e-12
old,_=evolve('GAL',32,1)(aa[0]*.01,.00002,ops['GAL'],1.e-9)
wrong=float(j.max(abs(old[1]-continuous[1])))
assert wrong>1.e-9
print('A1 restart check first endpoint',err,'deliberate full horizon',wrong)
