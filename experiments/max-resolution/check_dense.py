import jax
import jax.numpy as j
import numpy as np
import dense
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision=='highest'
print(jax.devices(),'x64=True precision=highest')
rng = np.random.default_rng(55)
for d in (2,3,4):
    m,n=8,24
    x=np.arange(m)/m
    y=np.arange(n)/n
    g=lambda t:np.cos(2*np.pi*t)+.2*np.cos(m*np.pi*t)
    f=lambda t:sum(g(a) for a in np.meshgrid(*([t]*d),indexing='ij'))
    z=dense.transfer(m,n,d,False)(j.asarray(f(x))[None])
    np.testing.assert_allclose(z[0],f(y),atol=3e-13)
    if d==4: continue
    poly=lambda l:np.prod([a*(1-a)**2 for a in np.meshgrid(*([np.arange(l+1)/l]*d),indexing='ij')],0)
    np.testing.assert_allclose(dense.transfer(m,n,d,True)(j.asarray(poly(m))[None])[0],poly(n),atol=3e-14)
    rand=rng.normal
    freq=rand(size=(d,4))
    mats=[(rand(size=(8,11)),rand(size=11)),(rand(size=(11,5)),rand(size=5))]
    p=dict(g=mats,net=mats,scale=1.,out_scale=1.,B=freq,freq=freq)
    rot=rand(size=(5,3))
    w=rand(size=(6,3))
    z=dense.tile_bank(m,d,43,p,rot,w)
    coords=np.indices((m+1,)*d).reshape(d,-1).T/m
    ang=2*np.pi*(coords@freq)
    h=np.c_[np.sin(ang),np.cos(ang)]@mats[0][0]+mats[0][1]
    bank=(h/(1+np.exp(-h))@mats[1][0]+mats[1][1])*np.prod(4*coords*(1-coords),1)[:,None]
    np.testing.assert_allclose(z.reshape(6,-1),w@(bank@rot).T,atol=1e-11)
    print('tile and cubic',d)
print('periodic interpolation with Nyquist passed')
from measure import score,direct
for d in [2,3,4]:
    shape=(2,8,8,8,8) if d==4 else (6,d)+(8,)*d
    ref=rng.normal(size=shape)
    out=ref+.003*rng.normal(size=shape)
    eq=ref[0,0,0] if d==4 else 0.
    np.testing.assert_allclose(score(out,ref,eq),direct(out,ref,eq),atol=1e-12)
import initial
import burgers
for d in (2,3):
    n = 12
    if d==2:
        p=burgers.plane.Q.e.params_draw(15,1)[0]
        u=initial.square(n,p)[0]
        expected=burgers.plane.Q.e.initial(n,p)
    else:
        row=dict(B=2,c=np.array([[.2,.3,.4],[.5,.6,.5]]),rho=np.array([.7,.8]),w=np.array([.15,.1]))
        u=initial.cube(n,row['B'],row['c'],row['w'],row['rho'],1.)
        expected=np.pad(np.array(burgers.cube.C.b3._blob_sum(burgers.points(n,3,0,(n-1)**3),row)).reshape((n-1,)*3),1)
    np.testing.assert_allclose(u,expected,atol=1e-13)
import sys
sys.path.insert(0,'../conv-ns2d/v2')
import flow
p=flow.draw(121,1)[0]
np.testing.assert_allclose(initial.vortex(16,p,.2),flow.initial(16,p)[0],atol=1e-13)
print('SMOKE PASSED')
