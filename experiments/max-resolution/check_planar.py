"""Check A2 decoder on both frozen frequency conventions using tiny arrays."""
import numpy as np
import jax
import jax.numpy as j
import a2,measure
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision=='highest'
print(jax.devices(),'x64=True precision=highest')
rng=np.random.default_rng(251)
for shear in [False,True]:
    n=128
    k=np.array([[0,1],[1,-3],[2,4],[3,-1],[1,4],[0,7]])
    if shear:
        k[:,0]*=8
    G=rng.normal(size=(len(k) if shear else len(k)*2,4))
    w=rng.normal(size=(6,4))
    c=rng.random(2 if shear else (6,2))
    tiles=a2.make(n,k,shear)(w,c,k,G)
    full=j.concatenate(tiles,axis=2)
    a=w@G.T
    z=(-1j*a if shear else a[:,::2]-1j*a[:,1::2])*np.exp(-2j*np.pi*(c@k.T))/np.sqrt(2.)
    direction=k[:,::-1]*[1.,-1.]/np.linalg.norm(k,axis=1)[:,None]
    F=np.zeros((6,2,n,n),complex)
    F[:,:,k[:,0],k[:,1]]=z[:,None,:]*direction.T
    ref=2*np.fft.ifft2(F,norm='forward').real
    np.testing.assert_allclose(full,ref,atol=1e-11)
    np.testing.assert_allclose(measure.sample(tiles,n,dict(d=2,score=64)),ref[:,:,::2,::2],atol=1e-11)
    print('shear',shear,'max gap',np.max(np.abs(ref-full)))
print('SMOKE PASSED')
