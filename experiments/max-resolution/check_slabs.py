"""Small f64 checks for the split 4D output contract."""
import numpy as np
import jax
import jax.numpy as j
from dense import periodic_matrix,slabs,_coarse_slab,kinetic,chunked_kinetic,interpolate
from measure import sample
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision=='highest'
print(jax.devices(),'x64=True precision=highest')
rng=np.random.default_rng(82)
n=32
cfg=dict(d=4,score=32,name='Kinetic smoke')
X,V,offset,w=[j.asarray(rng.normal(size=s)) for s in [(n*n,13),(n*n,13,4),(n*n,),(2,4)]]
y=chunked_kinetic(n,(X,V,offset),w)
np.testing.assert_allclose(sample(y,n,cfg),kinetic(n,(X,V,offset),w),atol=1e-12)
for n in [32,64]:
    u=j.asarray(rng.normal(size=(2,8,8,8,8)))
    P=j.asarray(periodic_matrix(8,n))
    tiles=slabs(n,_coarse_slab,u,P)
    ref=interpolate(n,4,False,u,P)
    np.testing.assert_allclose(j.concatenate(tiles,1),ref,atol=1e-12)
    np.testing.assert_allclose(sample(tiles,n,cfg),sample(ref,n,cfg),atol=1e-12)
    print('stride and all nodes passed',n)
print('SMOKE PASSED')
