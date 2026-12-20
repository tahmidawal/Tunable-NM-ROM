"""Tiny archive and control tests. No model training, no held-out solves."""
import tempfile
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
import gallery, kinetic, plasma, signal_check
from types import SimpleNamespace
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
rng=np.random.default_rng(17)
N=8
with tempfile.TemporaryDirectory() as d:
    gallery.OUT=Path(d)
    import fluids
    class Stub:
        def __init__(self,*args):self.params=[];self.meta={}
        def reference(self,i):return j.ones((6,2,N,N))*(i+1.)
        def inputs(self,L,i):return (self.reference(i),)
        def rom(self,L):return (lambda y:y,lambda y,u:({'w':y+j.arange(6)[:,None,None,None]/20},{'model':j.ones(6)}),lambda s:s['w'])
        def replay(self,L,w):return w
    fluids.Panel=Stub
    gallery.spatial('easy',dict(side=N,ref=[N],score=N,d=2,target=np.zeros((4,5))),dict(rows=[]))
f,r=kinetic.dense_reference(plasma.p,'L',N)(.001,.5)
np.testing.assert_allclose(f,plasma.p.solve('L',N,N,.001,.5,1024),atol=1e-10)
w=4
X,V,core=rng.normal(size=(N*N,w)),rng.normal(size=(N,w)),rng.normal(size=(w,w,w,w))
C=rng.normal(size=(w,w))
y=rng.normal(size=(N,)*4)
z=(X@signal_check.velocity(V,core,C[0])).reshape(y.shape)
b=signal_check.one_frame(X,V,core,*C,y,z,np.zeros((N,N)),4)
np.testing.assert_allclose(signal_check.rates(b[None])[0,1,0],np.linalg.norm((z-y)[::4,::4,::4,::4])/np.linalg.norm(y[::4,::4,::4,::4]))
print('SMOKE IO PASSED')
