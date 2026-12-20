"""Small end-to-end timing, evidence round trip, perturbation controls."""
import tempfile
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
import measure as M
from dense import kinetic
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision=='highest'
print(jax.devices(),'x64=True precision=highest')
rng=np.random.default_rng(52)
X,V,offset,w=(rng.normal(size=shape) for shape in [(64,13),(64,13,4),(64,),(2,4)])
y=kinetic(8,(X,V,offset),w)
np.testing.assert_allclose(y.reshape(2,64,64),np.stack([X@(V@c).T+offset for c in w]),atol=1e-11)

class Tiny:
    cfg=dict(M.PLAN['panels']['easy'],score=8,count=5,width=1,rule=1)
    def inputs(self,n,i):
        return (j.asarray(i+1.),)
    def replay(self,n,w):
        return np.broadcast_to(w[:,None,None,None],(6,2,8,8))
    def rom(self,n):
        return (jax.jit(lambda a:a),jax.jit(lambda a,u:({'w':a*j.arange(1.,7.)},{'model':j.ones(5)})),
                jax.jit(lambda s:j.broadcast_to(s['w'][:,None,None,None],(6,2,n,n))))
    def full(self,n,name):
        return jax.jit(lambda a:(j.broadcast_to((a*j.arange(1.,7.))[:,None,None,None],(6,2,n,n)),{}))
with tempfile.TemporaryDirectory(dir='.tmp') as d:
    p=Tiny()
    study=M.Study('easy',p.cfg,dict(rows=[],skips=[]),M.clock()+1200,Path(d))
    study.refs={i:np.array(p.replay(8,(i+1)*np.arange(1.,7.))) for i in range(5)}
    for i,ref in study.refs.items():
        np.save(Path(d)/f'ref_{i}.npy',ref)
    for name,m,role in [('Model',16,'model'),('CNAB2',8,'coarse')]:
        row=study.cell(p,name,m,16,5,role)
        print(name,row['audit'])
        assert row['qualifies'] and row['audit']['unique']==3
print('SMOKE PASSED')
