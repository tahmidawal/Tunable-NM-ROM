import tempfile
from pathlib import Path
import numpy as np
from calibrate import setup,Sym,clock,jax
from delivery import make,sample
from audit4 import replay
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision=='highest'
cfg=setup()
cfg.update(score=32)
with tempfile.TemporaryDirectory(dir='.tmp') as tmp:
    run=Sym('easy',cfg,dict(rows=[],setups=[]),clock()+300,Path(tmp))
    p=run.panel('Model',cfg['models']['Model'][0])
    inputs=p.inputs(64,0)
    for mode in ['direct','legacy']:
        p.cfg['tiled']=mode=='direct'
        _,invoke=make(p,cfg,'Model',10,128,128,mode,False)
        _,y,z,_=invoke(inputs,True)
        x=sample(y,cfg,128)
        np.testing.assert_allclose(x,replay(p,cfg,128,128,mode,**jax.tree.map(np.asarray,z)),rtol=0,atol=1e-10)
        if mode=='direct':
            a=x
        else:
            print('sample difference',np.max(abs(x-a)))
            np.testing.assert_allclose(a,x,rtol=0,atol=1e-10)
print('SMOKE PASSED')
