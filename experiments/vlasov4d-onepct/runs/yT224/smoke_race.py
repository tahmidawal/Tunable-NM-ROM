import race as t
import numpy as np
param=(.87,.36)
for d in (1,2):
    for method in (*t.GRID,'RankHi','Lin'):
        states=[]
        for frames in (1,4):
            enc,step,out=t.plan((method,8,12,8),10,d,param,None,frames)
            z=out(step(enc()))
            states.append(z[-1])
        np.testing.assert_allclose(*states,atol=1.e-10)
        print(d,method,np.linalg.norm(np.asarray(states[-1])))
t.limit.__name__
import jax
for cfg in (None,{"xla_gpu_autotune_level":0}):
    X=jax.ShapeDtypeStruct((10,),np.float64)
    print(t.initialize.lower('FFT',X,X,.87,.36,.1).compile(compiler_options=cfg).memory_analysis())
