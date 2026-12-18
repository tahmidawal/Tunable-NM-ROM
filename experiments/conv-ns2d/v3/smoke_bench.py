import bench as b
import numpy as np
from flow import draw
b.N=128
u=b.initial(128,draw(41,1)[0])
for kind in ('FD','strip'):
    start,finish=b.narrow(kind,64)
    v=finish((b.strip if kind=='strip' else b.arakawa)(64,40)(start(u),.00003))
    ref=v[:,:,:16]*.8
    err=b.direct(v,ref)
    independent=np.sqrt(np.asarray(b.independent(v,ref)).sum((1,2))/np.mean(np.sum(np.asarray(ref[0])**2,axis=0)))
    print(kind,float(np.max(abs(err-independent))))
    assert b.jax.default_backend()=='gpu' and np.max(abs(err-independent))<1e-12
