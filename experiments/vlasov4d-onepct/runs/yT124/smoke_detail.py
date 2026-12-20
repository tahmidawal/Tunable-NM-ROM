import broad_bench as e
from verify_wide import check_detail
import numpy as np
import jax
for d in [1,2]:
    z=e.w.cases(d,1)[1]
    saved={}
    ref,obs,_=e.t.reference(d,z,saved)
    spec=('FFT4',12,20,32)
    ops=e.bundle(d,spec)
    a=z.astype('f')[None]
    y,o=e.batched(a,ops,8,spec,'check')
    score,*rest=jax.device_get(e.details(y[0],(o[0][0],o[1][0]),z,ref,obs))
    replay,_=check_detail(np.concatenate([g.ravel() for g in rest]),saved,d,e.N,False)
    print(d,score,replay)
    np.testing.assert_allclose(replay,score,atol=1e-8)
