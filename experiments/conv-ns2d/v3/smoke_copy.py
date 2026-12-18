from flow import jax,j,resize,scatter_copy
from bench import change,scatter_strip
import numpy as np
rng=np.random.default_rng(1042)
assert jax.default_backend()=='gpu'
for n,m in [(128,96),(96,128),(128,128),(128,32),(32,128)]:
    for ratio,a,b in [(1,resize,scatter_copy),(8,change,scatter_strip)]:
        x=j.asarray(rng.normal(size=(4,2,n//ratio,n))+1j*rng.normal(size=(4,2,n//ratio,n)))
        assert np.asarray(a(x,m)).tobytes()==np.asarray(b(x,m)).tobytes()
        print(n,m,ratio,'identical')
