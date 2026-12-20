"""Check sign, symbols, real/complex agreement, and the linear split reversal."""
import jax
import numpy as np
import schemes as g
import study as s
import physics as p

assert jax.default_backend()=='gpu'
a,k=.001,.5
n=16
r=s.plan('L')
x=8
f=p.solve('L',x,n,a,k,64)
for arm in ('FFT','FD8','Delta','Lin2','Lin4'):
    _,y,_,_=g.query((arm,x,n,64),'L',n,r,a,k)()
    assert y.shape==(4,)+(n,)*4
    if arm=='FFT': np.testing.assert_allclose(y[:,::2,::2],f,atol=2e-13)
    print(arm,float(y.mean()),np.max(abs(y[:,::2,::2]-f)))
for fourth in (False,True):
    z,op=g.linear_init('L',n,fourth,a,k,.25)
    h=g.linear_steps(fourth,4,z,op,16)
    _,rev=g.linear_init('L',n,fourth,a,k,-.25)
    revh=g.linear_steps(fourth,4,h[-1]*rev[0],rev,16)
    np.testing.assert_allclose(revh[-1],z/op[0],atol=1e-13)
print('order')
sym=np.array([[float(h[1]) for h in g.symbols(n,True)] for n in (8,16,32)])
print(sym,np.log2(abs((sym[1]-1)/(sym[2]-1))))
