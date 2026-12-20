"""Check native background fusion against the original timed implementation."""
import schemes as g
import study as s
import numpy as np
import jax
assert jax.default_backend()=='gpu'
n=32
a,k=.032,.5
F=s.eq('N',n)
seed,op=g.encode('N','Delta',n,n,a,k,.3,8,F)
orig=g.solve('N',True,8,seed,op,1)+F
_,test,_,_=g.query(('Delta',n,n,8),'N',n,s.plan('N'),a,k)()
np.testing.assert_allclose(orig,test,atol=1e-13,rtol=1e-13)
np.testing.assert_allclose(s.lift('N',np.asarray(orig[0]),n,n),test[0],atol=1e-12)
print('Native background fusion and host reference pass',np.max(abs(orig-test)))
