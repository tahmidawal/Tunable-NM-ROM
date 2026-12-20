import numpy as np
import jax
import longer as l
import beams as p
import long_fit as f
assert jax.default_backend()=='gpu'
l.setup()
a,k=p.cases('train')[0]
original=p.stream((16,24),a,k,p.STEPS,frames=24)
for u,v in zip(l.stream(16,24,p.STEPS,a,k),original,strict=True):
    np.testing.assert_allclose(u,v[0],atol=1e-12)
cov=f.moments(u)
w={}
U=f.fit_axis(np.asarray(cov[0]),6,42,'x',w,3)
V=f.fit_axis(np.asarray(cov[1]),4,43,'v',w,3)
print('Extended stream, coordinate fitting and projection',f.reduce(u,U,V).shape)
