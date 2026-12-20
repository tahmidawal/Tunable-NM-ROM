"""Tiny equality, sampled rollout and grid checks using development inputs only."""
import sites as s
import numpy as np
import three as a
import wider as w
import wide_train as t
import jax
import jax.numpy as j
s.configure(1,16)
z=a.dev(1)[0]
h=t.make_data(1,a.training(1,3))
X,V=a.factors(1,h)
ops=a.operators(1,X,V)
u=a.truncate(ops,16,20)
v=s.model(ops,16,20,24)
spec=('Full',16,20,24,64)
y,c=a.simulate(z,u,8,'Factor')
o,q=s.batch(z[None],v,8,spec,'both')
np.testing.assert_allclose(y,o[0],atol=1e-12)
np.testing.assert_allclose(c[0],q[0][0],atol=1e-12)
ref=y-w.bg(z,16),c
for num in (12,20,24):
    args=s.model(ops,16,20,num)
    print(num,s.evaluate(z,a.cast(args,32),(*spec[:-1],32),8,ref)[0])
for name in s.METHODS:
    q=(name,12,24,32)
    print(name,s.evaluate(z,s.e.bundle(1,q),q,14,ref)[0])
print(jax.devices())
