import sites as s
import numpy as np
import three as a
import wide_train as t
s.configure(1,16)
zs=a.training(1,4)
x,v=s.streamed(zs)
u,w=a.factors(1,t.make_data(1,zs))
for b,c in ((x,u),(v,w)):
    np.testing.assert_allclose(b[:,:8]@b[:,:8].T,c[:,:8]@c[:,:8].T,atol=2.e-7)
print('leading subspaces agree')
