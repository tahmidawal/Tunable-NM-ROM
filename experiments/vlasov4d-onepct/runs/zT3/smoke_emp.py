"""Tiny GB10 check for both operator rules and exact grouped phase contraction."""
import empirical as m
import sites as s
import numpy as np
import jax.numpy as j
s.configure(1,16)
m.install()
zs=m.a.training(1,3)
blocks=m.t.make_data(1,zs)
X,V=m.a.factors(1,blocks)
ops=m.a.operators(1,X,V)
H=m.a.compress(blocks,X,V).reshape(12,X.shape[1],V.shape[1])
A=m.a.truncate(ops,16,16)[0]
F,d=m.position(A,H)
z=m.a.dev(1)[0]
y=s.batch(z[None],s.model(ops,16,16,24),6,('Full',16,16,24,64),'dense')
for method in ['EQ','DEIM']:
    for rule,T in m.process(method,X[:,:16],F,False,[8,16]):
        print(method,len(rule['ids']),np.linalg.norm(T))
    args=m.assemble(ops,16,16,None,rule,T)
    velocity=[]
    for i in range(2):
        W=m.velocity(A,d,rule['ids'][i::2])
        rec,Y=next(m.process(method,A[1],W,True,[10]))
        velocity.append(rec)
    spec=('Joint'+method,16,16,160010,64)
    q=m.rebuild(ops,None,H,spec,{'x':rule,'v':velocity})
    u=s.batch(z[None],q,6,spec,'dense')
    print(np.linalg.norm(y-u))
    assert np.isfinite(u).all()
full=m.assemble(ops,16,16,None,dict(ids=np.arange(24)),A[0].T,[(A[5],A[1].T)]*2)
np.testing.assert_allclose(y,s.batch(z[None],full,6,spec,'dense'),atol=1e-12)
print('full phase agrees')
