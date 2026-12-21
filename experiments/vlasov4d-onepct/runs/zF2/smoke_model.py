"""Tiny cold and warm trajectory checks without access to the sealed cases."""
import sys
import numpy as np
import jax
import study as s
import audit

assert jax.default_backend()=='gpu'
kind=sys.argv[1]
w=dict(np.load('../'+audit.CKPT[kind]+'/weights.npz'))
N=kind=='N'
r=s.plan(kind)
r.update(family=kind,width=8,rule=56 if N else 32,steps=48 if N else 128)
a,k=r['train'][0]
ops=s.prepare(r,w)
n=32 if N else 16
y=s.ref(kind,n,n,r['steps'],a,k,r['frames'])
invoke,data=s.model(kind,w,ops,n,r,a,k)
d={}
cell=s.time_query(invoke,kind,y,n,k,d,data)
print(kind,cell['info'],np.median(cell['times'],axis=0),np.max(cell['error'],axis=0))
r['reference']=[n,n,r['steps']]
s.rate(kind,ops,a,k,r,d)
if not N: np.testing.assert_allclose(d['C'],d['rate_C'][31::32],atol=1e-12)
print('Smoke OK',d['proj'].shape,d['slice'].shape)
