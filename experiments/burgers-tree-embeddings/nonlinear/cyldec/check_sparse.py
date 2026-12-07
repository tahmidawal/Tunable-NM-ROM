"""Gathered reduced-leaf evaluation equals full padded evaluation."""
import common as C
import numpy as np
import jax,jax.numpy as jnp
from space import Space
from solenoidal import complement
import model as M
rng=np.random.default_rng(2026120701);E,_=complement(8,4);basis=np.linalg.qr(rng.normal(size=(E.shape[1],8)))[0]
a=dict(q=8,base=4,k=8,params=M.init(jax.random.PRNGKey(2026120701),basis,32),pod={l:basis for l in range(6)})
b=jnp.asarray(rng.normal(size=(64,2,4,4)));z=jnp.asarray(rng.normal(size=(64,8)));l=jnp.arange(64)%6;R=jnp.asarray(rng.normal(size=(64,2,8,8)))
rows=[]
for kind in ('trained','pod','poly'):
    for n in (0,7,31):
        ids=np.arange(n)*2;red=np.zeros(64);red[ids]=1;size=32
        sparse=dict(ids=jnp.asarray(np.pad(ids,(0,size-n),constant_values=63)),valid=jnp.asarray(np.arange(size)<n,dtype=jnp.float64))
        s=Space(a,kind);x=s.decode(b,z,l,jnp.asarray(red));y=s.decode_sparse(b,z,l,sparse)
        r0=s.rate(R,z,l,jnp.asarray(red));r1=jax.jit(s._rate_sparse)(R,z,l,sparse)
        err=float(jnp.max(abs(x-y)));rate=float(jnp.max(abs(r0[1]-r1[1])))
        assert err<1e-12 and rate<1e-12
        rows.append(dict(kind=kind,reduced_leaves=n,value_max_gap=err,rate_max_gap=rate))
C.save(C.HERE/'evidence/sparse.json',dict(meta=C.metadata(),checks=rows,trained_flow_model=False));print(rows,flush=True)
