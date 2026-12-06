import pickle
import numpy as np
import common as C
import model as M
import jax
import jax.numpy as jnp
p=pickle.loads((C.HERE/'out/ns2r2train/model_r2h9q8w32.pkl').read_bytes())
params=jax.tree_util.tree_map(jnp.asarray,p['params']);z=jax.random.normal(jax.random.PRNGKey(4),(256,9),dtype=jnp.float64)
y,j=M.homogeneous_value_jacobian(params,z,jnp.linspace(-1,1,len(z)))
j=jnp.concatenate([j,jnp.broadcast_to(jnp.eye(64)[:,:1],(len(z),64,1))],axis=-1)
a=jnp.einsum('nqi,nqj->nij',j,j)+jnp.eye(10)*1e-10;b=jax.random.normal(jax.random.PRNGKey(5),(len(z),10),dtype=jnp.float64)
x=jax.jit(M.small_spd_solve)(a,b);reference=jnp.linalg.solve(a,b[...,None])[...,0]
error=float(jnp.max(jnp.linalg.norm(x-reference,axis=1)/jnp.linalg.norm(reference,axis=1)))
residual=float(jnp.max(jnp.linalg.norm(jnp.einsum('nij,nj->ni',a,x)-b,axis=1)/jnp.linalg.norm(b,axis=1)))
assert error<1e-11 and residual<1e-11
row=dict(max_relative_solution_error=error,max_relative_residual=residual)
print(row);C.save(C.HERE/'out/r2_spd.json',row)
