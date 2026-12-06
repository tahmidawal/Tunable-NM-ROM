import common as C
import model as M
import jax
import jax.numpy as jnp
import numpy as np
p=M.init(jax.random.PRNGKey(8),5,np.eye(16),32)
z=jax.random.normal(jax.random.PRNGKey(2),(7,5),dtype=jnp.float64);c=jnp.linspace(-1.,1.,7)
y,j=M.homogeneous_value_jacobian(p,z,c)
y0=M.decode(p,z,c,True)
j0=jax.vmap(jax.jacfwd(lambda z,c:M.decode(p,z,c,True),0))(z,c)
row=dict(value=float(jnp.max(jnp.abs(y-y0))),jacobian=float(jnp.max(jnp.abs(j-j0))))
assert row['value']<1e-13 and row['jacobian']<1e-13,row
print(row);C.save(C.HERE/'out/r2_jacobian.json',row)
