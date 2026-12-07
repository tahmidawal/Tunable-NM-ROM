"""Small decoder arithmetic fixture; synthetic weights are never a flow result."""
import common as C
import model as M
import numpy as np
import jax,jax.numpy as jnp
rng=np.random.default_rng(2026120701);basis=np.linalg.qr(rng.normal(size=(21,8)))[0]
p=M.init(jax.random.PRNGKey(2026120701),basis,32)
z=jnp.asarray(rng.normal(size=(7,8)));c=jnp.linspace(-1.,1.,7)
y,J=M.value_jacobian(p,z,c);expected=jax.vmap(jax.jacfwd(lambda z,c:M.decode(p,z,c),argnums=0))(z,c)
err=float(jnp.max(jnp.abs(J-expected)));value=float(jnp.max(jnp.abs(y-M.decode(p,z,c))))
euler=float(jnp.max(jnp.abs(jnp.einsum('nik,nk->ni',J,z)-y)))
x=jnp.asarray(rng.normal(size=(7,21)));loss,grad=jax.value_and_grad(M.loss)(p,x,c)
assert err<1e-12 and value<1e-12 and euler<1e-12
assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(grad))
record=dict(meta=C.metadata(),value_max_error=value,jacobian_max_error=err,euler_homogeneity_max_error=euler,synthetic_loss=float(loss),status='passed',trained_flow_model=False)
C.save(C.HERE/'evidence/model_arithmetic.json',record);print({k:v for k,v in record.items() if k!='meta'})
