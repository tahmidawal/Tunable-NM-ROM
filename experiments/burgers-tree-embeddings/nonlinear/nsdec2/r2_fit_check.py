import pickle
import numpy as np
import common as C
import model as M
import jax
import jax.numpy as jnp
p=pickle.loads((C.HERE/'out/ns2r2train/model_r2h7q4w32.pkl').read_bytes());params=p['params']
z=jax.random.normal(jax.random.PRNGKey(44),(64,7),dtype=jnp.float64);cf=jnp.linspace(-1.,1.,64)
x=M.decode(jax.tree_util.tree_map(jnp.asarray,params),z,cf,True)
fit,_=M.fitting_functions(params,7,5,homogeneous=True,fused_solve=True)
reference,_=M.fitting_functions(params,7,5,homogeneous=True,fused_solve=False)
args=(x,cf,jnp.zeros((64,8)),jnp.zeros(64,bool))
t,y,e=fit(*args);tr,yr,er=reference(*args)
difference=float(jnp.max(jnp.abs(y-yr)));assert difference<1e-10
row=dict(max_fitted_coefficient_difference=difference,max_objective_difference=float(jnp.max(jnp.abs(e-er))))
print(row);C.save(C.HERE/'out/r2_fit_smoke.json',row)
