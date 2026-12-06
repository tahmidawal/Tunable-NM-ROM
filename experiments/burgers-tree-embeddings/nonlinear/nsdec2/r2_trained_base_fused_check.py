"""Small local algebra check for the existing properly trained complement."""
import pickle
import numpy as np
import common as C
import model as M
from solver import Solver
import jax
import jax.numpy as jnp

assert jax.default_backend()=='gpu' and jax.config.x64_enabled
print('jax_backend=gpu',flush=True)
path=C.HERE/'out/ns2btrain/model_h9b1q8r25w128.pkl'
model=pickle.loads(path.read_bytes())
sv=Solver(5e-4,N=64,model=model,leaf='dec',lmin=2,lmax=2,base_p=1,fit_iters=1)
th=jnp.asarray(np.r_[np.linspace(-.3,.5,sv.k),[.1,-.2,.15,.05]])
c=jnp.asarray(float(C.condition(2,sv.nu)))
f=lambda theta:sv.decode(theta[:sv.k],c).at[sv.base_ids].set(theta[sv.k:sv.k+4])
y,J=M.homogeneous_value_jacobian(sv.params,th[:sv.k],c)
J=J.at[sv.base_ids,:].set(0.)
J=jnp.concatenate([J,jnp.eye(64)[:,sv.base_ids]],axis=1)
reference=jax.jacfwd(f)(th)
error=float(jnp.max(jnp.abs(J-reference)));assert error<1e-12
G=np.kron(sv.table(2,8)[2],sv.table(2,8)[2]);jn=np.asarray(J)
mass=jn.T@G@jn;diagonal=np.diag(mass)
mass+=np.diag(sv.damp*(diagonal+diagonal.mean()))
b=np.linspace(-1.,1.,64);load=jn.T@b
x=np.asarray(M.small_spd_solve(jnp.asarray(mass),jnp.asarray(load)))
rel=float(np.linalg.norm(x-np.linalg.solve(mass,load))/np.linalg.norm(x));assert rel<1e-10
moment=float(np.linalg.norm((b-G@jn@x)[sv.base_ids]));assert moment<1e-8
coef=np.asarray(f(th))[None]
theta,rendered,_=sv.fit(jnp.asarray(coef),c[None],jnp.zeros((1,sv.NT)),jnp.zeros(1,bool))
assert np.array_equal(np.asarray(rendered)[0,sv.base_ids],coef[0,sv.base_ids])
assert np.array_equal(np.asarray(theta)[0,sv.k:sv.k+4],coef[0,sv.base_ids])
batch_theta=np.stack([np.asarray(th),np.asarray(th)*.5,np.asarray(th)*2.])
batch_condition=np.array([float(c),float(c)+.1,float(c)-.2])
batched=M.render_batches(sv.redrender,batch_theta,batch_condition)
direct=np.asarray(sv.redrender(jnp.asarray(batch_theta),jnp.asarray(batch_condition)))
batch_error=float(np.max(abs(batched-direct)));assert batch_error<1e-12
row=dict(batch_render_error=batch_error,local_algebra_only=True,model_sha256=C.sha(path),base_p=1,leaf_dimension=sv.NT,
    analytic_jacobian_error=error,mass_solve_relative_error=rel,weak_polynomial_moment_residual=moment,
    exact_base_fit=True,f64=True)
print(row);C.save(C.HERE/'out/r2_trained_base_fused_check.json',row)
