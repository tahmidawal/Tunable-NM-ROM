"""Directional derivative qualification for the optional tangent training loss."""
import numpy as np
import argparse
import common as C
import model as M
import jax
import jax.numpy as jnp

ap=argparse.ArgumentParser();ap.add_argument('--homogeneous',action='store_true');a=ap.parse_args()
rng=np.random.default_rng(83)
p=M.init(jax.random.PRNGKey(8),3,np.eye(16)[:,1:],16)
x=rng.normal(size=(8,16));x[:,0]=0;x/=np.linalg.norm(x,axis=1,keepdims=True)
d=rng.normal(size=x.shape);d[:,0]=0;d-=x*np.sum(x*d,axis=1,keepdims=True);d/=np.linalg.norm(d,axis=1,keepdims=True)
x,d=map(jnp.asarray,(x,d));c=jnp.linspace(-1,1,8);key=jax.random.PRNGKey(9)
fun=jax.jit(lambda pp:M.autoencoder_loss(pp,x,c,key,d,.25,a.homogeneous))
value,grad=jax.value_and_grad(fun)(p)
direction=jax.tree_util.tree_map(lambda v:jnp.asarray(rng.normal(size=v.shape))*.03,p)
ad=sum(float(jnp.sum(a*b)) for a,b in zip(jax.tree_util.tree_leaves(grad),jax.tree_util.tree_leaves(direction)))
eps=1e-5
plus=jax.tree_util.tree_map(lambda a,b:a+eps*b,p,direction)
minus=jax.tree_util.tree_map(lambda a,b:a-eps*b,p,direction)
fd=float((fun(plus)-fun(minus))/(2*eps))
updated=jax.tree_util.tree_map(lambda a,b:a-.001*b,p,grad)
res=dict(loss=float(value),updated_loss=float(fun(updated)),autodiff_direction=ad,finite_difference_direction=fd,absolute_difference=abs(ad-fd),meta=C.metadata())
assert res['absolute_difference']<1e-8,res
assert res['updated_loss']<res['loss'],res
res['status']='passed';res['homogeneous']=a.homogeneous
name='smoke_training_homogeneous.json' if a.homogeneous else 'smoke_training.json'
C.save(C.HERE/'out'/name,res);print(res,flush=True)
