"""Conservation and tangent checks on a mixed tree with level jumps."""
import numpy as np
import common as C
import model as M
from solver import Solver
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64',True)
rng=np.random.default_rng(7);q=4;k=3
basis=np.eye(q*q)[:,1:]
params=M.init(jax.random.PRNGKey(1),k,basis,16)
model=dict(params=params,k=k,q=q,pod={l:basis for l in C.LEVELS})
sv=Solver(.001,N=64,model=model,leaf='dec',lmin=1,lmax=2,adapt=False)
t=rng.normal(size=(4,k+2))*.15;t[:,-1]=1.2
groups=[dict(level=1,kind='poly',ids=np.array([0,1,2]),theta=rng.normal(size=(3,16))*.05),
        dict(level=2,kind='dec',ids=np.array([10,11,14,15]),theta=t)]
state,ids,masks=sv.pack(groups)
advance,rhs,render=sv.kernel(groups)
rr=rhs(state,ids,masks)
eps=1e-7
plus=render(tuple(x+eps*y for x,y in zip(state,rr)),ids,masks)
minus=render(tuple(x-eps*y for x,y in zip(state,rr)),ids,masks)
rate=np.asarray((plus-minus)/(2*eps));w=np.asarray(render(state,ids,masks))
rgrid=np.asarray(sv.rhs_grid(w))
R=dict(mean_rate=float(rate.mean()),grid_mean_rate=float(rgrid.mean()),
       enstrophy_rate=float(np.mean(w*rate)),grid_enstrophy_rate=float(np.mean(w*rgrid)),
       enstrophy_action_difference=float(np.mean(w*(rate-rgrid))),
       render_numpy_difference=float(np.max(np.abs(sv.render_numpy(groups)-w))))
new=advance(state,ids,masks,1e-5,4)
wn=np.asarray(render(new,ids,masks))
R['integrated_mean_drift']=float(wn.mean()-w.mean())
R['integrated_enstrophy_change']=float(np.mean(wn**2-w**2))
assert abs(R['mean_rate'])<1e-7,R
assert R['enstrophy_rate']<0,R
assert abs(R['enstrophy_action_difference'])<1e-7,R
assert R['render_numpy_difference']<1e-12,R
assert abs(R['integrated_mean_drift'])<1e-8,R
assert R['integrated_enstrophy_change']<0,R
R['status']='passed';R['meta']=C.metadata()
C.save(C.HERE/'out/smoke_mixed.json',R);print(R,flush=True)
