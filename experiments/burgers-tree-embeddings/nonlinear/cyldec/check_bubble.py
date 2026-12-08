"""Full polynomial-complement control: exact representation and nonzero evolution."""
import common as C
import numpy as np
import jax.numpy as jnp
from atree import dg,tree as T
from mixed import Solver

sv=Solver(kind='bubble',q=6,base=3,lmax=1,body=False,poisson_tol=1e-10)
rng=np.random.default_rng(2026120701);n=7;base=rng.normal(size=(n,2,3,3));z=rng.normal(size=(n,sv.space.k))
level=np.zeros(n,int);full=sv.space.decode(base,z,level,np.ones(n));bfit,zfit,error=sv.space.fit(full,level)
assert np.max(np.asarray(error))<1e-25
assert np.max(abs(np.asarray(bfit)-base))<1e-12 and np.max(abs(np.asarray(zfit)-z))<1e-12
l,ii=T.uniform(0,2,sv.roots);u=dg.project(sv.ref,2,l,ii,sv.q0,2,sv.roots,sv.lengths)
red=(ii[:,0]==2)&(ii[:,1]==1);z=np.zeros((len(l),sv.space.k));z[red]=.001*rng.normal(size=(int(red.sum()),sv.space.k))
mesh,pref,g,vg,info,b,z,rr,lev,p,active,sparse=sv.setup_mixed(l,ii,u,z,red)
state=sv.advance_mixed(b,z,b,jnp.zeros((mesh.Lp*9,2)),jnp.zeros_like(z),p,jnp.zeros_like(p),jnp.array(0.),lev,rr,active,sparse,
                      mesh.invh,mesh.geo,mesh.chi,g,vg,1e-4,4)
new,nz=state[:2];new.block_until_ready();div=float(jnp.linalg.norm(g['D']@new.ravel()+g['bc']));change=float(jnp.linalg.norm(nz-z))
assert div<1e-10 and change>0 and np.isfinite(np.asarray(new)).all()
C.save(C.HERE/'evidence/bubble.json',dict(meta=C.metadata(),trained_flow_model=False,polynomial_enrichment_dimension=sv.space.k,
       reconstruction_squared_error_max=float(np.max(np.asarray(error))),weak_divergence_load_norm=div,coordinate_change_norm=change,
       note='Untrained full polynomial complement, to control the representation format and acceptance test. Local correctness fixture only.'))
print('polynomial complement',sv.space.k,'reconstruction',float(np.max(np.asarray(error))),'divergence',div,flush=True)
