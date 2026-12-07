"""A nonzero synthetic reduced leaf exercises the complete mixed step.

This tests mechanics using random weights, never a trained flow or comparison.
"""
import common as C
import numpy as np
import jax,jax.numpy as jnp
from atree import dg,tree as T
from mixed import Solver
from solenoidal import complement
import model as M
rng=np.random.default_rng(2026120701);E,_=complement(8,4);basis=np.linalg.qr(rng.normal(size=(E.shape[1],8)))[0]
a=dict(q=8,base=4,k=8,params=M.init(jax.random.PRNGKey(2026120701),basis,32),pod={l:basis for l in range(6)})
rows=[]
for kind in ('trained','pod'):
    sv=Solver(artifact=a,kind=kind,allow_synthetic=True,lmax=1,body=False,poisson_tol=1e-10)
    l,ii=T.uniform(0,2,sv.roots);u=dg.project(sv.ref,2,l,ii,sv.q0,2,sv.roots,sv.lengths)
    red=(ii[:,0]==2)&(ii[:,1]==1);z=np.zeros((len(l),8));z[red]=.001*rng.normal(size=(int(red.sum()),8))
    mesh,pref,g,vg,info,b,z,rr,level,p,active,sparse=sv.setup_mixed(l,ii,u,z,red)
    old=b;fo=jnp.zeros((mesh.Lp*16,2));dzo=jnp.zeros_like(z);phi=jnp.zeros_like(p)
    state=sv.advance_mixed(b,z,old,fo,dzo,p,phi,jnp.array(0.),level,rr,active,sparse,mesh.invh,mesh.geo,mesh.chi,g,vg,1e-4,4)
    new,nz=state[:2];new.block_until_ready();full=np.asarray(sv.space.decode_sparse(new,nz,level,sparse))
    div=float(jnp.linalg.norm(g['D']@new.ravel()+g['bc']));change=float(jnp.linalg.norm(nz-z))
    assert np.isfinite(full).all() and div<1e-10 and change>0
    row=dict(kind=kind,reduced_leaves=int(red.sum()),divergence_load_norm=div,latent_change_norm=change,
             pressure_residual=float(state[-2]),velocity_residual=float(state[-1]),steps=4,dt=1e-4)
    rows.append(row);print(row,flush=True)
C.save(C.HERE/'evidence/reduced_step.json',dict(meta=C.metadata(),checks=rows,trained_flow_model=False))
