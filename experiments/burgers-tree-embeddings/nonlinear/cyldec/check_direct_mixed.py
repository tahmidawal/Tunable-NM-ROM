"""Nonzero reduced-coordinate pressure-backend equivalence; synthetic weights."""
import common as C
import time
import numpy as np
import jax,jax.numpy as jnp
from atree import dg,tree as T
from mixed import Solver as CG
from direct_mixed import Solver as Direct
from solenoidal import complement
import model as M

start=time.perf_counter();rng=np.random.default_rng(2026120701)
E,_=complement(6,3);basis=np.linalg.qr(rng.normal(size=(E.shape[1],4)))[0]
a=dict(q=6,base=3,k=4,params=M.init(jax.random.PRNGKey(2026120701),basis,32),pod={l:basis for l in range(3)})
rows=[]
for kind in ('trained','pod'):
    states=[];metrics=[]
    for factory in (CG,Direct):
        sv=factory(artifact=a,kind=kind,allow_synthetic=True,lmax=1,body=False,poisson_tol=1e-11)
        l,ii=T.uniform(0,2,sv.roots);u=dg.project(sv.ref,2,l,ii,sv.q0,2,sv.roots,sv.lengths)
        red=(ii[:,0]==2)&(ii[:,1]==1);z=np.zeros((len(l),4));z[red]=np.array([.001,.0005,-.0003,.0002])
        mesh,pref,g,vg,info,b,z,rr,level,p,active,sparse=sv.setup_mixed(l,ii,u,z,red)
        state=sv.advance_mixed(b,z,b,jnp.zeros((mesh.Lp*9,2)),jnp.zeros_like(z),p,jnp.zeros_like(p),jnp.array(0.),
                    level,rr,active,sparse,mesh.invh,mesh.geo,mesh.chi,g,vg,1e-4,4)
        new,nz=state[:2];new.block_until_ready();full=np.asarray(sv.space.decode_sparse(new,nz,level,sparse))
        div=float(jnp.linalg.norm(g['D']@new.ravel()+g['bc']));change=float(jnp.linalg.norm(nz-z))
        assert np.isfinite(full).all() and div<1e-10 and change>0
        states.append(full);metrics.append(dict(divergence_load_norm=div,latent_change_norm=change,pressure_residual=float(state[-2])))
    gap=float(np.max(abs(states[0]-states[1])));assert gap<1e-10
    rows.append(dict(kind=kind,full_field_max_difference=gap,cg=metrics[0],direct=metrics[1]));print(rows[-1],flush=True)
C.save(C.HERE/'evidence/direct_mixed.json',dict(meta=C.metadata(),checks=rows,trained_flow_model=False,
         local_elapsed_seconds=time.perf_counter()-start,note='Synthetic nonzero coordinate mechanics only; no trained-flow result or timing comparison.'))
