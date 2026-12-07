"""Algebra and short complete-trajectory equivalence for host tree pressure LU."""
import common as C
import time
import numpy as np
import jax.numpy as jnp
from implicit import Solver as CG
from direct_implicit import Solver as Direct

start=time.perf_counter();rows=[]
for degree in (2,3):
    cg=CG(p=degree,lmax=2,dt_factor=.1,poisson_tol=1e-11);direct=Direct(p=degree,lmax=2,dt_factor=.1,poisson_tol=1e-11)
    l,idx,u=cg.initial();m,pr,g,info,uc,pc=cg.setup(l,idx,u);md,pd,gd,di,ud,p0=direct.setup(l,idx,u)
    rng=np.random.default_rng(2026120701);rhs=np.zeros_like(np.asarray(pc));rhs[:len(l)*pr.P**2]=rng.normal(size=len(l)*pr.P**2);rhs=jnp.asarray(rhs)
    xc,it,rc=cg.psolve(rhs,pc,g);xd,_,rd=direct.psolve(rhs,p0,gd);xd.block_until_ready()
    gap=float(np.linalg.norm(np.asarray(xc-xd))/np.linalg.norm(np.asarray(xd)))
    assert gap<1e-8 and float(rd)<1e-10,(gap,rd)
    row=dict(degree=degree,leaves=len(l),pressure_relative_difference=gap,cg_residual=float(rc),direct_residual=float(rd),cg_iterations=int(it),
             projected_velocity_max_difference=float(np.max(abs(np.asarray(uc-ud)))),factor_nonzeros=di['direct_factor_nonzeros'])
    rows.append(row);print(row,flush=True)
statec,ic=cg.run(.002,.002);stated,idirect=direct.run(.002,.002)
gap=float(np.linalg.norm(statec[2]-stated[2])/np.linalg.norm(statec[2]));assert gap<1e-8,gap
C.save(C.HERE/'evidence/direct_pressure.json',dict(meta=C.metadata(),algebra=rows,complete_short_velocity_gap=gap,
       local_elapsed_seconds=time.perf_counter()-start,note='Local equivalence fixture only; no table timings or force qualification.'))
print('complete short velocity gap',gap,flush=True)
