"""Separate initial-pressure and projection-splitting startup stability effects."""
import common as C
import time
import numpy as np
import jax,jax.numpy as jnp
from implicit import Solver

start=time.perf_counter();sv=Solver(p=3,lmax=4,tol=.01,poisson_tol=1e-8)
l,idx,u0=sv.initial();mesh,pref,g,info,u0,pzero=sv.setup(l,idx,u0);vg=sv.viscous(l,idx)
rate=sv.rhs(u0,mesh.invh,mesh.geo,mesh.chi);pp,_,_=sv.psolve(-(g['D']@rate.ravel()),pzero,g)
rows=[]
for consistent,factor in ((False,3.2),(True,3.2),(True,1.6),(True,6.4)):
    u=u0;old=u;p=pp if consistent else pzero;phi=jnp.zeros_like(p);dto=jnp.array(0.);t=0.;steps=0;sv.dt_factor=factor
    maximum=0.;status='ok'
    while t<.012-1e-12:
        end=min(t+.002,.012);n=int(np.ceil((end-t)/sv.timestep(mesh,u)));dt=(end-t)/n
        u,old,p,phi,dto,ip,iv,ep,ev,tent=sv.advance_im(u,old,p,phi,dto,mesh.invh,mesh.geo,g,vg,dt,n);u.block_until_ready();t=end;steps+=n
        maximum=float(jnp.max(abs(u)))
        if not np.isfinite(maximum) or maximum>100:status='unstable';break
    row=dict(consistent_initial_pressure=consistent,dt_factor=factor,status=status,reached=t,steps=steps,max_coefficient=maximum,
             poisson_residual=float(ep),velocity_residual=float(ev));rows.append(row);print(row,flush=True)
C.save(C.HERE/'evidence/startup_step.json',dict(meta=C.metadata(),rows=rows,elapsed_seconds=time.perf_counter()-start,
       note='Local startup stability fixture; no benchmark timings or developed-force admission.'))
