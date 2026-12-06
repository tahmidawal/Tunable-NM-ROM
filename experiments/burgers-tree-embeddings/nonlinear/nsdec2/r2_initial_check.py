"""Short native initial-resolution diagnostic; no benchmark timing claims."""
import time
import numpy as np
import jax.numpy as jnp
import common as C
from treesolver import TreeSolver
from treeops import geometry
from bench import ns_cases as NS
case=NS.CASES[1];rows=[];started=time.perf_counter()
x=(np.arange(256)+.5)/256;X,Y=np.meshgrid(x,x,indexing='ij');truth=NS.velocity(X,Y,case)
for lmax in (5,6,7):
 sv=TreeSolver(case['nu'],tol=.0003,lmax=lmax)
 lev,idx,kind,theta,_=sv.adapt(lambda x:NS.vorticity(x[...,0],x[...,1],case))
 mesh,g=geometry(sv.ref,lev,idx);cc=np.zeros((mesh.Lp,16));cc[:mesh.L]=sv.coefficients(lev,kind,theta).reshape(-1,16)
 psi,it,res=sv.poisson(jnp.asarray(cc),jnp.zeros_like(jnp.asarray(cc)),g)
 uv=sv.fields(dict(lev=lev,idx=idx,psi=np.asarray(psi)[:mesh.L].reshape(-1,4,4)),256)
 error=float(np.sqrt(sum(np.sum((a-b)**2) for a,b in zip(uv,truth))/sum(np.sum(b*b) for b in truth)))
 row=dict(case=case['case'],max_level=lmax,actual_max_level=int(lev.max()),leaves=mesh.L,initial_velocity_error=error,poisson_residual=float(res),cg_iterations=int(it))
 rows.append(row);print(row,flush=True)
 if time.perf_counter()-started>45:break
C.save(C.HERE/'out/r2_native_initial.json',dict(rows=rows,diagnostic='initial analytic velocity; not evolved benchmark accuracy'))
