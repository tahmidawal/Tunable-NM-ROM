"""Verify cached half-step runs reset state and agree with fresh instances."""
import numpy as np
import common as C
from solver import Solver
from treesolver import TreeSolver
rows=[]
f=lambda x:np.sin(2*np.pi*x[...,0])*np.sin(2*np.pi*x[...,1])
for native in (False,True):
 if native:
  make=lambda factor:TreeSolver(.001,lmin=2,lmax=2,check_dt=.005,dt_factor=factor)
  initial=f
 else:
  make=lambda factor:Solver(.001,N=32,lmin=2,lmax=2,check_dt=.005,dt=.0005*factor)
  x=(np.arange(32)+.5)/32;X,Y=np.meshgrid(x,x,indexing='ij');initial=lambda:f(np.stack([X,Y],-1))
 sv=make(1.);sv.run(initial,[.01])
 if native:sv.dt_factor*=.5
 else:sv.dt*=.5
 cached,_=sv.run(initial,[.01]);fresh,info=make(.5).run(initial,[.01])
 if native:
  error=max(float(np.max(abs(a[key]-b[key]))) for a,b in zip(cached,fresh) for key in ('theta','psi'))
 else:error=max(float(np.max(abs(a['theta']-b['theta']))) for aa,bb in zip(cached,fresh) for a,b in zip(aa,bb))
 assert error<1e-12
 rows.append(dict(native=native,max_cached_fresh_difference=error))
print(rows);C.save(C.HERE/'out/r2_half_cache_check.json',dict(rows=rows))
