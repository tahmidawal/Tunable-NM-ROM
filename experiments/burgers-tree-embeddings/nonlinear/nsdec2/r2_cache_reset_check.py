"""Local short-trajectory check of code-cache reuse across adaptive tolerances."""
import numpy as np
import common as C
from solver import Solver
from treesolver import TreeSolver
rows=[]
f=lambda x:np.sin(6*np.pi*x[...,0])*np.sin(4*np.pi*x[...,1])
for native in (False,True):
 if native:
  make=lambda tol:TreeSolver(.001,tol=tol,lmin=2,lmax=3,check_dt=.005,dt_factor=.5)
  initial=f
 else:
  make=lambda tol:Solver(.001,N=32,tol=tol,lmin=2,lmax=3,check_dt=.005,dt=.00025)
  x=(np.arange(32)+.5)/32;X,Y=np.meshgrid(x,x,indexing='ij');initial=lambda:f(np.stack([X,Y],-1))
 sv=make(.1);sv.run(initial,[.01]);sv.tol=1e-5
 cached,_=sv.run(initial,[.01]);fresh,_=make(1e-5).run(initial,[.01])
 if native:
  assert all(np.array_equal(a['lev'],b['lev']) and np.array_equal(a['idx'],b['idx']) for a,b in zip(cached,fresh))
  err=max(float(np.max(abs(a[k]-b[k]))) for a,b in zip(cached,fresh) for k in ('theta','psi'))
 else:
  assert all([(g['level'],g['kind'],g['ids'].tolist()) for g in a]==[(g['level'],g['kind'],g['ids'].tolist()) for g in b] for a,b in zip(cached,fresh))
  err=max(float(np.max(abs(a['theta']-b['theta']))) for aa,bb in zip(cached,fresh) for a,b in zip(aa,bb))
 assert err<1e-10
 rows.append(dict(native=native,max_cached_fresh_difference=err))
print(rows);C.save(C.HERE/'out/r2_cache_reset_check.json',dict(local_algebra_only=True,rows=rows))
