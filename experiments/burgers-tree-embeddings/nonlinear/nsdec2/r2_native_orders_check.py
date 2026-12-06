import common as C
import numpy as np
from treesolver import TreeSolver
from treesolver_high import HighTreeSolver
rows=[]
for cls,kwargs in ((TreeSolver,dict(psi_q=4)),(TreeSolver,dict(psi_q=6)),(HighTreeSolver,dict(psi_q=6,poly_q=8))):
 sv=cls(1e-3,lmin=2,lmax=2,tol=100,check_dt=.005,**kwargs)
 saved,info=sv.run(lambda p:np.sin(2*np.pi*p[...,0])*np.sin(2*np.pi*p[...,1]),[.01])
 assert np.isfinite(sv.fields(saved[-1],64)).all() and info['max_poisson_residual']<1e-7
 assert info['poisson_diagnostics_scope']=='all RK, setup, predictor solves'
 rows.append(dict(vorticity_order=info['vorticity_order'],polynomial_order=info['polynomial_order'],streamfunction_order=info['streamfunction_order'],unknowns=info['mean_unknowns'],residual=info['max_poisson_residual']))
print(rows);C.save(C.HERE/'out/r2_native_orders_smoke.json',dict(rows=rows))
