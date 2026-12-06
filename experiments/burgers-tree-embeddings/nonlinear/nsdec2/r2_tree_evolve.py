"""Short wrapped evolution fixture, not a timing benchmark."""
import numpy as np
import common as C
from treesolver import TreeSolver
sv=TreeSolver(1e-3,tol=.002,lmin=2,lmax=3,check_dt=.01)
initial=lambda x:2*np.pi**2*np.sin(2*np.pi*x[...,0])*np.sin(2*np.pi*x[...,1])
saved,info=sv.run(initial,[.01])
print(info,flush=True)
assert info['max_poisson_residual']<1e-7
C.save(C.HERE/'out/r2_tree_evolve.json',info)
