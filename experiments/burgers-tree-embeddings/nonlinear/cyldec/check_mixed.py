"""Short mixed-time-integration smoke; no trained-flow claim."""
import common as C
import numpy as np
from atree import dg
from mixed import Solver
sv=Solver(kind='poly',lmax=1,tol=.01,body=False,regrid_time=.002)
state,info=sv.run(.004,.002,log='mixed polynomial Poiseuille')
exact=dg.project(sv.fullref,2,state[0],state[1],sv.q0,2,sv.roots,sv.lengths)
error=float(np.max(abs(state[2]-exact)));print('Poiseuille coefficient max error',error,flush=True)
if not (C.HERE/'evidence/mixed_smoke_attempt.json').exists():
    C.save(C.HERE/'evidence/mixed_smoke_attempt.json',dict(meta=C.metadata(),poiseuille_coefficient_max_error=error,passed=error<1e-10,info=info))
assert error<1e-10
assert info['mean_reduced_leaves']==0
info['poiseuille_coefficient_max_error']=error
C.save(C.HERE/'evidence/mixed_smoke.json',dict(meta=C.metadata(),checks=info,trained_flow_model=False))
print('Poiseuille error',error,flush=True)
