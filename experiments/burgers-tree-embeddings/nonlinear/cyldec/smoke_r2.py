"""Untrained identity-control fixture for replacement evolution and selection."""
import common as C
import numpy as np
from atree import dg
from r2_basis import basis
from r2_solver import Solver

def main():
    result=dict(meta=C.metadata(),status='running',trained=False);path=C.HERE/'evidence/r2-interface-smoke.json';C.save(path,result)
    F,E,_=basis(6);b=np.eye(E.shape[1],8)
    artifact=dict(round=2,fixed_moments=8,q=6,k=8,F=F,E=E,params={'basis':b},pod={l:b for l in range(4)},training_reynolds=[])
    solver=Solver(artifact,kind='bubble',allow_synthetic=True,re=80.,body=False,lmax=1,tol=.015,
                  dt_factor=.8,regrid_time=.015,reduced_max_level=1)
    state,stats=solver.run(end=.03,sample=.005,log='r2_identity_smoke')
    l,ii,field,p=state;truth=dg.project(solver.fullref,2,l,ii,solver.q0,2,solver.roots,solver.lengths)
    error=float(np.linalg.norm(field-truth)/np.linalg.norm(truth))
    coords=solver.last_coordinates;rr=coords['reduced']
    unused=np.arange(18)[None,:]>=coords['fixed_count'][rr,None]
    inactive=float(np.max(abs(coords['backbone'][rr][unused]),initial=0.))
    assert rr.any(),'Broad replacement policy never activated'
    assert inactive==0.
    assert error<5e-9,error
    assert max(row[-1] for row in stats['history'])<1e-9
    result.update(status='passed',relative_equilibrium_error=error,final_reduced_leaves=int(rr.sum()),
                  inactive_fixed_coordinate_max=inactive,statistics=stats,
                  note='Identity-map Poiseuille correctness fixture. No real training, target-flow forces, or comparative timing.')
    C.save(path,result);print('replacement smoke passed',error,'active',int(rr.sum()))
if __name__=='__main__':main()
