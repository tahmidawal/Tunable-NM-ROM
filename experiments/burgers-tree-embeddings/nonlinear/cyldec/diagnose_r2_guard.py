"""Validation-only reconstruction test of the pressure-interface restriction.

The guard-disabled case is an explicitly INVALID pressure configuration used
only to measure a representation opportunity. It never evolves a flow, solves
pressure or supplies a force/timing comparison.
"""
import common as C
import pickle
import numpy as np
import jax.numpy as jnp
from r2_solver import Solver
from r2_adapt import select
from adapt import Moments

def main():
    model=C.HERE/'out/r2-selected/model.pkl';source=C.HERE/'out/cluster/cydata06/output/Re80/flow_final.npz'
    with model.open('rb') as f:artifact=pickle.load(f)
    with np.load(source) as v:l=v['lev'].copy();ii=v['idx'].copy();u=v['u'].copy()
    q=artifact['q'];full=np.zeros((len(l),2,q,q));full[:,:,:u.shape[-1],:u.shape[-1]]=u
    h=2.**-l[:,None]*np.array([2.2/16,.41/3])[None];vol=h.prod(1)
    result=dict(meta=C.metadata(),model_sha256=C.sha(model),validation_field_sha256=C.sha(source),reynolds=80.,rows=[])
    for kind in ('trained','pod','bubble'):
        solver=Solver(artifact,kind=kind,re=80.,lmax=5,tol=.01)
        for tol in (.01,.003):
            solver.tol=tol
            for ignore in (False,True):
                nl,ni,nb,na,nz,nr,info=select(solver,l,ii,full,full,np.zeros((len(l),8)),np.zeros((len(l),solver.space.k)),np.zeros(len(l),bool),diagnostic_ignore_pressure_guard=ignore)
                c=nb.reshape(-1,18);c[nr]=0.;c[nr,:8]=na[nr]
                ids=np.flatnonzero(nr);size=max(1,len(ids));sparse=dict(ids=jnp.asarray(np.pad(ids,(0,size-len(ids)),constant_values=len(nl)-1)),valid=jnp.asarray(np.arange(size)<len(ids),dtype=jnp.float64))
                rendered=np.asarray(solver.decode(jnp.asarray(c),jnp.asarray(nz),jnp.asarray(nl),jnp.asarray(nr,dtype=jnp.float64),sparse))
                moments=Moments(solver.fullref,nl,ni,rendered);back=moments.batch(l,ii)
                error=float(np.sqrt(np.sum(vol[:,None,None,None]*(back-full)**2)/np.sum(vol[:,None,None,None]*full**2)))
                row=dict(kind=kind,threshold=tol,pressure_guard_enforced=not ignore,pressure_validity='guard verified' if not ignore else 'INVALID hypothetical; no flow integration',
                    leaves=len(nl),reduced_leaves=int(nr.sum()),evolved_unknowns=18*(len(nl)-int(nr.sum()))+(8+solver.space.k)*int(nr.sum()),
                    relative_velocity_reconstruction_error=error,reduced_levels={str(k):int(np.sum(nr&(nl==k))) for k in range(6)},**info)
                result['rows'].append(row);print(row,flush=True)
    result['note']='Full-field validation snapshot reconstruction only; predictor equals the snapshot. No target flow or timing/force qualification. Guard-disabled rows are not usable solvers.'
    C.save(C.HERE/'evidence/r2-policy-diagnostic.json',result)
if __name__=='__main__':main()
