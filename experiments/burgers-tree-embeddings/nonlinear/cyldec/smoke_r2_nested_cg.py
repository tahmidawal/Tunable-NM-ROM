"""Tight tree-CG equilibrium fixture; verifies projection on mixed rank masks."""
import common as C
import numpy as np
from atree import dg
from r2_basis import basis
from r2_interfaces import make,projected_pod
from r2_nested_solver import Solver

def main():
    F,E,_=basis(6);bank=make(6,F,E);v=np.zeros((2,2,6,6));v[0,0,0,1]=1.;v[1,0,0,2]=1.;x=v.reshape(2,-1)@E
    covariance=x.T@x+1e-10*np.eye(E.shape[1]);pod=projected_pod({l:covariance for l in range(4)},bank,16)
    artifact=dict(round=2,hierarchical=True,rank_options=[10,12,14,16],fixed_moments=8,q=6,k=16,F=F,E=E,params={'basis':np.eye(E.shape[1],16)},
                  pod={l:pod[l][0] for l in range(4)},pod_pattern=pod,interfaces=bank,training_reynolds=[])
    solver=Solver(artifact,kind='pod',allow_synthetic=True,re=80.,body=False,lmax=1,tol=.015,dt_factor=.8,regrid_time=.015,reduced_max_level=1,pressure_backend='cg',poisson_tol=1e-10)
    state,stats=solver.run(end=.03,sample=.005,log='nested_pod_smoke');l,ii,field,p=state
    truth=dg.project(solver.fullref,2,l,ii,solver.q0,2,solver.roots,solver.lengths);error=float(np.linalg.norm(field-truth)/np.linalg.norm(truth))
    coords=solver.last_coordinates;r=coords['reduced'];rank=coords['rank'][r]
    inactive=np.arange(16)[None,:]>=rank[:,None];hidden=float(np.max(abs(coords['latent'][r][inactive]),initial=0.))
    assert r.any() and 10 in rank and np.all(rank>coords['fixed_count'][r]);assert hidden==0.
    assert error<5e-9,error
    C.save(C.HERE/'evidence/r2-nested-cg-smoke.json',dict(meta=C.metadata(),status='passed',trained=False,
        relative_equilibrium_error=error,inactive_latent_max=hidden,rank_histogram={str(k):int(np.sum(rank==k)) for k in np.unique(rank)},statistics=stats,
        note='Synthetic linear Poiseuille rank-mask fixture; no genuine decoder or target-flow accuracy/time claim.'))
    print('Nested rank smoke passed',error,np.unique(rank,return_counts=True))
if __name__=='__main__':main()
