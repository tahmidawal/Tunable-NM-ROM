"""Developed independent validation-field reconstruction, valid face constraints."""
import common as C
import argparse,pickle
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from r2_nested_solver import Solver
from r2_nested_adapt import select
from r2_linear import face_patterns
from adapt import Moments

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--field',required=True);ap.add_argument('--out',required=True);ap.add_argument('--kinds',default='trained,pod,bubble');a=ap.parse_args()
    with open(a.model,'rb') as f:artifact=pickle.load(f)
    with np.load(a.field) as v:l=v['lev'].copy();ii=v['idx'].copy();u=v['u'].copy()
    q=artifact['q'];full=np.zeros((len(l),2,q,q));full[:,:,:u.shape[-1],:u.shape[-1]]=u
    h=2.**-l[:,None]*np.array([2.2/16,.41/3])[None];vol=h.prod(1)
    result=dict(meta=C.metadata(),model_sha256=C.sha(a.model),validation_field_sha256=C.sha(a.field),reynolds=80.,rows=[])
    for kind in a.kinds.split(','):
        solver=Solver(artifact,kind=kind,re=80.,lmax=5,tol=.01)
        for tol in (.03,.01,.003):
            solver.tol=tol
            nl,ni,nb,na,nz,nr,ranks,info=select(solver,l,ii,full,full,np.zeros((len(l),18)),np.zeros((len(l),solver.space.k)),np.zeros(len(l),bool))
            pp=face_patterns(nl,ni,solver.roots);c=nb.reshape(-1,18);c[nr]=na[nr]
            ids=np.flatnonzero(nr);size=max(1,len(ids));sparse=dict(rank=jnp.asarray(ranks),patterns=jnp.asarray(pp),ids=jnp.asarray(np.pad(ids,(0,size-len(ids)),constant_values=len(nl)-1)),valid=jnp.asarray(np.arange(size)<len(ids),dtype=jnp.float64))
            rendered=np.asarray(solver.decode(jnp.asarray(c),jnp.asarray(nz),jnp.asarray(nl),jnp.asarray(nr,dtype=jnp.float64),sparse))
            moments=Moments(solver.fullref,nl,ni,rendered);back=moments.batch(l,ii)
            error=float(np.sqrt(np.sum(vol[:,None,None,None]*(back-full)**2)/np.sum(vol[:,None,None,None]*full**2)))
            hh=2.**-nl[:,None]*np.array([2.2/16,.41/3])[None];lo=ni*hh;hi=lo+hh;wake=(lo[:,0]>=.26)&(hi[:,0]<=1.8)&(lo[:,1]>0)&(hi[:,1]<.41)
            counts=solver.space.counts(nr,pp,ranks)
            wake_count=18*(int(wake.sum())-int(nr.sum()))+counts['fixed_reduced_unknowns']+counts['reduced_coordinates']
            row=dict(rank_histogram={str(k):int(np.sum(ranks[nr]==k)) for k in np.unique(ranks[nr])},kind=kind,threshold=tol,leaves=len(nl),reduced_leaves=int(nr.sum()),**counts,wake_coordinate_fraction=counts['reduced_coordinates']/max(wake_count,1),
                reduced_fraction=counts['reduced_coordinates']/counts['evolved_unknowns'],wake_leaf_fraction=float(nr.sum()/wake.sum()),wake_area_fraction=float(hh.prod(1)[nr].sum()/hh.prod(1)[wake].sum()),
                relative_velocity_reconstruction_error=error,reduced_levels={str(k):int(np.sum(nr&(nl==k))) for k in range(6)},**info)
            result['rows'].append(row);C.save(Path(a.out)/'result.json',result);print(row,flush=True)
    result['note']='Full-field Re80 validation snapshot reconstruction only; predictor equals snapshot. No target flow or force/time qualification.'
    C.save(Path(a.out)/'result.json',result)
if __name__=='__main__':main()
