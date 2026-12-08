"""Short independent equilibrium smoke with actual donor-trained weights."""
import common as C
import pickle
import numpy as np
from atree import dg
from r2_nested_solver import Solver

def main():
    model=C.HERE/'out/cluster/cyr2nest26/output/width32/model.pkl'
    with model.open('rb') as f:artifact=pickle.load(f)
    assert artifact['training_reynolds']==[90.,110.] and artifact['validation_reynolds']==[80.]
    solver=Solver(artifact,kind='trained',re=80.,body=False,lmax=1,tol=.015,dt_factor=.8,regrid_time=.015,reduced_max_level=1)
    state,stats=solver.run(end=.03,sample=.005,log='nested_trained_smoke');l,ii,field,p=state
    truth=dg.project(solver.fullref,2,l,ii,solver.q0,2,solver.roots,solver.lengths);error=float(np.linalg.norm(field-truth)/np.linalg.norm(truth))
    coords=solver.last_coordinates;r=coords['reduced'];rank=coords['rank'][r];mask=np.arange(16)[None,:]>=rank[:,None]
    assert r.any() and np.all(rank>coords['fixed_count'][r]);assert np.max(abs(coords['latent'][r][mask]),initial=0.)==0.
    assert np.isfinite(field).all() and error<.01;assert max(x[-1] for x in stats['history'])<1e-9
    C.save(C.HERE/'evidence/r2-nested-trained-smoke.json',dict(meta=C.metadata(),model_sha256=C.sha(model),status='passed',trained=True,
        relative_equilibrium_error=error,rank_histogram={str(k):int(np.sum(rank==k)) for k in np.unique(rank)},statistics=stats,
        note='Short Re80 no-body correctness smoke with genuine donor-trained weights. No target forces or cluster-table timing.'))
    print('Actual trained rank smoke passed',error,np.unique(rank,return_counts=True))
if __name__=='__main__':main()
