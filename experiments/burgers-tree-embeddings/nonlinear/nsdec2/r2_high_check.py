import pickle
import numpy as np
import common as C
from treesolver_high import HighTreeSolver,HighTreeField
from atree import tree as T,dg
model=pickle.loads((C.HERE/'out/ns2r2train/model_r2h9q8w32.pkl').read_bytes())
rows=[]
for mode in ('poly','dec','pod'):
 sv=HighTreeSolver(1e-3,model=model if mode!='poly' else None,leaf=mode,tol=100,lmin=2,lmax=2,check_dt=.005,psi_q=6)
 saved,info=sv.run(lambda pts:np.sin(2*np.pi*pts[...,0])*np.sin(2*np.pi*pts[...,1]),[.005])
 assert np.isfinite(sv.fields(saved[-1],64)).all() and info['max_poisson_residual']<1e-7
 if mode=='dec':assert info['mean_decoder_leaves']>0
 rows.append(dict(mode=mode,streamfunction_order=6,unknowns=info['mean_unknowns'],residual=info['max_poisson_residual']))
lev,idx=T.uniform(3,2);coef=np.random.default_rng(9).normal(size=(len(lev),8,8));field=HighTreeField(sv,lev,idx,coef)
cl,ci=T.uniform(2,2);cc=field.project(cl,ci)
error=abs(np.sum(coef[:,0,0]*4.**-lev)-np.sum(cc[:,0,0]*4.**-cl));assert error<1e-12
print(rows,error);C.save(C.HERE/'out/r2_high_smoke.json',dict(rows=rows,transfer_integral_error=error))
