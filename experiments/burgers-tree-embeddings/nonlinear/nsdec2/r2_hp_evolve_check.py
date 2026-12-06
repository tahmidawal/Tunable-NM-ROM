"""Short active-leaf hp evolution; no benchmark timing claims."""
import pickle
import numpy as np
import common as C
from treesolver_high import HighTreeSolver
model=pickle.loads((C.HERE/'out/ns2r2fine6/model_r2h13q8fine128.pkl').read_bytes())
rows=[]
for leaf in ('dec','pod'):
 sv=HighTreeSolver(.001,model=model,leaf=leaf,lmin=2,lmax=2,tol=100,psi_q=6,hp=True,dt_factor=.5,check_dt=.0025)
 saved,info=sv.run(lambda p:np.sin(2*np.pi*p[...,0])*np.sin(2*np.pi*p[...,1]),[.005])
 assert np.isfinite(sv.fields(saved[-1],64)).all() and info['max_poisson_residual']<1e-7
 assert np.isclose(info['mean_unknowns'],16*14) and np.isclose(info['mean_decoder_leaves'],16 if leaf=='dec' else 0),(info['mean_unknowns'],info['mean_decoder_leaves'])
 rows.append(dict(leaf=leaf,unknowns=info['mean_unknowns'],max_poisson_residual=info['max_poisson_residual'],steps=info['steps']))
print(rows);C.save(C.HERE/'out/r2_hp_evolution.json',dict(rows=rows))
