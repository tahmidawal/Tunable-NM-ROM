import pickle
import numpy as np
import common as C
from solver import Solver
from treesolver import TreeSolver
from pathlib import Path

model=pickle.loads((C.HERE/'out/ns2r2train/model_r2h7q4w32.pkl').read_bytes())
orth=max(float(np.max(abs((np.column_stack([np.eye(16)[:,0],b[:,:7]]).T@np.column_stack([np.eye(16)[:,0],b[:,:7]]))-np.eye(8)))) for b in model['pod'].values())
assert orth<1e-12
rows=[]
for mode in ('dec','pod'):
    sv=Solver(1e-3,N=64,p=3,model=model,leaf=mode,tol=100,lmin=2,lmax=2,adapt=False,leaf_policy='economical')
    x=(np.arange(64)+.5)/64;X,Y=np.meshgrid(x,x,indexing='ij')
    saved,info=sv.run(lambda:np.sin(2*np.pi*X)*np.sin(2*np.pi*Y),[.01])
    assert np.isfinite(sv.render_numpy(saved[-1])).all() and info['mean_unknowns']==128
    rows.append(dict(backend='fft',mode=mode,unknowns=info['mean_unknowns']))
    ts=TreeSolver(1e-3,model=model,leaf=mode,tol=100,lmin=2,lmax=2,check_dt=.01)
    saved,info=ts.run(lambda pts:np.sin(2*np.pi*pts[...,0])*np.sin(2*np.pi*pts[...,1]),[.01])
    assert info['max_poisson_residual']<1e-7 and np.isfinite(ts.fields(saved[-1],64)).all()
    rows.append(dict(backend='tree',mode=mode,unknowns=info['mean_unknowns'],residual=info['max_poisson_residual']))
print(rows);C.save(C.HERE/'out/r2_model_smoke.json',dict(pod_orthogonality=orth,rows=rows))
