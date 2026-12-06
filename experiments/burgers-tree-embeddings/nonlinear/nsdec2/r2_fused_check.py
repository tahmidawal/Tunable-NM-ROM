import pickle
import numpy as np
import common as C
from solver import Solver
from atree import dg,tree as T
import jax.numpy as jnp
model=pickle.loads((C.HERE/'out/ns2r2train/model_r2h7q4w32.pkl').read_bytes())
sv=Solver(1e-3,N=128,model=model,leaf='dec',lmax=3,leaf_policy='economical')
lev,idx=T.uniform(2,2);lev,idx,_,_=T.regrid(lev,idx,idx[:,0]<2,np.zeros(len(lev),bool),True)
groups=[];rng=np.random.default_rng(731)
for l in np.unique(lev):
 ii=idx[lev==l];ids=ii[:,0]*2**int(l)+ii[:,1];th=rng.normal(size=(len(ii),8))*.01
 groups.append(dict(level=int(l),kind='dec',ids=ids,theta=th))
state,ids,masks=sv.pack(groups);advance,rhs,evaluate=sv.kernel(groups)
grid=np.asarray(evaluate(state,ids,masks));reference=sv.render_numpy(groups)
error=float(np.max(abs(grid-reference)));rate=rhs(state,ids,masks)
assert error<1e-13 and all(np.isfinite(x).all() for x in rate)
row=dict(mixed_level_value_error=error,levels=[g['level'] for g in groups],trained_leaves=sum(len(g['ids']) for g in groups))
g=groups[-1];coef=np.asarray(sv.redrender(jnp.asarray(g['theta']),jnp.full(len(g['ids']),float(C.condition(g['level'],sv.nu)))))
th,rendered=sv.fit_batch(coef,g['level'],g['theta'])
assert sv.fit_reuses==len(g['ids']) and np.array_equal(th,g['theta']) and np.max(abs(rendered-coef))<1e-13
row['exact_fit_reuses']=sv.fit_reuses
print(row);C.save(C.HERE/'out/r2_fused.json',row)
