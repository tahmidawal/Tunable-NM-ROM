"""Short trained-leaf conditioning/stability diagnostic, no timing claims."""
import pickle
import argparse
import numpy as np
import common as C
import model as M
from solver import Solver
from bench import ns_cases as NS
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64',True)
ap=argparse.ArgumentParser()
ap.add_argument('--model',default='out/ns2train8/model_k8.pkl')
ap.add_argument('--policy',default='enrich')
ap.add_argument('--tol',type=float,default=.01)
ap.add_argument('--save',default='diag_initial.json')
a=ap.parse_args()
with (C.HERE/a.model).open('rb') as f:model=pickle.load(f)
case=NS.CASES[1];N=256;x=(np.arange(N)+.5)/N
X,Y=np.meshgrid(x,x,indexing='ij');w=NS.vorticity(X,Y,case)
sv=Solver(case['nu'],N=N,model=model,leaf='dec',tol=a.tol,lmin=2,lmax=6,adapt=False,leaf_policy=a.policy)
groups,_=sv.project_tree(w);state,ids,masks=sv.pack(groups)
R=dict(case=case['case'],config=vars(a),tree=[dict(level=g['level'],kind=g['kind'],leaves=len(g['ids'])) for g in groups],conditioning=[])
for g in groups:
    if g['kind']!='dec':continue
    l=g['level'];q=model['q'];k=model['k'];c=jnp.asarray(float(C.condition(l,case['nu'])))
    B,_,G=sv.table(l,q);G=jnp.asarray(G)
    def one(t):
        val=M.decode(sv.params,t[:k],c)
        J=jnp.concatenate([jax.jacfwd(lambda z:M.decode(sv.params,z,c))(t[:k]),jnp.eye(q*q)[:,:1],val[:,None]],axis=1)
        GJ=jnp.einsum('ab,bcj,cd->adj',G,J.reshape(q,q,k+2),G).reshape(J.shape)
        gram=J.T@GJ;d=jnp.sqrt(jnp.diag(gram))
        eig=jnp.linalg.eigvalsh(gram/(d[:,None]*d[None,:]))
        return eig[0]/eig[-1]
    ev=np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(g['theta'])))
    R['conditioning'].append(dict(level=l,smallest_scaled_mass_eigenvalue_ratio=float(ev.min()),median_ratio=float(np.median(ev)),smallest_amplitude=float(np.min(np.abs(g['theta'][:,-1])))))
advance,rhs,render=sv.kernel(groups)
initial=np.asarray(render(state,ids,masks));rate=rhs(state,ids,masks)
R['max_parameter_rate']=[float(np.max(np.abs(r))) for r in rate]
new=advance(state,ids,masks,sv.dt,4)
wn=np.asarray(render(new,ids,masks))
R['finite']=bool(np.isfinite(wn).all())
if R['finite']:
    R['relative_field_change']=float(np.linalg.norm(wn-initial)/np.linalg.norm(initial))
    R['relative_enstrophy_change']=float(np.sum(wn**2-initial**2)/np.sum(initial**2))
    R['mean_drift']=float(wn.mean()-initial.mean())
R['dt']=sv.dt;R['meta']=C.metadata()
C.save(C.HERE/'out'/a.save,R);print(R,flush=True)
