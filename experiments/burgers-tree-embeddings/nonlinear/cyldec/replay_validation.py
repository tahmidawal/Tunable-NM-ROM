"""Independent NumPy replay of the saved nonlinear model on donor validation.

No JAX/GPU initialization and no fitting. Checks the coefficient convention and
saved checkpoint against the cluster diagnostics, including the linear control.
"""
import common as C
import json,pickle,platform
import numpy as np
from solenoidal import complement

def network(layers,x):
    for layer in layers[:-1]:
        a=x@layer['w']+layer['b'];x=.5*a*(1+np.tanh(np.sqrt(2/np.pi)*(a+.044715*a**3)))
    return x@layers[-1]['w']+layers[-1]['b']

def main():
    weights=C.HERE/'models/selected.pkl';provenance=json.loads((C.HERE/'models/provenance.json').read_text())
    assert C.sha(weights)==provenance['model_sha256']
    with weights.open('rb') as f:artifact=pickle.load(f)
    data=C.HERE/'out/cluster/cydata06/output/Re80/training_leaves.npz'
    expected=next(v['sha256'] for v in artifact['datasets'] if v['reynolds']==[80.]);assert C.sha(data)==expected
    with np.load(data) as v:
        assert np.unique(v['reynolds']).tolist()==[80.];full=v['coefficients'].copy();level=v['level'].copy()
    q,b=artifact['q'],artifact['base'];E,_=complement(q,b)
    x=full[:,:,:q,:q].reshape(len(full),-1)@E;norm=np.linalg.norm(x,axis=1)
    high=full.copy();high[:,:,:b,:b]=0
    floor=np.maximum(np.sum(high**2,axis=(1,2,3))-np.sum(x*x,axis=1),0.)
    valid=(norm>1e-9)&np.isin(level,list(artifact['pod']));x=x[valid]/norm[valid,None];level=level[valid];norm=norm[valid];floor=floor[valid]
    params=artifact['params'];c=(level-2)/2.;radius=np.sqrt(np.sum(x*x,axis=1,keepdims=True)+1e-30);shape=x/radius
    z=radius*(shape@params['basis']+network(params['enc'],np.column_stack([shape,c])))
    r=np.sqrt(np.sum(z*z,axis=1,keepdims=True)+1e-30)
    decoded=z@params['basis'].T+r*network(params['dec'],np.column_stack([z/r,c]))
    ne=np.sum((decoded-x)**2,axis=1);rows=[]
    recorded=next(v for v in provenance['candidates'] if v['name']==provenance['selection']['selected']['name'])
    for l in sorted(artifact['pod']):
        take=level==l;v=next(v for v in recorded['validation_by_level'] if v['level']==l)
        xx=x[take];basis=artifact['pod'][l];pe=np.sum((xx-xx@basis@basis.T)**2,axis=1)
        diffs=dict(trained_mean_mse=abs(float(ne[take].mean())-v['trained_mean_mse']),
                   trained_median_squared_error=abs(float(np.median(ne[take]))-v['trained_median_squared_error']),
                   pod_mean_mse=abs(float(pe.mean())-v['pod_mean_mse']))
        assert max(diffs.values())<1e-10,(l,diffs)
        share=floor[take]/np.maximum(floor[take]+ne[take]*norm[take]**2,1e-300)
        rows.append(dict(level=int(l),samples=int(take.sum()),absolute_differences_from_cluster=diffs,
                         architecture_share_of_remaining_squared_error_median=float(np.median(share)),
                         architecture_share_p05=float(np.quantile(share,.05))))
    C.save(C.HERE/'evidence/validation-replay.json',dict(model_sha256=C.sha(weights),data_sha256=C.sha(data),numpy=np.__version__,
          machine=platform.machine(),accepted=True,rows=rows,
          note='Independent CPU implementation of the saved encoder/decoder, no training or online timing; reproduces the recorded validation metrics and coefficient convention.'))
    C.save(C.HERE/'models/complement-reference.json',dict(q=q,base=b,coefficient_matrix=E.tolist(),
          note='Reconstructed by the recorded constraint generator and verified by independent replay of the cluster validation metrics; not an additional learned shape or a changed online model.'))
    print('CPU replay accepted',rows)
if __name__=='__main__':main()
