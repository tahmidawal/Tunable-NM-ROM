"""Round-two full-field constrained decoder; donors only, no target flow."""
import common as C
import argparse,json,pickle,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
import optax
import model as M
from r2_basis import basis as field_basis
from data import FORBIDDEN_REYNOLDS

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--datasets',nargs='+',required=True)
    ap.add_argument('--k',type=int,default=10);ap.add_argument('--levels',default='0,1,2,3',help='Train only the declared eligible coarse wake levels');ap.add_argument('--width',type=int,default=64);ap.add_argument('--steps',type=int,default=30000)
    ap.add_argument('--batch',type=int,default=512);ap.add_argument('--validation-re',type=float,default=80.)
    ap.add_argument('--q',type=int,help='Optional smaller decoder polynomial order, projected from retained full moments')
    ap.add_argument('--base',type=int,help='Unused compatibility argument; round two fixes eight pressure coordinates')
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);records=[];xs=[];levels=[];res=[];floors=[];field_norms=[];architecture=None
    for name in a.datasets:
        path=Path(name);assert not path.name.lower().startswith('test')
        with np.load(path) as v:
            assert not np.isin(v['reynolds'],FORBIDDEN_REYNOLDS).any()
            arch=(a.q or int(v['q']),8);assert arch[0]<=int(v['q']);assert architecture in (None,arch);architecture=arch
            q,b=arch;F,E,basis_metadata=field_basis(q);full=v['coefficients'].copy()
            xx=full[:,:,:q,:q].reshape(len(full),-1)@E
            fixed=full[:,:,:q,:q].reshape(len(full),-1)@F
            floor=np.maximum(np.sum(full**2,axis=(1,2,3))-np.sum(fixed**2,axis=1)-np.sum(xx**2,axis=1),0.)
            xs.append(xx);floors.append(floor);field_norms.append(np.sum(full**2,axis=(1,2,3)))
            levels.append(v['level'].copy());res.append(v['reynolds'].copy())
        records.append(dict(path=str(path),sha256=C.sha(path),reynolds=np.unique(res[-1]).tolist()))
    X=np.concatenate(xs);level=np.concatenate(levels);re=np.concatenate(res);norm=np.linalg.norm(X,axis=1)
    assert 0<a.k<X.shape[1],('latent size must be below complement dimension',a.k,X.shape[1])
    floor=np.concatenate(floors);field_norm=np.concatenate(field_norms)
    allowed_levels=list(map(int,a.levels.split(',')))
    valid=(norm>1e-9)&np.isin(level,allowed_levels);X=X[valid]/norm[valid,None];level=level[valid];re=re[valid];floor=floor[valid];field_norm=field_norm[valid];norm=norm[valid]
    train=re!=a.validation_re;val=~train;assert train.any() and val.any()
    cov=X[train].T@X[train];ev,basis=np.linalg.eigh(cov);basis=basis[:,np.argsort(ev)[::-1][:a.k]]
    pod={}
    for l in np.unique(level):
        xx=X[train&(level==l)];assert len(xx)>a.k
        ev,b=np.linalg.eigh(xx.T@xx);pod[int(l)]=b[:,np.argsort(ev)[::-1][:a.k]]
    params=M.init(jax.random.PRNGKey(2026120701+a.k),basis,a.width)
    schedule=optax.cosine_decay_schedule(2e-3,a.steps,alpha=.05);optimizer=optax.adam(schedule);state=optimizer.init(params)
    @jax.jit
    def step(params,state,x,c):
        loss,grad=jax.value_and_grad(M.loss)(params,x,c);update,state=optimizer.update(grad,state,params)
        return optax.apply_updates(params,update),state,loss
    evaluate=jax.jit(lambda params,x,c:jnp.sum((M.decode(params,M.encode(params,x,c),c)-x)**2,axis=-1))
    rng=np.random.default_rng(2026120701);train_ids=np.flatnonzero(train)
    validation_ids=np.concatenate([rng.choice(np.flatnonzero(val&(level==l)),min(2048,int(np.sum(val&(level==l)))),replace=False) for l in np.unique(level[val])])
    vx=jnp.asarray(X[validation_ids]);vc=M.feature(level[validation_ids])
    result=dict(meta=C.metadata(),config=vars(a),datasets=records,q=architecture[0],fixed_moments=8,basis_metadata=basis_metadata,
                train_reynolds=np.unique(re[train]).tolist(),validation_reynolds=np.unique(re[val]).tolist(),status='training',history=[])
    initial_params=jax.tree_util.tree_map(lambda x:np.asarray(x).copy(),params)
    result['initial_validation_mse']=float(np.asarray(evaluate(params,vx,vc)).mean())
    C.save(out/'result.json',result);start=time.perf_counter();best=np.inf;selected=None
    for it in range(a.steps):
        ids=rng.choice(train_ids,a.batch,replace=True);params,state,loss=step(params,state,jnp.asarray(X[ids]),M.feature(level[ids]))
        if (it+1)%200==0 or it+1==a.steps:
            error=np.asarray(evaluate(params,vx,vc));score=float(error.mean());result['history'].append(dict(step=it+1,loss=float(loss),validation_mse=score))
            if score<best:
                best=score;selected=jax.tree_util.tree_map(lambda x:np.asarray(x).copy(),params);result['selected_step']=it+1
            C.save(out/'result.json',result);print('step',it+1,'loss',float(loss),'validation',score,flush=True)
    assert selected is not None
    perlevel=[]
    for l in np.unique(level[val]):
        ids=np.flatnonzero(val&(level==l));xx=X[ids];b=pod[int(l)];pe=np.sum((xx-xx@b@b.T)**2,axis=1)
        ne=[]
        for start_i in range(0,len(ids),512):
            chunk=ids[start_i:start_i+512];ne.extend(np.asarray(evaluate(selected,jnp.asarray(X[chunk]),M.feature(level[chunk]))).tolist())
        ne=np.asarray(ne);physical_trained=np.sqrt((floor[ids]+ne*norm[ids]**2)/np.maximum(field_norm[ids],1e-30));physical_pod=np.sqrt((floor[ids]+pe*norm[ids]**2)/np.maximum(field_norm[ids],1e-30))
        # The online selector uses an absolute, level-scaled coefficient error.
        # Report that same representation gate on validation snapshots; this is
        # descriptive and cannot replace full trajectory forces or stability.
        scale=2.**(3-int(l))/1.5
        trained_indicator=np.sqrt(floor[ids]+ne*norm[ids]**2)*scale
        pod_indicator=np.sqrt(floor[ids]+pe*norm[ids]**2)*scale
        representation_gates=[dict(threshold=tol,trained_fraction=float(np.mean(trained_indicator<=.8*tol)),
                                   pod_fraction=float(np.mean(pod_indicator<=.8*tol))) for tol in (.03,.01,.003,.001,.0003)]
        perlevel.append(dict(level=int(l),samples=len(ids),trained_mean_mse=float(ne.mean()),pod_mean_mse=float(pe.mean()),
                       trained_median_squared_error=float(np.median(ne)),pod_median_squared_error=float(np.median(pe)),trained_worst_squared_error=float(ne.max()),pod_worst_squared_error=float(pe.max()),
                       full_field_trained_median_relative_error=float(np.median(physical_trained)),full_field_pod_median_relative_error=float(np.median(physical_pod)),
                       full_field_trained_p95_relative_error=float(np.quantile(physical_trained,.95)),full_field_pod_p95_relative_error=float(np.quantile(physical_pod,.95)),
                       constrained_space_median_relative_floor=float(np.median(np.sqrt(floor[ids]/np.maximum(field_norm[ids],1e-30)))),
                       trained_indicator_median=float(np.median(trained_indicator)),pod_indicator_median=float(np.median(pod_indicator)),
                       representation_gates=representation_gates))
    tangent=[]
    for l in np.unique(level[val]):
        ids=np.flatnonzero(val&(level==l))[:512]
        z=M.encode(selected,jnp.asarray(X[ids]),M.feature(level[ids]))
        _,jac=M.value_jacobian(selected,z,M.feature(level[ids]));jac=np.asarray(jac)
        singular=np.linalg.svd(jac,compute_uv=False);condition=singular[:,0]/np.maximum(singular[:,-1],1e-300)
        c=M.feature(level[ids]);decoded=M.decode(selected,z,c);other=jnp.roll(z,1,axis=0)
        decoded_other=M.decode(selected,other,c)
        defect=np.asarray(jnp.linalg.norm(M.decode(selected,z+other,c)-decoded-decoded_other,axis=1)
                           /jnp.maximum(jnp.linalg.norm(decoded,axis=1)+jnp.linalg.norm(decoded_other,axis=1),1e-30))
        correction=np.asarray(jnp.linalg.norm(decoded-z@selected['basis'].T,axis=1)/jnp.maximum(jnp.linalg.norm(decoded,axis=1),1e-30))
        tangent.append(dict(level=int(l),samples=len(ids),smallest_singular_value=float(singular[:,-1].min()),
                            median_condition=float(np.median(condition)),p99_condition=float(np.quantile(condition,.99)),
                            maximum_condition=float(condition.max()),decoder_nonlinear_correction_median=float(np.median(correction)),
                            additivity_defect_median=float(np.median(defect)),additivity_defect_p95=float(np.quantile(defect,.95)),
                            nonlinearity_note='Additivity is tested on sums of validation latent coordinates at the same level; this is a structural diagnostic, not a force score.'))
    artifact=dict(params=selected,pod=pod,k=a.k,width=a.width,q=architecture[0],fixed_moments=8,basis_metadata=basis_metadata,F=F,E=E,round=2,training_reynolds=result['train_reynolds'],
                  validation_reynolds=result['validation_reynolds'],datasets=records,seed=2026120701,one_pass_encoder=True,validation_tangent=tangent)
    with (out/'model.pkl').open('wb') as f:pickle.dump(artifact,f)
    initial_leaves=jax.tree_util.tree_leaves(initial_params);selected_leaves=jax.tree_util.tree_leaves(selected)
    parameter_change=np.sqrt(sum(np.sum((x-y)**2) for x,y in zip(initial_leaves,selected_leaves))/max(sum(np.sum(x*x) for x in initial_leaves),1e-30))
    result.update(status='complete',elapsed_seconds=time.perf_counter()-start,validation_by_level=perlevel,model_sha256=C.sha(out/'model.pkl'),
                  parameter_relative_change=float(parameter_change),
                  train_samples=int(train.sum()),validation_samples=int(val.sum()),validation_tangent=tangent,parameter_count=sum(v.size for v in jax.tree_util.tree_leaves(selected)))
    C.save(out/'result.json',result)
if __name__=='__main__':main()
