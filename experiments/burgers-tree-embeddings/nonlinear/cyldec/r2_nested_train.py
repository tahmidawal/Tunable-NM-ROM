"""One shared, genuinely trained decoder with nested active coordinates.

Only independent donors fit weights. Inactive coordinates are zero during
training and evolution. Every supported rank exceeds actual fixed dimension.
"""
import common as C
import argparse,pickle,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
import optax
import model as M
from r2_basis import basis
from r2_interfaces import make,projected_pod

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--datasets',nargs='+',required=True)
    ap.add_argument('--width',type=int,default=32);ap.add_argument('--steps',type=int,default=30000);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);q=6;k=16;ranks=np.array([10,12,14,16]);F,E,meta=basis(q);bank=make(q,F,E)
    xx=[];ll=[];rr=[];nn=[];ff=[];sources=[]
    for name in a.datasets:
        path=Path(name);assert not path.name.lower().startswith('test')
        with np.load(path) as v:
            reynolds=v['reynolds'].copy();assert set(np.unique(reynolds))<={80.,90.,110.}
            field=v['coefficients'];flat=field[:,:,:q,:q].reshape(len(field),-1);x=flat@E;norm=np.linalg.norm(x,axis=1)
            floor=np.maximum(np.sum(field**2,axis=(1,2,3))-np.sum((flat@F)**2,axis=1)-norm**2,0.)
            valid=(norm>1e-9)&np.isin(v['level'],[0,1,2,3]);xx.append(x[valid]/norm[valid,None]);ll.append(v['level'][valid]);rr.append(reynolds[valid]);nn.append(norm[valid]);ff.append(floor[valid])
        sources.append(dict(path=str(path),sha256=C.sha(path),reynolds=np.unique(reynolds).tolist()))
    X=np.concatenate(xx);level=np.concatenate(ll);re=np.concatenate(rr);norm=np.concatenate(nn);floor=np.concatenate(ff)
    train=re!=80.;val=~train;assert set(np.unique(re[train]))=={90.,110.} and val.any()
    cov={l:X[train&(level==l)].T@X[train&(level==l)] for l in range(4)}
    ev,B=np.linalg.eigh(sum(cov.values()));B=B[:,np.argsort(ev)[::-1][:k]];pod_pattern=projected_pod(cov,bank,k)
    params=M.init(jax.random.PRNGKey(2026120801+a.width),B,a.width);initial=jax.tree_util.tree_map(lambda v:np.asarray(v).copy(),params)
    G=jnp.asarray(bank['G']);cols=jnp.arange(k);optimizer=optax.adam(optax.cosine_decay_schedule(2e-3,a.steps,alpha=.05));state=optimizer.init(params)
    def predict(params,x,c,rank,pattern):
        z=M.encode(params,x,c)*(cols[None,:]<rank[:,None]);y=M.decode(params,z,c);g=G[pattern]
        delta=y-x;return delta-jnp.einsum('ndr,nr->nd',g,jnp.einsum('ndr,nd->nr',g,delta))
    evaluate=jax.jit(lambda params,x,c,r,p:jnp.sum(predict(params,x,c,r,p)**2,axis=1))
    @jax.jit
    def step(params,state,x,c,rank,pattern):
        loss,grad=jax.value_and_grad(lambda par:jnp.mean(jnp.sum(predict(par,x,c,rank,pattern)**2,axis=1)))(params)
        update,state=optimizer.update(grad,state,params);return optax.apply_updates(params,update),state,loss
    rng=np.random.default_rng(2026120801+a.width);ids=np.flatnonzero(train)
    legal=[np.flatnonzero(bank['fixed_count']<rank) for rank in ranks]
    def patterns(ri):
        return np.array([0 if rng.random()<.5 else rng.choice(legal[i]) for i in ri])
    vi=np.concatenate([rng.choice(np.flatnonzero(val&(level==l)),min(512,int(np.sum(val&(level==l)))),replace=False) for l in range(4)])
    vi=np.tile(vi,4);vri=np.repeat(np.arange(4),len(vi)//4);vp=patterns(vri);vx=jnp.asarray(X[vi]);vc=M.feature(level[vi]);vr=jnp.asarray(ranks[vri]);vpj=jnp.asarray(vp)
    result=dict(meta=C.metadata(),config=vars(a),status='training',q=q,k=k,rank_options=ranks.tolist(),datasets=sources,
        training_reynolds=[90.,110.],validation_reynolds=[80.],history=[],training_pattern_rule='Rank uniform; half whole-face pattern, half uniform legal finer-face patterns; fixed count strictly below rank.')
    result['initial_validation_mse']=float(np.asarray(evaluate(params,vx,vc,vr,vpj)).mean());C.save(out/'result.json',result)
    best=np.inf;selected=None;started=time.perf_counter()
    for it in range(a.steps):
        batch=rng.choice(ids,512);ri=rng.integers(0,4,512);pp=patterns(ri)
        params,state,loss=step(params,state,jnp.asarray(X[batch]),M.feature(level[batch]),jnp.asarray(ranks[ri]),jnp.asarray(pp))
        if (it+1)%500==0:
            score=float(np.asarray(evaluate(params,vx,vc,vr,vpj)).mean());result['history'].append(dict(step=it+1,loss=float(loss),validation_mse=score))
            if score<best:best=score;selected=jax.tree_util.tree_map(lambda v:np.asarray(v).copy(),params);result['selected_step']=it+1
            C.save(out/'result.json',result);print(a.width,it+1,score,flush=True)
    assert selected is not None
    artifact=dict(round=2,hierarchical=True,rank_options=ranks.tolist(),fixed_moments=8,q=q,k=k,width=a.width,F=F,E=E,interfaces=bank,params=selected,
        pod_pattern=pod_pattern,pod={l:pod_pattern[l][0] for l in range(4)},interface_control_optimal=True,
        training_reynolds=[90.,110.],validation_reynolds=[80.],datasets=sources,basis_metadata=meta,seed=2026120801+a.width,one_pass_encoder=True,
        training_objective='Shared masked-coordinate reconstruction after actual interface projection; no target-flow data.')
    with (out/'model.pkl').open('wb') as f:pickle.dump(artifact,f)
    first=jax.tree_util.tree_leaves(initial);last=jax.tree_util.tree_leaves(selected)
    change=np.sqrt(sum(np.sum((x-y)**2) for x,y in zip(first,last))/sum(np.sum(x*x) for x in first))
    metrics=[]
    for l in range(4):
        eligible=np.flatnonzero(val&(level==l));probe=eligible[:256]
        x=jnp.asarray(X[probe]);c=M.feature(level[probe]);z=M.encode(selected,x,c)
        for rank in ranks:
            zz=z*(cols[None,:]<rank);y,J=M.value_jacobian(selected,zz,c);y=np.asarray(y);J=np.asarray(J)[:,:,:rank]
            other=jnp.roll(zz,1,axis=0);delta=np.asarray(M.decode(selected,zz+other,c)-M.decode(selected,zz,c)-M.decode(selected,other,c))
            for pattern in np.flatnonzero(bank['fixed_count']<rank):
                g=bank['G'][pattern];P=np.eye(E.shape[1])-g@g.T;sing=np.linalg.svd(np.einsum('ab,nbk->nak',P,J),compute_uv=False)
                cond=sing[:,0]/np.maximum(sing[:,-1],1e-300);mse=np.sum((y@P-X[probe]@P)**2,axis=1)
                bp=pod_pattern[l][pattern][:,:rank];pod_mse=np.sum((X[probe]@P-X[probe]@bp@bp.T)**2,axis=1)
                defect=np.linalg.norm(delta@P,axis=1)/np.maximum(2*np.linalg.norm(y@P,axis=1),1e-30)
                metrics.append(dict(level=l,rank=int(rank),pattern=int(pattern),p99_condition=float(np.quantile(cond,.99)),median_additivity=float(np.median(defect)),
                    trained_mse=float(mse.mean()),pod_mse=float(pod_mse.mean()),minimum_singular_value=float(sing[:,-1].min())))
    result.update(status='complete',elapsed_seconds=time.perf_counter()-started,parameter_relative_change=float(change),
        parameter_count=sum(v.size for v in last),validation_mse=best,validation_tangent=metrics,model_sha256=C.sha(out/'model.pkl'))
    C.save(out/'result.json',result)
if __name__=='__main__':main()
