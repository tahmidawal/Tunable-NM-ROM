"""Train the shared coefficient decoder and the equal-data POD controls."""
import argparse
import time
import pickle
from pathlib import Path
import numpy as np
import common as C
import model as M
import jax
import jax.numpy as jnp
import optax


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--data',default='v1')
    ap.add_argument('--levels',default='2,3,4,5')
    ap.add_argument('--resume-model',default='')
    ap.add_argument('--tag',default='k8')
    ap.add_argument('--k',type=int,default=8)
    ap.add_argument('--width',type=int,default=128)
    ap.add_argument('--q',type=int,default=0,help='optional lower polynomial order by exact coefficient truncation')
    ap.add_argument('--steps',type=int,default=60000)
    ap.add_argument('--batch',type=int,default=512)
    ap.add_argument('--seed',type=int,default=2026120502)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--rate-weight',type=float,default=0.)
    ap.add_argument('--architecture',choices=['standard','homogeneous'],default='standard')
    ap.add_argument('--base-p',type=int,choices=[0,1,2],default=0,help='train only the shape above independently evolved low polynomial moments')
    a=ap.parse_args();levels=tuple(map(int,a.levels.split(',')));assert levels and len(set(levels))==len(levels)
    homogeneous=a.architecture=='homogeneous'
    t0=time.perf_counter()
    src=C.SHARED/'data'/a.data
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(a.seed)
    data={}; val={}; provenance=[]
    for l in levels:
        for split,dst in (('train',data),('val',val)):
            path=src/f'{split}_L{l}.npy'
            cc=np.load(path).astype(np.float64)
            if a.q:
                assert 2<=a.q<=cc.shape[-1]
                cc=cc[:,:a.q,:a.q].copy()
            q=cc.shape[-1]; cc=cc.reshape(len(cc),-1)
            info=np.load(src/f'info_{split}_L{l}.npy')
            assert ((info[:,0]<1000) if split=='train' else (info[:,0]>=1000)).all()
            base=np.array([i*q+j for i in range(a.base_p+1) for j in range(a.base_p+1)])
            cc[:,base]=0
            scale=np.linalg.norm(cc,axis=1)
            cc/=np.maximum(scale[:,None],1e-12)
            dr=np.zeros_like(cc)
            rp=src/f'rate_{split}_L{l}.npy'
            assert not a.rate_weight or rp.exists(),rp
            if rp.exists():
                dr=np.load(rp).astype(np.float64)[:,:q,:q].reshape(cc.shape);dr[:,base]=0
                dr-=cc*np.sum(cc*dr,axis=1,keepdims=True)
                dr/=np.maximum(np.linalg.norm(dr,axis=1,keepdims=True),1e-12)
                provenance.append(dict(path=str(rp),sha256=C.sha(rp),count=len(dr),split=split,level=l,kind='rate'))
            dst[l]=(cc,C.condition(l,info[:,2]),dr)
            provenance.append(dict(path=str(path),sha256=C.sha(path),count=len(cc),split=split,level=l))
    D=q*q
    # Exact symmetry average of the covariance; constants kept separate.
    covs={}; bases={}
    parity=(-1.)**np.arange(q)
    for l in levels:
        xx=data[l][0]
        raw=xx.T@xx/len(xx)
        if a.rate_weight:raw+=a.rate_weight*(data[l][2].T@data[l][2])/len(xx)
        ids=np.arange(D).reshape(q,q)
        cov=np.zeros_like(raw)
        for trans in (False,True):
            perm=(ids.T if trans else ids).ravel()
            for fx in (False,True):
                for fy in (False,True):
                    sg=((parity[:,None] if fx else np.ones((q,1)))*(parity[None,:] if fy else np.ones((1,q)))).ravel()
                    cov+=raw[np.ix_(perm,perm)]*sg[:,None]*sg[None,:]/8
        free=np.setdiff1d(np.arange(D),base);ev,V=np.linalg.eigh(cov[np.ix_(free,free)])
        basis_l=np.zeros((D,D));basis_l[free,:len(free)]=V[:,::-1];basis_l[base,len(free):]=np.eye(len(base))
        bases[l]=basis_l;covs[l]=cov
    pooled=sum(covs.values())/len(covs);ev,V=np.linalg.eigh(pooled[np.ix_(free,free)]);basis=np.zeros((D,D));basis[free,:len(free)]=V[:,::-1];basis[base,len(free):]=np.eye(len(base))
    resume_sha=None
    if a.resume_model:
        resume_path=C.SHARED/'models'/f'model_{a.resume_model}.pkl'
        resumed=pickle.loads(resume_path.read_bytes());resume_sha=C.sha(resume_path)
        assert (resumed['k'],resumed['q'],resumed['width'],resumed['architecture'],resumed.get('trained_base_p',0))==(a.k,q,a.width,a.architecture,a.base_p)
        params=jax.tree_util.tree_map(jnp.asarray,resumed['params'])
    else:params=M.init(jax.random.PRNGKey(a.seed),a.k,basis,a.width)
    sched=optax.warmup_cosine_decay_schedule(1e-5,a.lr,500,a.steps,1e-5)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(sched))
    state=opt.init(params)
    @jax.jit
    def loss(p,x,c,d,key):
        return M.autoencoder_loss(p,x,c,key,d,a.rate_weight,homogeneous,a.base_p)
    @jax.jit
    def step(p,state,x,c,d,key):
        value,grad=jax.value_and_grad(loss)(p,x,c,d,key)
        update,state=opt.update(grad,state,p)
        return optax.apply_updates(p,update),state,value
    @jax.jit
    def evaluate(p,x,c,d):
        z=M.encode(p,x,c)
        high=lambda zz:M.decode(p,zz,c,homogeneous).at[...,base].set(0.)
        state=jnp.mean(jnp.sum((high(z)-x)**2,axis=1))
        _,dr=jax.jvp(lambda v:high(M.encode(p,v,c)),(x,),(d,))
        return state,jnp.mean(jnp.sum((dr-d)**2,axis=1))
    vb={}
    for l in levels:
        ids=np.linspace(0,len(val[l][0])-1,min(1024,len(val[l][0])),dtype=int)
        vb[l]=tuple(jnp.asarray(t[ids]) for t in val[l])
    # Device-resident training avoids one host transfer per step.
    dx=jnp.asarray(np.concatenate([data[l][0] for l in levels]))
    dc=jnp.asarray(np.concatenate([data[l][1] for l in levels]))
    dd=jnp.asarray(np.concatenate([data[l][2] for l in levels]))
    offsets=np.cumsum([0]+[len(data[l][0]) for l in levels])
    @jax.jit
    def chunk(p,st,key,n,dx,dc,dd):
        def body(_,carry):
            p,st,key,v=carry
            key,k1,k2=jax.random.split(key,3)
            # Balanced levels, so fine smooth leaves do not overwhelm coarse fronts.
            rows=[]
            for i in range(len(levels)):
                kk=jax.random.fold_in(k1,i)
                rows.append(jax.random.randint(kk,(a.batch//len(levels),),int(offsets[i]),int(offsets[i+1])))
            ix=jnp.concatenate(rows)
            p,st,v=step(p,st,dx[ix],dc[ix],dd[ix],k2)
            return p,st,key,v
        return jax.lax.fori_loop(0,n,body,(p,st,key,jnp.array(0.)))
    res=dict(meta=C.metadata(),config=vars(a),provenance=provenance,status='running',log=[],precision='float64',q=q,resume_model_sha256=resume_sha)
    key=jax.random.PRNGKey(a.seed+1)
    for start in range(0,a.steps,1000):
        count=min(1000,a.steps-start)
        params,state,key,lv=chunk(params,state,key,count,dx,dc,dd)
        metrics={str(l):tuple(map(float,evaluate(params,*vb[l]))) for l in levels}
        row=dict(step=start+count,seconds=time.perf_counter()-t0,train_mse=float(lv),
                 val_mse={l:v[0] for l,v in metrics.items()},val_rate_mse={l:v[1] for l,v in metrics.items()})
        res['log'].append(row)
        print(row,flush=True)
        payload=dict(params=jax.tree_util.tree_map(np.asarray,params),k=a.k,q=q,width=a.width,
                     pod=bases,pod_pooled=basis,seed=a.seed,data_tag=a.data,steps=start+count,rate_weight=a.rate_weight,architecture=a.architecture,trained_base_p=a.base_p)
        path=out/f'model_{a.tag}.pkl'
        with path.open('wb') as f: pickle.dump(payload,f)
        res.update(model_sha256=C.sha(path),model_bytes=path.stat().st_size)
        C.save(out/'train.json',res)
    dst=C.SHARED/'models';dst.mkdir(exist_ok=True,parents=True)
    target=dst/path.name
    assert not target.exists(),target
    target.write_bytes(path.read_bytes())
    # Independent validation after the same latent fit used by the solver.
    # Retain distributions, not only an encoder-average training metric.
    fit,_=M.fitting_functions(params,a.k,15,base_p=a.base_p,homogeneous=homogeneous,normalize_base=bool(a.base_p))
    def tangent_error(t,c,d):
        high=lambda z:M.decode(params,z,c,homogeneous).at[base].set(0.)
        val=high(t[:a.k])
        parts=[jax.jacfwd(high)(t[:a.k]),jnp.eye(D)[:,base]]
        if not homogeneous:parts.append(val[:,None])
        J=jnp.concatenate(parts,axis=1)
        A=J.T@J;diag=jnp.diag(A)
        v=jnp.linalg.solve(A+jnp.diag(1e-10*(diag+diag.mean())),J.T@d)
        return jnp.sum((J@v-d)**2)
    tangent_error=jax.jit(jax.vmap(tangent_error))
    res['postfit_validation']={}
    for l in levels:
        xx,cc,dd=vb[l];n=len(xx)
        dimension=a.k+len(base)+(0 if homogeneous else 1)
        th,yy,err=fit(xx,cc,jnp.zeros((n,dimension)),jnp.zeros(n,dtype=bool))
        re=np.asarray(tangent_error(th,cc,dd))
        V=jnp.asarray(bases[l][:,:dimension-len(base)])
        pe=np.asarray(jnp.sum((xx-xx@V@V.T)**2,axis=1))
        pr=np.asarray(jnp.sum((dd-dd@V@V.T)**2,axis=1))
        res['postfit_validation'][str(l)]=dict(state_squared_errors=np.asarray(err).tolist(),rate_squared_errors=re.tolist(),
                                              pod_state_squared_errors=pe.tolist(),pod_rate_squared_errors=pr.tolist(),
                                              rate_available=bool((src/f'rate_val_L{l}.npy').exists()))
    res.update(status='complete',seconds=time.perf_counter()-t0,shared_model=str(target))
    C.save(out/'train.json',res)


if __name__=='__main__': main()
