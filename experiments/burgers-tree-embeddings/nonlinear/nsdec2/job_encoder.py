"""Amortize expensive latent fitting using independent training leaves only.

The trained decoder, its tangent, and the matched POD stay fixed. A learned
encoder correction predicts the teacher's optimized latent fit, permitting
zero-iteration online fitting to be tested without using development targets.
"""
import argparse,pickle,time
from pathlib import Path
import numpy as np
import common as C
import model as M
import jax
import jax.numpy as jnp
import optax


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--model',required=True);ap.add_argument('--tag',required=True)
    ap.add_argument('--seed',type=int,default=2026120609);ap.add_argument('--steps',type=int,default=80000);ap.add_argument('--width',type=int,default=64)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);src=C.SHARED/'models'/f'model_{a.model}.pkl'
    teacher=pickle.loads(src.read_bytes());assert teacher['architecture']=='homogeneous' and not teacher.get('trained_base_p') and 'enc_refine' not in teacher['params']
    tp=jax.tree_util.tree_map(jnp.asarray,teacher['params']);k,q=teacher['k'],teacher['q'];t0=time.perf_counter();sets={};provenance=[]
    fit,_=M.fitting_functions(tp,k,15,homogeneous=True)
    for split in ('train','val'):
        values=[];conditions=[];targets=[]
        for l in sorted(teacher['pod']):
            path=C.SHARED/'data'/teacher['data_tag']/f'{split}_L{l}.npy';cc=np.load(path)[:,:q,:q].reshape(-1,q*q)
            cc[:,0]=0.;cc/=np.maximum(np.linalg.norm(cc,axis=1,keepdims=True),1e-12)
            info=np.load(path.with_name(f'info_{split}_L{l}.npy'));c=C.condition(l,info[:,2]);latent=[]
            # Balanced deterministic subsample; all targets remain training or
            # independent validation data, never benchmark trajectories.
            take=np.linspace(0,len(cc)-1,min(len(cc),4096 if split=='train' else 1024),dtype=int)
            cc=cc[take];c=c[take]
            for start in range(0,len(cc),256):
                n=min(256,len(cc)-start);x=np.pad(cc[start:start+n],((0,256-n),(0,0)));cf=np.pad(c[start:start+n],(0,256-n))
                th,_,_=fit(jnp.asarray(x),jnp.asarray(cf),jnp.zeros((256,k+1)),jnp.zeros(256,bool));latent.append(np.asarray(th)[:n,:k])
            values.append(cc);conditions.append(c);targets.append(np.concatenate(latent))
            provenance.append(dict(path=str(path),sha256=C.sha(path),count=len(cc),split=split,level=l))
        sets[split]=tuple(jnp.asarray(np.concatenate(v)) for v in (values,conditions,targets))
    key=jax.random.PRNGKey(a.seed);pp=M.init(key,k,teacher['pod_pooled'],a.width);enc=pp['enc']
    # Zero initialization of the final correction preserves the original
    # inverse before optimization and avoids a changed decoder parameterization.
    enc[-1]=dict(w=jnp.zeros_like(enc[-1]['w']),b=jnp.zeros_like(enc[-1]['b']))
    schedule=optax.warmup_cosine_decay_schedule(1e-5,.001,500,a.steps,1e-5);opt=optax.adam(schedule);state=opt.init(enc)
    @jax.jit
    def loss(enc,x,c,target):
        z=M.encode(tp,x,c)+M.network(enc,jnp.concatenate([x,c[:,None]],axis=1))
        y=M.decode(tp,z,c,True)
        return jnp.mean(jnp.sum((z-target)**2,axis=1))+.05*jnp.mean(jnp.sum((y-x)**2,axis=1))
    @jax.jit
    def chunk(enc,state,key,n,x,c,target):
        def step(_,carry):
            enc,state,key,lv=carry;key,ki=jax.random.split(key);ix=jax.random.randint(ki,(256,),0,len(x))
            lv,g=jax.value_and_grad(loss)(enc,x[ix],c[ix],target[ix]);up,state=opt.update(g,state,enc)
            return optax.apply_updates(enc,up),state,key,lv
        return jax.lax.fori_loop(0,n,step,(enc,state,key,jnp.array(0.)))
    @jax.jit
    def evaluate(enc,x,c,target):
        old=M.encode(tp,x,c);new=old+M.network(enc,jnp.concatenate([x,c[:,None]],axis=1))
        return tuple(jnp.mean(jnp.sum((M.decode(tp,z,c,True)-x)**2,axis=1)) for z in (old,new,target))
    result=dict(meta=C.metadata(),config=vars(a),model_summary=dict(k=k,q=q,leaf_dimension=k+1,decoder_width=teacher['width'],encoder_refine_width=a.width),teacher_sha256=C.sha(src),data_tag=teacher['data_tag'],provenance=provenance,status='running',log=[],precision='float64')
    for start in range(0,a.steps,2000):
        enc,state,key,lv=chunk(enc,state,key,min(2000,a.steps-start),*sets['train']);old,new,floor=map(float,evaluate(enc,*sets['val']))
        row=dict(step=start+2000,seconds=time.perf_counter()-t0,loss=float(lv),val_old_state_mse=old,val_new_state_mse=new,val_fitted_state_mse=floor)
        result['log'].append(row);print(row,flush=True)
    x,c,target=sets['val'];old=M.encode(tp,x,c);new=old+M.network(enc,jnp.concatenate([x,c[:,None]],axis=1))
    result['validation']={name:np.asarray(jnp.sum((M.decode(tp,z,c,True)-x)**2,axis=1)).tolist() for name,z in (('old_squared_errors',old),('new_squared_errors',new),('fitted_squared_errors',target))}
    payload=dict(teacher,params=jax.tree_util.tree_map(np.asarray,dict(tp,enc_refine=enc)),amortized_from=a.model,encoder_refine_width=a.width)
    dst=out/f'model_{a.tag}.pkl';target=C.SHARED/'models'/dst.name;assert not target.exists();dst.write_bytes(pickle.dumps(payload));target.write_bytes(dst.read_bytes())
    result.update(status='complete',model_sha256=C.sha(dst),seconds=time.perf_counter()-t0)
    C.save(out/'encoder.json',result)

if __name__=='__main__':main()
