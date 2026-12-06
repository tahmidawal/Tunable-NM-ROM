"""Distil a small homogeneous map using independent training leaves only.

Match teacher values and latent tangents at encoded and perturbed training
latents. Keep the learned skip basis and linear control fixed. No development
fields or solver trajectories enter this fit.
"""
import argparse,pickle,time
from pathlib import Path
import common as C
import model as M
import numpy as np
import jax
import jax.numpy as jnp
import optax


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--teacher',default='h9q8r25w128');ap.add_argument('--tag',default='r2dist32')
    ap.add_argument('--width',type=int,default=32);ap.add_argument('--steps',type=int,default=120000);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);path=C.SHARED/'models'/f'model_{a.teacher}.pkl'
    teacher=pickle.loads(path.read_bytes());tp=jax.tree_util.tree_map(jnp.asarray,teacher['params']);k=teacher['k'];q=teacher['q'];t0=time.perf_counter()
    rows=[];conditions=[];provenance=[]
    for l in C.LEVELS:
        src=C.SHARED/'data'/teacher['data_tag']/f'train_L{l}.npy';info=src.with_name(f'info_train_L{l}.npy')
        cc=np.load(src)[:,:q,:q].reshape(-1,q*q);cc[:,0]=0;cc/=np.maximum(np.linalg.norm(cc,axis=1,keepdims=True),1e-12)
        x=jnp.asarray(cc);c=jnp.asarray(C.condition(l,np.load(info)[:,2]));z=M.encode(tp,x,c)
        rows.append(z);conditions.append(c);provenance.append(dict(path=str(src),sha256=C.sha(src),count=len(cc),split='train',level=l))
    zz=jnp.concatenate(rows);cf=jnp.concatenate(conditions)
    p=M.init(jax.random.PRNGKey(981),k,teacher['pod_pooled'],a.width);p['basis']=tp['basis']
    # Preserve the teacher encoder as part of the interface; only the student
    # decoder is optimized. Neural deployment cost is dominated by the latter.
    p['enc']=tp['enc'];dec=p['dec'];sched=optax.warmup_cosine_decay_schedule(1e-5,.001,500,a.steps,1e-5);opt=optax.adam(sched);st=opt.init(dec)
    @jax.jit
    def chunk(dec,st,key,n):
        def body(_,carry):
            dec,st,key,lv=carry;key,ki,kn=jax.random.split(key,3);ix=jax.random.randint(ki,(256,),0,len(zz))
            z=zz[ix]+.1*jax.random.normal(kn,(256,k),dtype=jnp.float64);c=cf[ix]
            yt,jt=M.homogeneous_value_jacobian(tp,z,c)
            def loss(d):
                pp=dict(p,dec=d);y,j=M.homogeneous_value_jacobian(pp,z,c)
                return jnp.mean(jnp.sum((y-yt)**2,1))+.1*jnp.mean(jnp.sum((j-jt)**2,(1,2)))
            lv,g=jax.value_and_grad(loss)(dec);up,st=opt.update(g,st,dec);return optax.apply_updates(dec,up),st,key,lv
        return jax.lax.fori_loop(0,n,body,(dec,st,key,jnp.array(0.)))
    result=dict(meta=C.metadata(),config=vars(a),teacher_sha256=C.sha(path),provenance=provenance,status='running',log=[],precision='float64')
    key=jax.random.PRNGKey(982)
    for start in range(0,a.steps,2000):
        dec,st,key,loss=chunk(dec,st,key,min(2000,a.steps-start));row=dict(step=start+2000,loss=float(loss),seconds=time.perf_counter()-t0)
        result['log'].append(row);print(row,flush=True)
    pp=dict(p,dec=dec);payload=dict(teacher,params=jax.tree_util.tree_map(np.asarray,pp),width=a.width,distilled_from=a.teacher)
    target=C.SHARED/'models'/f'model_{a.tag}.pkl';assert not target.exists();dst=out/target.name
    dst.write_bytes(pickle.dumps(payload));target.write_bytes(dst.read_bytes())
    result.update(status='complete',model_sha256=C.sha(dst),seconds=time.perf_counter()-t0)
    C.save(out/'distill.json',result)


if __name__=='__main__':main()
