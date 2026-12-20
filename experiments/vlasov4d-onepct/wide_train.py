"""Development, search and archived evidence on the one-period family."""
from time import perf_counter
from functools import partial
import jax
import jax.numpy as j
import numpy as np
import wider as w
import velocity_bank as b
from physics import OUT
import study
import cold

REF=dict(w.REF)
REF[3]=(16,28)
FINE=dict(w.FINE)
FINE[3]=(20,32)
N=16
LOOK=('Affine','Kernel','Quadratic')


def features(z):
    k,h,t,c=w.params(z)
    return j.concatenate([(z[:4]-.5)*2,c.real/.04,c.imag/.04])


def lookup_data(train):
    a=jax.vmap(features)(train)
    X=j.concatenate([j.ones((len(a),1)),a],1)
    linear=j.linalg.pinv(X)
    dist=j.sum((a[:,None]-a)**2,2)
    scale=j.median(dist)
    I=j.eye(len(a))
    kernel=j.linalg.inv(j.exp(-dist/scale)+1e-8*I)@(I-X@linear)
    quadratic=j.linalg.inv((1+a@a.T/a.shape[1])**2+1e-8*I)
    return a,linear,scale,kernel,quadratic


def weights(z,data,name):
    a,B,scale,R,Q=data
    f=features(z)
    base=j.append(j.ones(1,dtype=f.dtype),f)@B
    if name=='Affine': return base
    if name=='Kernel': return base+j.exp(-j.sum((a-f)**2,1)/scale)@R
    return (1+f@a.T/a.shape[1])**2@Q


def make_data(d,train):
    x,v=w.REF[d]
    Z=w.harmonic(d,x)
    return j.stack([w.solution(z,Z,v,16).block_until_ready() for z in train]).block_until_ready()


def reference(d,z,save):
    x,v=REF[d]
    m,l=FINE[d]
    Z=w.harmonic(d,x)
    y=w.solution(z,Z,v,16)
    row=dict(outside=w.diagnostic(z,d,y,save))
    for tag,count,arm in [('half',8,'FFT4'),('lin',64,'Lin')]:
        h=w.solution(z,Z,v,count,arm)
        row[tag]=w.score(save,tag,h,y)
        del h
    fine=w.solution(z,w.harmonic(d,m),l,16)
    row['space']=w.score(save,'space',w.lift(y,m,l),fine)
    del fine
    ref=w.lift(y,N,N).block_until_ready()
    P=cold.cardinal(x,N)[0]
    obs=measure(y,z,P)
    save.update(view=w.samples(ref),rho=np.asarray(obs[0]),energy=np.asarray(obs[1]))
    return ref,obs,row


measure=jax.jit(b.observables)
from_bank=jax.jit(lambda a,k,P:b.common(a[...,0],k,P,a.ndim-2))
metric=jax.jit(b.metrics)
combine=jax.jit(lambda row,data:j.tensordot(row,data,axes=1))


def rank_menu(d):
    return sorted([(x**d*r,x,r) for x in b.SPACE[d] for r in b.RANKS[d]])


def trial(d,dev,refs,obs,ids,x,r,rule,count,archive,label):
    ops=jax.device_put(b.operators(ids[:r],x,rule,count))
    P=jax.device_put(cold.cardinal(x,N)[0])
    V=jax.device_put(b.basis(ids[:r],N))
    proof=[]
    scores=[]
    for i,z in enumerate(dev):
        a=b.train_evolve(z,ops)
        y=b.train_decode(a,P,V)
        c=from_bank(a,w.params(z)[0],P)
        blocks=np.asarray(w.blocks(y,refs[i]))
        extra=np.asarray(metric(c,obs[i]))
        if not np.isfinite(blocks).all() or not np.isfinite(extra).all(): break
        scores.append(np.r_[np.sqrt(blocks[:,0].sum(1)/blocks[:,1].sum(1)),extra])
        proof.append((blocks,np.asarray(c[0]),np.asarray(c[1])))
        if max(scores[-1])>.01:break
    if not scores:return None
    archive[label]=np.stack([np.r_[a.ravel(),g.ravel(),e] for a,g,e in proof])
    return np.stack(scores)


def search(d,dev,refs,obs,ids,r,archive):
    choices={}
    trial_log={}
    for width,x,m in rank_menu(d):
        side=int(ids[:m].max())+1
        label=f'Tensor_{x}_{m}_{side}'
        e=trial(d,dev,refs,obs,ids,x,m,'Tensor',side,archive,label)
        trial_log[label]=e
        print(d,label,None if e is None else (len(e),e.max(axis=0)),flush=True)
        if e is not None and len(e)==len(dev) and e.max()<=.01:
            choices['Tensor']=dict(x=x,m=m,width=width,b=side,peak=e.max())
            break
    if 'Tensor' not in choices:
        width,x,m=rank_menu(d)[-1]
        choices['failed']=dict(x=x,m=m,width=width,b=int(ids[:m].max())+1)
    for count in b.SAMPLES:
        label=f'Sobol_{x}_{m}_{count}'
        e=trial(d,dev,refs,obs,ids,x,m,'Sobol',count,archive,label)
        trial_log[label]=e
        print(d,label,None if e is None else (len(e),e.max(axis=0)),flush=True)
        if e is not None and len(e)==len(dev) and e.max()<=.01:
            choices['Sobol']=dict(x=x,m=m,width=width,b=count,peak=e.max())
            break
    r.update(choices=choices,trials=trial_log)


def train(r,d):
    train=w.cases(d,0)
    dev=w.cases(d,1)
    if r['panel'].startswith('wideL2') and len(r['panel'])>6:
        dev=np.concatenate((dev,np.random.default_rng(w.seed(d,3)).random((16,4+4*d))))
        r.update(extension=w.seed(d,3))
    x,v=w.REF[d]
    r.update(d=d,mesh=[N],steps=b.NSTEPS,reference=REF[d],fine=FINE[d],T=w.T,
             train_mesh=[x,v],train=train,params=dev,family='wide',width=b.RANKS[d],
             space=b.SPACE[d],sigma=b.SIGMA,sobol=b.SAMPLES,seeds=[w.seed(d,s) for s in (0,1,2)]+[2026122690+d])
    study.burn()
    start=perf_counter()
    data=make_data(d,train)
    t1=perf_counter()
    import pod_velocity as pod
    learned=len(r['panel'])>6
    if learned:
        r.update(architecture='pod',width=pod.RANKS)
        ids,stats=pod.learn(data)
    else:
        ids,stats=b.learn(data,d)
    t2=perf_counter()
    print('data, fit',t1-start,t2-t1,flush=True)
    r.update(values=int(data.size),generation=t1-start,fit=t2-t1)
    np.savez_compressed(OUT/'bank.npz',ids=ids,stats=stats)
    refs,obs=[],[]
    begin=perf_counter()
    lookup=lookup_data(j.asarray(train))
    P=cold.cardinal(x,N)[0]
    for i,z in enumerate(dev):
        save={}
        ref,values,row=reference(d,z,save)
        refs.append(ref)
        obs.append(values)
        for arm in LOOK:
            g=weights(z,lookup,arm)
            save[arm]=np.asarray(g)
            y=combine(g,data)
            row[arm]=w.score(save,arm,w.lift(y,N,N),ref)
            del y
        r['rows'].append(row)
        np.savez_compressed(OUT/f'c{i}.npz',**save)
        print('dev',i,*(round(max(row[k]),6) for k in ['space','lin',*LOOK]),flush=True)
    r['validation']=perf_counter()-begin
    del data
    archive={}
    start=perf_counter()
    if learned:
        pod.search(d,dev,refs,obs,ids,r,archive,N)
        r['search']=perf_counter()-start
        print('selected',r['choices'],flush=True)
        for tag,values in archive.items(): np.savez_compressed(OUT/f'trial_{tag}.npz',a=values)
        return
    search(d,dev,refs,obs,ids,r,archive)
    r['search']=perf_counter()-start
    print('selected',r['choices'],flush=True)
    # Spatial and joint best-fit floors on target grid at selected or exhausted rank.
    choice=r['choices'].get('Tensor',r['choices'].get('failed'))
    xx,mm=choice['x'],choice['m']
    P=np.linalg.qr(cold.cardinal(xx,N)[0])[0]
    Q=j.linalg.qr(j.asarray(b.basis(ids[:mm],N)))[0]
    @jax.jit
    def floor(y,P,Q):
        def one(h):
            den=j.sum(h*h)
            a=h
            for _ in range(d):a=j.tensordot(a,P,axes=(0,0))
            h=a.reshape(N**d,-1).T
            return j.stack((den,j.sum(a*a),j.sum((h@Q)**2)))
        return jax.lax.map(one,y)
    archive['floor']=np.stack([np.asarray(floor(ref,P,Q)) for ref in refs])
    np.savez_compressed(OUT/'trials.npz',**archive)


def run(r):
    if r['panel'].startswith('wide'):train(r,int(r['panel'][-1]))
    else:
        import broad_bench
        broad_bench.run(r)
