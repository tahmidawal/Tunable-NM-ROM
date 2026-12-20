"""Broad-family matched solver services. No test data at module load."""
from functools import partial
from time import perf_counter
from pathlib import Path
import json
import jax
import jax.numpy as j
import numpy as np
import wider as w
import wide_train as t
import velocity_bank as b
import pod_velocity as pod
import study
import cold
from physics import OUT

N=t.N
BANKS=('Tensor','Sobol')
METHODS=['FFT','FFT4','Delta','Delta4','Real']
SERVICES=['state','common','dense']


def bundle(d,spec,bank=None,memory=None):
    method,x,v,bits=spec
    f=np.float64 if bits==64 else np.float32
    def cast(a):return a.astype((np.complex128 if bits==64 else np.complex64) if np.iscomplexobj(a) else f)
    P=cast(cold.cardinal(N if method=='Lin' else x,N)[0])
    if method in BANKS:
        Q,count=bank
        return pod.factors(d,Q,x,v,method,count),P,pod.decoder(Q,N,v)
    V=cast(cold.cardinal(v,N)[0])
    if method in t.LOOK:
        return memory,P,V
    if method=='Lin':
        return (cast(w.u.waves(d)[0]),cast(w.harmonic(d,N))),P,V
    if method=='Rank4':
        omega=np.random.default_rng(2026122640+d).normal(size=(v**d,min(x**d,v**d,128)))
        return (cast(w.harmonic(d,x)),cast(omega)),P,V
    return cast(w.harmonic(d,x)),P,V


def state(z,op,steps,spec,frames):
    method,x,v,bits=spec
    if method in BANKS:return pod.evolve(z,op,frames)
    if method in t.LOOK:
        data,table=op[:2]
        vals=table[:,-1:] if frames==1 else table
        return j.tensordot(t.weights(z,data,method),vals,axes=1)
    if method=='Lin':return w.lin(z,v,steps,frames,op[0])
    if method=='Rank4':return w.grid(z,op[0],v,steps,frames,method,op[1])
    return w.grid(z,op,v,steps,frames,method)


def output(z,h,args,spec,service):
    method,x,v,bits=spec
    op,P,V=args
    d=(len(z)-4)//4
    if service=='common':
        k=w.params(z)[0]
        if method in BANKS:return pod.common(h,k,P)
        if method in t.LOOK:return b.observables(h,z,P)
        if method=='Lin':
            rho=(h.sum(-1)*(12/v)**d@op[1]).real.reshape((4,)+(N,)*d)
            return b.common(rho,k,P,d)
        return b.observables(h,z,P)
    if method in BANKS:return pod.dense(h,P,V)+w.bg(z,N)
    if method=='Lin':
        h=w.lin_dense(h,op[1],d,v)
    return w.dm.project(h,P,V,0.,w.bg(z,N))


def call(z,args,steps,spec,service):
    if spec[0] in t.LOOK and service=='common':
        data,table,rho=args[0]
        return b.common(j.tensordot(t.weights(z,data,spec[0]),rho,axes=1),w.params(z)[0],args[1],(len(z)-4)//4)
    h=state(z,args[0],steps,spec,1 if service in ('state','last') else 4)
    if service=='state':return h
    if service=='check':
        return output(z,h,args,spec,'dense'),output(z,h,args,spec,'common')
    return output(z,h,args,spec,service)


@partial(jax.jit,static_argnames=('spec','service'))
def batched(z,args,steps,spec,service):
    return jax.vmap(lambda a:call(a,args,steps,spec,service))(z)


def errors(y,c,z,ref,obs):
    d=(len(z)-4)//4
    h=y.astype(j.float64)-w.bg(z.astype(j.float64),N)
    blocks=w.blocks(h,ref)
    e=j.sqrt(blocks[:,0].sum(1)/blocks[:,1].sum(1))
    common=b.metrics(c,obs)
    raw=h[(slice(None),)+(slice(None,None,6),)*(d*2)]
    return j.concatenate((e,common)),blocks,raw


assess=jax.jit(errors)


# Bracket a spatial/velocity source and a step count for each deliverable.
X=(4,6,8,10,12,16,20,24)
V=(8,12,16,20,24,28,32,40)
LADDER=((6,12),(8,16),(10,20),(12,24),(16,28),(16,32))
GROUPS={1:['FFT','FFT4'],2:['Delta','Delta4'],3:['Real'],4:['Rank4']}


def cases(r,d,prefix=''):
    z=w.cases(d,2)
    r.update(family='wide',d=d,params=z,seeds=[w.seed(d,q) for q in (0,1,2)],
             mesh=[N],width=None,T=w.T,steps='individual menu',reference=t.REF[d],fine=t.FINE[d])
    refs=[]
    for i,a in enumerate(z):
        save={}
        ref,obs,row=t.reference(d,a,save)
        if prefix:save["fixed"]=np.asarray(ref[(slice(None),)+(slice(None,None,6),)*(2*d)])
        refs.append((ref,obs))
        np.savez_compressed(OUT/f'{prefix}c{i}.npz',**save)
        r['rows'].append(row)
        print('ref',d,i,max(row['lin']),max(row['space']),flush=True)
    return refs


def key(spec,steps):
    return '_'.join(map(str,(*spec,steps)))


@jax.jit
def details(y,c,z,ref,obs):
    e,blocks,raw=errors(y,c,z,ref,obs)
    rho,E=c
    red=w.blocks(rho.astype(j.float64),obs[0])
    samples=rho[(slice(None),)+(slice(None,None,6),)*(rho.ndim-1)]
    return e,blocks,raw,red,E,samples


def screen(r):
    number=int(r['panel'][6:])
    d=number%10
    group=number//10
    refs=cases(r,d)
    r.update(rank_seed=2026122640+d,precision_menu=[32,64],ladder=LADDER)
    methods=GROUPS[group] if group else METHODS+['Rank4']
    rows={}
    picks={}
    proof={}
    for method in methods:
        for bits in (32,64):
            best={}
            fourth=method.endswith('4')
            high=10 if fourth else 40
            mesh={}
            def test(x,v,count,last=False):
                spec=(method,x,v,bits)
                label=('last_' if last else '')+key(spec,count)
                if label in rows: return rows[label]['peak']
                if (x,v) not in mesh:mesh[x,v]=jax.device_put(bundle(d,spec))
                args=mesh[x,v]
                values=[]
                evidence=[]
                for i,(z,(ref,obs)) in enumerate(zip(r['params'],refs)):
                    a=z.astype(np.float32 if bits==32 else np.float64)
                    if last:
                        y=batched(a[None],args,count,spec,'last')
                        assert a.dtype==y.dtype
                        h=y[0].astype(j.float64)-w.bg(z,N)
                        blocks=np.asarray(w.blocks(h,ref[-1:]))
                        e=np.sqrt(blocks[0,0].sum()/blocks[0,1].sum())
                        if not np.isfinite(e):break
                        values.append([e]*6)
                        evidence.append(np.r_[blocks.ravel(),np.asarray(h[(slice(None),)+(slice(None,None,6),)*(2*d)]).ravel()])
                        del y,h
                        if i>=1 and e>.01:break
                        continue
                    y,c=batched(a[None],args,count,spec,'check')
                    assert y.dtype==a.dtype and c[0].dtype==a.dtype
                    e,*rest=jax.device_get(details(y[0],(c[0][0],c[1][0]),z,ref,obs))
                    del y,c
                    if not np.isfinite(e).all(): break
                    values.append(e)
                    evidence.append(np.concatenate([b.ravel() for b in rest]))
                    if i>=1 and max(e[:4])>.01 and max(e[4:])>.01:break
                peak=[1e30,1e30] if len(values)<len(refs) else [float(np.max(np.array(values)[:,:4])),float(np.max(np.array(values)[:,4:]))]
                rows[label]=dict(errors=values,peak=peak)
                if evidence:proof[label]=np.stack(evidence)
                print(label,len(values),peak if len(values)==len(refs) else 'reject',flush=True)
                return peak
            base=high
            for task in (0,1,2):
                high=base*(4 if task==2 else 1)
                accept=lambda x,v,t:test(x,v,t,task==2)[min(task,1)]<=.01
                first=next(((x,v) for x,v in LADDER if accept(x,v,high)),None)
                if first is None:
                    if accept(N,N,high):first=(N,N)
                    else:continue
                frontier=set()
                def descend(x,v):
                    if (x,v) in frontier:return
                    frontier.add((x,v))
                    for a,b0 in [(X[X.index(x)-1],v),(x,V[V.index(v)-1])]:
                        if a<=x and b0<=v and accept(a,b0,high):descend(a,b0)
                descend(*first)
                if accept(N,N,high):descend(N,N)
                top=[]
                for x,v in sorted(frontier):
                    # Integer bisection retains both endpoints and the nearest lower miss.
                    lo,hi=0,high
                    while hi-lo>1:
                        mid=(hi+lo)//2
                        if accept(x,v,mid):hi=mid
                        else:lo=mid
                    top.append([x,v,hi])
                best[['dense','common','state'][task]]=top
            picks[f'{method}_{bits}']=best
            print('brackets',method,bits,best,flush=True)
            jax.clear_caches()
    r.update(picks=picks,trials=rows)
    for i in range(0,len(proof),100):
        np.savez_compressed(OUT/f'proof{i}.npz',**{k:proof[k] for k in list(proof)[i:i+100]})


def run(r):
    if r['panel'].startswith('sweep'):screen(r)
    else:
        import broad_times
        broad_times.run(r)
