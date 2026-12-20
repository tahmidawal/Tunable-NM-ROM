"""Paired elapsed times. Static tables and bases stay on device."""
from functools import partial
from time import perf_counter
import json
import numpy as np
import jax
import jax.numpy as j
import broad_bench as e
import wide_train as t
import wider as w
import velocity_bank as b
import pod_velocity as pod
from physics import OUT
import study

N=e.N


def size(spec,d,service):
    method,x,v,bits=spec
    slots=1 if method in t.LOOK else ((x*v)**d if x else 2*d*v**d)
    if method in t.LOOK and service=='state':slots=(x*v)**d
    # Position interpolation precedes velocity interpolation. Linear decoding
    # actually constructs a complex intermediate on the larger velocity grid.
    if service=='dense':slots=max(slots,N**(2*d),(N*v)**d)
    # Budget simultaneous VMAP states conservatively for live FFT and RK buffers.
    cap=2**28
    return max(1,min(64,2**int(np.floor(np.log2(cap/slots)))))


def memorisers(data,train,d,bits):
    dtype=j.float64 if bits==64 else j.float32
    y=data.astype(dtype)
    rho=y.sum(tuple(range(d+2,2*d+2)))*(12/y.shape[-1])**d
    A=jax.tree.map(lambda a:a.astype(dtype),t.lookup_data(train))
    return A,y,rho


@jax.jit
def dense_stats(y,z,ref):
    h=y.astype(j.float64)-w.bg(z,N)
    return w.blocks(h,ref),h[(slice(None),)+(slice(None,None,6),)*(h.ndim-1)]


@partial(jax.jit,static_argnames=('spec',))
def final_decode(z,h,args,spec):
    if spec[0] in ("Product","Factor","Global"):
        import three
        return three.output(z,h,args,spec[0],"dense")
    return e.output(z,h,args,spec,'dense')


def summarize(y,a,idx,mode,spec,args,refs,zs):
    # Reconstruct an actual timed source state outside the clock.
    z=zs[idx]
    ref,obs=refs[idx]
    if mode=='state':
        y=final_decode(a,y,args,spec)
        ref=ref[-1:]
    if mode=='common':
        q,g=jax.device_get(y)
        r=np.asarray(b.metrics(y,obs))
        return float(max(r)),np.r_[q.ravel(),g],None
    blocks,sub=jax.device_get(dense_stats(y,z,ref))
    val=np.sqrt(blocks[:,0].sum(1)/blocks[:,1].sum(1))
    target=np.asarray(ref[(slice(None),)+(slice(None,None,6),)*(ref.ndim-1)])
    fixed=np.linalg.norm((sub-target).reshape(len(sub),-1),axis=1)/np.linalg.norm(target.reshape(len(sub),-1),axis=1)
    return float(max(val)),np.r_[blocks.ravel(),sub.ravel()],fixed


def compute(batch,args,steps,spec,mode):
    if spec[0] in ("Product","Factor","Global"):
        import three_clock
        return three_clock.batched(batch,args,steps,spec[0],mode)
    return e.batched(batch,args,steps,spec,mode)


def clock(batch,args,steps,spec,mode,reps=3):
    a=jax.block_until_ready(compute(batch,args,steps,spec,mode))
    del a
    study.burn()
    times=[]
    for i in range(reps):
        start=perf_counter()
        y=jax.block_until_ready(compute(batch,args,steps,spec,mode))
        times.append(1e3*(perf_counter()-start)/len(batch))
        if i+1<reps:del y
    return y,times


def benchmark(zs,refs,args,spec,mode,count,batch):
    # batch 1: time all four cases. Larger: one balanced batch repeated
    # in the same order. Every distinct case is checked after timing.
    bits=spec[-1]
    dtype=np.float64 if bits==64 else np.float32
    timings=[]
    scores=[]
    evidence=[]
    samples=[]
    for start in range(0,4,min(batch,4)):
        order=(np.arange(batch)+start)%4
        inputs=jax.device_put(zs[order].astype(dtype))
        y,times=clock(inputs,args,count,spec,mode,3 if batch==1 else 5)
        timings.append(times)
        assert all(a.dtype==dtype or a.dtype==(np.complex128 if bits==64 else np.complex64) for a in jax.tree.leaves(y))
        for i in range(min(batch,4)):
            score,proof,subset=summarize(jax.tree.map(lambda a:a[i],y),inputs[i],start+i,mode,spec,args,refs,zs)
            scores.append(score)
            evidence.append(proof)
            samples.append(subset)
        del y
    return dict(spec=spec,count=count,batch=batch,mode=mode,errors=scores,timing=timings,samples=samples),np.stack(evidence)


def cpu_clock(zs,args,spec):
    cpu=jax.devices('cpu')[0]
    out=[]
    samples=[]
    with jax.default_device(cpu):
        inputs=jax.device_put(zs,cpu)
        a=jax.device_put(args,cpu)
        for z in inputs:
            param=z[None]
            f=lambda:e.batched(param,a,16,spec,'state')
            y=f().block_until_ready()
            assert y.device.platform=='cpu'
            times=[]
            for rep in range(3):
                start=perf_counter()
                y=f().block_until_ready()
                times.append((perf_counter()-start)*1000)
            out.append(times)
            samples.append(np.asarray(y).ravel()[::max(1,y.size//128)])
    return out,np.stack(samples)


def archive(r,d,mode,spec,steps,args,refs,control=False):
    key=e.key(spec,steps)+'_'+mode
    batches=[1,size(spec,d,mode)]
    if d==3 and batches[1]!=2:batches.append(2)
    for batch in batches:
        if key+'_'+str(batch) in r['times']:continue
        name=key+'_'+str(batch)
        item,proof=benchmark(r['params'],refs,args,spec,mode,steps,batch)
        r['times'][name]=item
        np.savez_compressed(OUT/(f'd{d}'+name+'.npz'),proof=proof)
        print(name,round(max(item['errors']),6),round(float(np.median(item['timing'])),5),flush=True)


def prepare_bank(r,d,refs):
    raw=dict(np.load(f'pod{d}.npz'))
    spec_data=json.loads(open(f'fit{d}.json').read())
    r['width']=spec_data['choices']
    for method,z in r['width'].items():
        spec=(method,z['x'],z['m'],64)
        args=jax.device_put(e.bundle(d,spec,(raw['ids'],z['b'])))
        for mode in e.SERVICES:
            archive(r,d,mode,spec,16,args,refs)
        # Retain coefficients at selected positions before velocity decoding.
        cpu,samples=cpu_clock(r['params'],args,spec)
        r['cpu'][method]=cpu
        for i,zs in enumerate(r['params']):
            src=e.batched(j.asarray(zs[None]),args,16,spec,'state')[0,0]
            check=np.asarray(src).ravel()[::max(1,src.size//128)]
            a=pod.advance(zs,args[0])
            np.savez_compressed(OUT/f'd{d}{method}raw{i}.npz',cpu=samples[i],gpu=check,
                               space=np.asarray(b.interpolate(a,args[1][::6],d)),V=np.asarray(args[2]))
            del a,src


def prepare_lookup(r,d,refs):
    train=w.cases(d,0)
    x,v=w.REF[d]
    study.burn()
    start=perf_counter()
    data=t.make_data(d,train)
    fit=perf_counter()
    Q,cov=pod.learn(data)
    end=perf_counter()
    # Original basis remains frozen. Measure independent regeneration costs.
    err=float(np.max(np.abs(cov-np.load(f'pod{d}.npz')['stats'])))
    assert err<1e-9
    off={}
    for method,choice in r['width'].items():
        then=perf_counter()
        spec=(method,choice['x'],choice['m'],64)
        jax.block_until_ready(jax.device_put(e.bundle(d,spec,(Q,choice['b']))))
        off[method]=perf_counter()-then
    r['offline']=dict(generation=fit-start,training=end-fit,assembly=off,cov_gap=err)
    for bits in (32,64):
        memory=memorisers(data,train,d,bits)
        for method in t.LOOK:
            spec=(method,x,v,bits)
            args=jax.device_put(e.bundle(d,spec,None,memory))
            for mode in e.SERVICES:archive(r,d,mode,spec,0,args,refs)
            del args
        del memory
    del data


def prepare_grids(r,d,refs):
    menu=json.loads(open('shortlist.json').read())[str(d)]
    for label,points in menu.items():
        method,bits=label.split('_')
        slots=set()
        for mode,items in points.items():
            for x,v,count in items:
                slots.add((mode,x,v,count))
        for mode in e.SERVICES:
            if not any(k[0]==mode for k in slots):
                slots.add((mode,12,24,(8 if method.endswith('4') else 32)*(4 if mode=='state' else 1)))
        for mode,x,v,count in sorted(slots):
            spec=(method,x,v,int(bits))
            args=jax.device_put(e.bundle(d,spec))
            archive(r,d,mode,spec,count,args,refs)
            del args
        jax.clear_caches()
    for bits in (32,64):
        for v,count in [(16,8),(24,16),(32,32)]:
            spec=('Lin',0,v,bits)
            args=jax.device_put(e.bundle(d,spec))
            for mode in e.SERVICES:
                archive(r,d,mode,spec,count*(4 if mode=='state' else 1),args,refs)
        jax.clear_caches()


@jax.jit
def dispatch_floor(z):
    return z+1.


def launch(z):
    fn=lambda:dispatch_floor(z).block_until_ready()
    fn()
    study.burn()
    times=[]
    for _ in range(31):
        start=perf_counter()
        fn()
        times.append(1e3*(perf_counter()-start))
    return times


def one(r,d):
    r.update(times={},cpu={},rank_seed=2026122640+d,precision_menu=[32,64])
    refs=e.cases(r,d,f'd{d}')
    r["launch"]=launch(jax.device_put(r["params"][:1]))
    prepare_bank(r,d,refs)
    jax.clear_caches()
    prepare_lookup(r,d,refs)
    jax.clear_caches()
    prepare_grids(r,d,refs)



def run(r):
    r.update(family='wide',bydim={},mesh=[N],T=w.T,steps='per service',width={},seeds={})
    for d in (1,2,3):
        row={'rows':[]}
        one(row,d)
        r['bydim'][d]=row
        r['seeds'][d]=row['seeds']
        r['width'][d]=row['width']
        jax.clear_caches()
        print('finished dimension',2*d,flush=True)
