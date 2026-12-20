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
    if service=='dense':slots=max(slots,N**(2*d))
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
        return float(max(r)),np.r_[q.ravel(),g]
    blocks,sub=jax.device_get(dense_stats(y,z,ref))
    val=np.sqrt(blocks[:,0].sum(1)/blocks[:,1].sum(1))
    return float(max(val)),np.r_[blocks.ravel(),sub.ravel()]


def compute(batch,args,steps,spec,mode):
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
    # with rotated case order. Every distinct case is checked after timing.
    bits=spec[-1]
    dtype=np.float64 if bits==64 else np.float32
    timings=[]
    scores=[]
    evidence=[]
    for start in range(0,4,min(batch,4)):
        order=(np.arange(batch)+start)%4
        inputs=jax.device_put(zs[order].astype(dtype))
        y,times=clock(inputs,args,count,spec,mode,3 if batch==1 else 5)
        timings.append(times)
        assert all(a.dtype==dtype or a.dtype==(np.complex128 if bits==64 else np.complex64) for a in jax.tree.leaves(y))
        for i in range(min(batch,4)):
            score,proof=summarize(jax.tree.map(lambda a:a[i],y),inputs[i],start+i,mode,spec,args,refs,zs)
            scores.append(score)
            evidence.append(proof)
        del y
    return dict(spec=spec,count=count,batch=batch,mode=mode,errors=scores,timing=timings),np.stack(evidence)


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
    for batch in [1,size(spec,d,mode)]:
        if batch==1 and key+'_1' in r['times']:continue
        name=key+'_'+str(batch)
        item,proof=benchmark(r['params'],refs,args,spec,mode,steps,batch)
        r['times'][name]=item
        np.savez_compressed(OUT/(name+'.npz'),proof=proof)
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
            np.savez_compressed(OUT/f'{method}raw{i}.npz',cpu=samples[i],gpu=check,
                               space=np.asarray(b.interpolate(a,args[1][::6],d)),V=np.asarray(args[2]))
            del a,src


def prepare_lookup(r,d,refs):
    train=w.cases(d,0)
    x,v=w.REF[d]
    data=t.make_data(d,train)
    for bits in (32,64):
        memory=memorisers(data,train,d,bits)
        for method in t.LOOK:
            spec=(method,x,v,bits)
            args=jax.device_put(e.bundle(d,spec,None,memory))
            for mode in e.SERVICES:archive(r,d,mode,spec,0,args,refs)
            del args
        del memory
    del data
