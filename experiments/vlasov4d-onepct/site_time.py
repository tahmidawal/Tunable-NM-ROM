"""S1 timing. Frozen solvers, no case-dependent selection or fitting."""
from functools import partial
from time import perf_counter as now
import numpy as np
import jax
import jax.numpy as j
import sites as s
import three as a
import broad_bench as e
import study

@partial(jax.jit,static_argnames=('spec',))
def final(z,h,args,spec):
    return s.decode(z,h,args,spec,'dense')

@jax.jit
def slice_core(y,args):
    # Only one spatial row. Retain its velocity coefficients for a CPU re-decode.
    C=args[0][8]
    h=y if C is None else (y@C).reshape(-1,args[1].shape[1],args[2].shape[1])
    return args[1][0]@h[-1]

def inspect(output,mode,args,spec,z,z0,ref):
    h,c=ref
    if mode=='common':
        B,E,R=jax.device_get(s.observable(output,c))
        vals=s.common(B,E,np.asarray(c[1]))
        return np.max(vals),np.r_[B.ravel(),E,R.ravel()],None
    coeff=None
    if mode=='state':
        if spec[0] in s.ROM:coeff=np.asarray(slice_core(output,args))
        output=final(z0,output,args,spec)
        h=h[-1:]
    B,S=jax.device_get(s.diagnostic(output,z,h))
    return np.max(s.err(B)),np.r_[B.ravel(),S.ravel()],coeff

def cap(spec,mode,B):
    # FFT live work arrays, four states, interpolation scratch and output storage.
    p,n=s.P,s.N
    scale=B*spec[-1]//8
    g=spec[0] not in s.ROM
    native=(spec[1]*spec[2])**p if g else spec[1]*spec[2]
    cost=scale*native*(22 if g else 8)
    if mode=='dense':
        cost+=scale*(5*n**(2*p)+2*(n*spec[2])**p) if g else scale*6*n**(2*p)
    return cost

def timing(r,spec,args,count,mode,B,refs,archive):
    key=s.name((*spec,count,mode,B))
    bound=cap(spec,mode,B)
    if bound>91_000_000_000:
        r['omitted'][key]=['estimate',bound]
        return
    zs=r['params']
    batches=[jax.device_put(zs[(np.arange(B)+i)%len(zs)].astype('d' if spec[-1]==64 else 'f')) for i in range(0,len(zs),B)]
    exe=s.batch.lower(batches[0],args,count,spec,mode).compile()
    sizes=exe.memory_analysis()
    live=sizes.temp_size_in_bytes+sizes.output_size_in_bytes+sizes.argument_size_in_bytes
    if live>87_000_000_000:
        r['omitted'][key]=['compiled',live]
        return
    y=jax.block_until_ready(exe(batches[0],args,count))
    del y
    clocks=[];proof=[];scores=[];coeff=[];probes=[]
    study.burn()
    for i in range(5 if B>=8 else 3):
        times=[]
        for j0,z in enumerate(batches):
            t0=now()
            y=jax.block_until_ready(exe(z,args,count))
            times.append((now()-t0)*1000/B)
            if i==(4 if B>=8 else 2):
                assert all(x.dtype==z.dtype for x in jax.tree.leaves(y))
                for pos in range(min(B,len(zs))):
                    k=j0*B+pos
                    result=jax.tree.map(lambda x:x[pos],y)
                    error,d,c=inspect(result,mode,args,spec,zs[k],z[pos],refs[k])
                    scores.append(error);proof.append(d)
                    truth=archive['reference'][('rho' if mode=='common' else 'sub')+str(k)]
                    if mode=='state':truth=truth[-1:]
                    target=truth.astype(float).ravel()
                    probes.append(float(np.linalg.norm(d[-target.size:]-target)/np.linalg.norm(target)))
                    if c is not None:coeff.append(c)
                    del result
            del y
        clocks.append(times)
    if coeff:
        mid=sum((s.N//2)*s.N**i for i in range(s.P))
        archive['H'+s.name(spec)]=np.asarray(args[2][mid-2:mid+3])
        archive['C'+key]=np.stack(coeff)
    archive[key]=np.stack(proof)
    assert len(scores)==len(zs) and np.isfinite(scores).all()
    r['times'][key]=dict(spec=spec,steps=count,mode=mode,batch=B,peak=max(scores),misses=int(np.sum(np.asarray(scores)>.01)),
                         timing=clocks,probes=probes,med=np.median(scores),ms=np.median(np.median(clocks,axis=0)),bytes=live)
    print(key,max(scores),r['times'][key]['ms'],flush=True)

def run(r,ops,C,refs,freeze):
    r.update(pod_rank=C.shape[0] if C is not None else None,freeze=freeze,times={},omitted={},build={})
    archive={'reference':dict(np.load('output/reference.npz'))}
    for config,count in freeze['picks']:
        spec=tuple(config)
        if spec[0] in s.ROM:
            kind,u,v,l,bits=spec
            start=now()
            tmp=jax.block_until_ready(s.model(ops,u,v,l,C if kind=='POD' else None))
            r['build'].setdefault(kind,now()-start)
            args=a.cast(tmp,bits)
            del tmp
        else:
            args=jax.device_put(e.bundle(s.P,spec))
        for mode in ['state','common','dense']:
            for B in (1,2,8,64):
                timing(r,spec,args,count,mode,B,refs,archive)
        del args
        if s.P==3:jax.clear_caches()
    del archive['reference']
    np.savez_compressed('output/times.npz',**archive)
