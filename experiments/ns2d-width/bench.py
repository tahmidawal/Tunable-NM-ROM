"""Both timing ladders include reading the square and returning all physical fields."""
from functools import lru_cache
import time
import numpy as np
import bank,reduced
from flow import jax,j,fft,ifft,initial,spectral,strip,tau
from plan import costs,C
from trials import N,reference,refgrid,arakawa,model_record
from run import addfield,pack

clock=time.perf_counter

def burn():
    a=j.ones((1024,1024),j.float64)/1024
    start=clock()
    while clock()-start<C['burn']: jax.block_until_ready(a@a)

def scatter_strip(u,n):
    old=u.shape[-1]
    if old==n: return u
    r=min(old,n)
    x=j.arange(1-r//16,r//16)[:,None]
    y=j.arange(1-r//2,r//2)
    return j.zeros((*u.shape[:-2],n//8,n),u.dtype).at[...,x,y].set(u[...,x,y])

@lru_cache(None)
def narrow(kind,n):
    @jax.jit
    def start(u):
        x=j.rint(j.fft.fftfreq(n//8)*n)[:,None]
        y=j.rint(j.fft.fftfreq(n)*n)[None,:]
        U=change(fft(u[:,:N//8]),n)
        return (3*j.maximum(abs(x),abs(y))<n)*1j*tau*(x*U[1]-y*U[0])
    @jax.jit
    def finish(w):
        if kind=='strip':
            x=j.rint(j.fft.fftfreq(n//8)*n)[:,None]
            y=j.rint(j.fft.fftfreq(n)*n)[None,:]
            psi=1j*w/(tau*j.maximum(x*x+y*y,1))
            w=j.stack([psi*y,-psi*x],axis=1)
        else: w=w.at[...,n//16,:].set(0).at[...,n//2].set(0)
        return j.tile(ifft(change(w,N)),(1,1,8,1))
    return start,finish

@jax.jit
def direct(u,b):
    v=u.reshape(len(u),2,8,-1,u.shape[-1])
    return j.sqrt(j.sum((v-b[:,:,None])**2,axis=(1,2,3,4))/(8*j.sum(b[0]**2)))

@jax.jit
def independent(u,b):
    # Orthogonal split into periodic mean and departures, followed by Parseval.
    v=u.reshape(len(u),2,8,-1,u.shape[-1])
    bar=v.mean(axis=2)
    dev=j.mean((v-bar[:,:,None])**2,axis=(2,3,4))
    delta=fft(bar)-fft(b)
    return j.concatenate([dev[:,:,None],j.sum(abs(delta)**2,axis=-1)],axis=2)

def benchmark(rows,z,W,params,task):
    match=task=='match'
    count=C['cases' if match else 'cost_cases']
    outputs=20 if match else 5
    refs=[]
    for i,p in enumerate(params[:count]):
        ref=reference(p)[::20//outputs]
        addfield(z,f'ref/{i}',pack(ref))
        refs.append(ref.copy())
    net=dict(np.load('frozen.npz'))
    k=j.asarray(net['k'])
    ops,g={},{}
    for r in C['widths'] if match else [C['cost_width']]:
        g[r]=j.asarray(net['G'][:,:r])
        ops[r]=reduced.operators(net,r,C["rule"],full=bool(C["full"]))[0]['LSPG']
    rng=np.random.default_rng(C['timing_seed'])
    specs=costs(task)
    rng.shuffle(specs)
    order=[]
    @lru_cache(1)
    def data(n):
        return [(initial(n,p),j.asarray(refgrid(refs[i],n))) for i,p in enumerate(params[:count])]
    for kind,size,steps in specs:
        n=N if match else size
        inputs=data(n)
        if kind=='model':
            r=size if match else C['cost_width']
            run=reduced.evolve('LSPG',steps,outputs)
            decode=bank.decoder(n)
        elif kind=='PS':
            run=spectral(size,steps,n,outputs)
        else:
            start,finish=narrow(kind,size)
            run=(strip if kind=='strip' else arakawa)(size,steps)
        def query(i):
            u=inputs[i][0]
            nu=params[i,-1]
            if kind=='model':
                t=clock()
                a,c=jax.block_until_ready(bank.project(jax.device_put(u),k,g[r]))
                t1=clock()
                a,info=jax.block_until_ready(run(a,nu,ops[r],C['prod']))
                t2=clock()
                v=np.asarray(decode(a,c,k,g[r]))
                t3=clock()
                return v,(a,c,info),dict(total=t3-t,project=t1-t,evolve=t2-t1,decode=t3-t2)
            t=clock()
            u=jax.device_put(u)
            v=np.asarray(run(u,nu) if kind=='PS' else finish(run(start(u),nu)))
            return v,None,dict(total=clock()-t)
        for _ in range(2): query(0)
        print('warm',kind,size,steps,flush=True)
        for rep in range(C['reps']):
            # Timed block, followed by scoring of exactly those returned fields.
            burn()
            batch=[(int(i),query(i)) for i in rng.permutation(count)]
            for i,(v,state,t) in batch:
                key=f'cost/{kind}/{size}/{steps}/{rep}/{i}'
                order.append(key)
                b=inputs[i][1]
                u=jax.device_put(v)
                e=np.asarray(direct(u,b))
                if state is None:
                    power=np.asarray(independent(u,b))
                    addfield(z,key,power)
                    finite=np.isfinite(e).all() and np.isfinite(power).all()
                    rows[key]=dict(valid=bool(finite),mesh=n,steps=steps,seconds=t,scores=e.tolist() if finite else [])
                    if rep==0 and i<2 and size==512 and steps==(320 if match else C['cost_fixed']):
                        addfield(z,'ctrl/'+key,np.fft.rfft2(v[:,:,:n//8],norm='forward'))
                else:
                    rows[key]=model_record(W,key,*state,level='prod',mesh=n,seconds=t,scores=e.tolist())
                del u
            del batch,v
        print('timed',kind,size,steps,len(rows),flush=True)
    return dict(timing_order=order)

def change(u,n):
    from flow import contiguous
    return u if u.shape[-1]==n else contiguous(u,n,n//8)
