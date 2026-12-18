"""Complete host-to-host queries. Accuracy always uses the just-timed output."""
from functools import lru_cache
import time
import numpy as np
import bank, flow, reduced
from flow import jax,j,initial,spectral,fft,ifft,resize
from plan import C,costs

N = C['ref_grid']
clock = time.perf_counter


@lru_cache(None)
def fd_call(n,steps):
    solver = flow.finite_difference(n,steps,C['train_outputs'])
    @jax.jit
    def run(u,nu):
        dx,dy,_,_ = flow.geometry(n)
        F = resize(fft(u),n)
        w = ifft(dx*F[1]-dy*F[0])
        v,it,res = solver(w,nu)
        return ifft(resize(fft(v),N)),it,res
    return run


@jax.jit
def packed(v,b):
    """Physical score on large output, independent spectral audit on the compact grid."""
    n = v.shape[-1]
    ref = ifft(resize(fft(b),n))
    e2 = j.sum((v-ref)**2)/n**2
    # Remove a central block exactly, sum the discarded energy directly.
    f = fft(v)
    ids = j.arange(1-N//2,N//2)
    lo = ifft(resize(f,N))
    high = f.at[...,ids[:,None],ids[None,:]].set(0)
    return lo,j.sum(abs(high)**2),e2


def record_scale(rec,key,i,v,b,st,t):
    norm = np.sum(b[0]**2)/N**2
    block = [jax.device_get(packed(frame,truth)) for frame,truth in zip(v,b)]
    low,tail,err = map(np.asarray,zip(*block))
    rec.add(key,i,low,b,st,seconds=t,side=v.shape[-1],tail=(tail/norm).tolist())
    rec.rows[f'{key}/{i}']['scores'] = np.sqrt(err/norm).tolist()


def benchmark(rec,params,task):
    from run import burn
    match = task=='match'
    reps = C['match_reps'] if match else C['reps']
    frames = C['train_outputs'] if match else C['outputs']
    params = params if match else params[:C['cost_cases']]
    refs = [np.asarray(spectral(N,C['reference'],outputs=frames)(initial(N,p)[0],p[-1])) for p in params]
    net = dict(np.load('frozen.npz'))
    k = j.asarray(net['k'])
    ops,g = {},{}
    for r in C['widths'] if match else [C['cost_width']]:
        G = net['G'][:,:r]
        assert reduced.rules(G)[0]>r+2
        ops[r] = reduced.operators(G,net['k'],C['rule'])
        g[r] = j.asarray(G)
    dec = {n:bank.decode_fn(n) for n in [N]+([] if match else C['scale'])}
    rng = np.random.default_rng(C['timing_seed'])
    specs = costs(task)
    rng.shuffle(specs)
    order = []
    @lru_cache(2)
    def inputs(n):
        return [initial(n,p)[0] for p in params]
    for kind,size,steps in specs:
        n = N if match else size
        U = inputs(n)
        if kind=='model':
            r = size if match else C['cost_width']
            fn = reduced.evolve('LSPG',steps,frames)
        elif kind=='PS':
            fn = spectral(size,steps,n,frames)
        else:
            fn = fd_call(size,steps)
        def query(i):
            u,nu = U[i],params[i,-1]
            if kind=='model':
                t = clock()
                a,c = jax.block_until_ready(bank.project(jax.device_put(u),k,g[r]))
                t1 = clock()
                st = jax.block_until_ready(fn(a,c,nu,ops[r],C['prod']))
                t2 = clock()
                v = np.asarray(dec[n](st[0],st[1],k,g[r]))
                t3 = clock()
                return v,st,dict(total=t3-t,project=t1-t,evolve=t2-t1,decode=t3-t2),{}
            t = clock()
            result = fn(jax.device_put(u),nu)
            if kind=='PS':
                v = np.asarray(result)
                return v,None,dict(total=clock()-t),{}
            v,it,res = result
            v = np.asarray(v)
            total = clock()-t
            return v,None,dict(total=total),dict(max_res=float(j.max(res)),iters=int(j.sum(it)))
        for _ in range(2 if match else 1):
            query(0)
        print('compiled',kind,size,steps,flush=True)
        for rep in range(reps):
            key = f'cost/{kind}/{size}/{steps}/{rep}'
            ids = rng.permutation(len(params))
            # One candidate and repetition is one block. Keep scoring out of the block.
            burn()
            batch = [(i,query(i)) for i in ids]
            for i,(v,st,t,extra) in batch:
                label = f'{key}/{i}'
                order.append(label)
                if match:
                    if not np.isfinite(v).all() or np.max(abs(v))>1e140:
                        assert kind=='PS'
                        rec.rows[label] = dict(valid=False,nonfinite=True,seconds=t,mesh=N,
                                               scores=[],ref=rec.field(refs[i]),field=rec.field(v))
                        continue
                    rec.add(key,i,v,refs[i],st,seconds=t,**extra)
                    if kind=='FD':
                        rec.rows[label]['valid'] = extra['max_res']<=C['newton']
                elif size>N:
                    record_scale(rec,key,i,v,refs[i],st,t)
                else:
                    rec.add(key,i,v,refs[i],st,seconds=t)
            del batch,v
        print('completed',kind,size,steps,len(order),flush=True)
    return dict(timing_order=order)

if __name__=='__main__':
    from audit import errors
    assert jax.default_backend()=='gpu'
    u = initial(32,flow.draw(23,1)[0])[0]
    v = spectral(24,20,N,20)(u,.005)
    assert v.shape==(21,2,N,N)
    w,it,res = fd_call(16,20)(u,.005)
    assert w.shape==v.shape and float(res.max())<=C['newton']
    rng = np.random.default_rng(25)
    f = rng.normal(size=(2,160,160))
    lo,tail,physical = packed(f,v[1])
    gap = abs(float(j.sum((lo-v[1])**2)/N**2+tail-physical))
    print('large-grid Parseval',gap,'FD residual',float(res.max()))
    assert gap<1e-12
