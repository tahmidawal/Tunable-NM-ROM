"""V2 panel execution and archived independent scoring inputs."""
import numpy as np
import physics as p
import neural as net
import bank
import jax
import jax.numpy as j


def key(t):
    return '_'.join(map(str,t))


def plans():
    return ([(w,96,s,l) for w in p.WIDTHS for s in p.STEPS for l in range(2)]
            +[(40,b,512,1) for b in p.RULES[:-1]]+[(0,36,2048,1)])


def setup(r,weights,kind,settings):
    operators = {}
    selections = {}
    r['settings'] = {}
    for w,b in sorted(settings):
        if w:
            if w not in selections:
                selections[w] = net.select(weights,w)
            ops,meta = net.operators(weights,kind,w,b,selections[w])
        else:
            ops,meta = net.baseline(weights)
        print('operators',w,b,meta['M'],meta.get('seen'),meta.get('condition'),flush=True)
        operators[w,b] = jax.device_put(ops)
        r['settings'][key((w,b))] = meta
    np.savez_compressed(p.OUT/'tests.npz',**{str(w):s[0] for w,s in selections.items()})
    return operators


@jax.jit
def compress(f,X,e):
    # Native scoring can be repeated independently with full precision.
    y = f.reshape(len(f),len(X),-1)
    proj = X.T@y/len(X)
    remainder = p.norms(y-X@proj)
    return proj,remainder,p.norms(f-e),p.norms(f)


def store_ref(d,truth,kind,n):
    f = truth[:,::64//n,::64//n,::64//n,::64//n]
    values = compress(f,bank.space(n)[0],p.eq(kind,n))
    for name,v in zip(('proj','rem','amp','norm'),values):
        d[name+str(n)] = np.asarray(v)


@jax.jit
def dense_score(data,C,ref,e):
    def score(w,y):
        u = net.decode(data,w).reshape(y.shape)
        d = j.linalg.norm(u-y)
        return j.stack([d/j.linalg.norm(y-e),d/j.linalg.norm(y)])
    return jax.lax.map(lambda x:score(*x),(C,ref))


def learn(r,kind):
    weights = net.train(kind)
    np.savez_compressed(p.OUT/'weights.npz',**weights)
    r.update(training=[16,64,512,33],loss=[float(weights[x][i]) for x in ['loss','refine'] for i in [0,-1]])
    print('trunk / joint losses',r['loss'],flush=True)
    operators = setup(r,weights,kind,set(spec[:2] for spec in plans()))
    tables = {(w,n):net.decode_data(weights,kind,n,w) for w in (0,)+p.WIDTHS
              for n in ([16,32,64] if w==40 else [64])}
    for i,(a,k) in enumerate(r['test']):
        truth = p.solve(kind,64,64,a,k,1024)
        row,d = dict(case=i,scores={},stats={},mesh={}),dict(params=[a,k])
        for n in (16,32,64):
            store_ref(d,truth,kind,n)
        for spec in plans():
            w,b,s,l = spec
            C,err,it = net.evolve(operators[w,b],a,k,s,p.TOLS[l])
            d[key(spec)] = np.asarray(C)
            valid = np.isfinite(d[key(spec)]).all() and float(err)<=p.TOLS[l]
            row["stats"][key(spec)] = [float(err) if np.isfinite(float(err)) else None,int(it)]
            if not valid or np.max(abs(d[key(spec)]))>1e140:
                row["scores"][key(spec)] = None
                print("invalid",i,key(spec),flush=True)
                continue
            row['scores'][key(spec)] = np.asarray(dense_score(tables[w,64],C,truth,p.eq(kind,64)))
        for n in (16,32,64):
            h = 64//n
            row['mesh'][str(n)] = np.asarray(dense_score(tables[40,n],d['40_96_2048_1'],
                                               truth[:,::h,::h,::h,::h],p.eq(kind,n)))
        np.savez_compressed(p.OUT/f'case{i}.npz',**d)
        r['rows'].append(row)
        print('learn case',i,[max(row['scores'][f'{w}_96_2048_1'][:,0]) for w in p.WIDTHS],
              row['mesh']['64'][:,0],flush=True)


def run(r,panel,kind):
    if panel=='learn':
        return learn(r,kind)
    if panel=="extra":
        return extra(r,kind)
    if panel in ('scale','match','challenge'):
        return benchmark(r,kind,panel=='scale')
    raise ValueError(panel)


import time
import hashlib
from pathlib import Path


def interpolation(n):
    delta = 2*np.pi*(np.arange(64)[:,None]/64-np.arange(n)/n)
    return j.asarray((1+2*sum(np.cos(i*delta) for i in range(1,n//2))+np.cos(n//2*delta))/n)


@jax.jit
def prolong(u,A,B):
    for P in (A,A,B,B):
        u = (j.tensordot(u,P,axes=(0,1)) if len(P)!=P.shape[1] else j.moveaxis(u,0,-1))
    return u


def burn():
    x = j.ones((1536,1536),j.float64)
    (x@x).block_until_ready()
    end = time.perf_counter()+.12
    while time.perf_counter()<end:
        (x@x).block_until_ready()


def timed(fn):
    fn()
    burn()
    return [fn() for _ in range(3)]


def menu(scale,challenge=False):
    if challenge:
        solvers={(arm,*spec) for arm,specs in [
            ('fft',[(12,48,32),(12,48,64),(16,64,64),(8,32,64),(12,48,256)]),
            ('fd',[(12,48,32),(16,16,32),(8,32,32)])] for spec in specs}
        solvers.update(('fft',n,m,s) for n in (4,6,8) for m in (40,48)
                       for s in (32,48,64,68,72,80,128,144,152,160,168,176,192,224,232,240,256))
        return sorted(solvers)+[('w'+str(w),64,64,256) for w in (0,)+p.WIDTHS]
    if scale:
        return [(name,n,n,64) for n in (32,48,64,80,96,112,128) for name in ('fft','fd','w40')]
    grids = [(n,n) for n in (16,24,32,40,48,64)]+[(8,32),(12,48),(16,64)]
    return ([(solver,n,m,s) for n,m in grids for s in (32,64,128,256) for solver in ('fft','fd')]
            +[('w'+str(w),64,64,256) for w in (0,)+p.WIDTHS]
            +[('w40',64,64,s) for s in (64,128)])


def benchmark(r,kind,scale):
    weights = dict(np.load('weights.npz'))
    settings = {(40,96)} if scale else {(0,36)}|{(w,96) for w in p.WIDTHS}
    ops = setup(r,weights,kind,settings)
    r.update(reps=3,weight_sha=hashlib.sha256(Path('weights.npz').read_bytes()).hexdigest(),
             menu=menu(scale,r['panel'].startswith('challenge')),output='native' if scale else 64)
    for i,(a,k) in enumerate(r['test'][:1 if scale else 6]):
        row,d = dict(case=i,times={},scores={},stats={}),dict(params=[a,k])
        truth = p.solve(kind,64,64,a,k,1024,frames=1)
        ref = p.restrict(truth) if scale else truth
        e = p.eq(kind,16 if scale else 64)
        if scale:
            d['ref'] = np.asarray(ref)
        else:
            store_ref(d,truth,kind,64)
            cpu = np.asarray(ref[0])
        a,k = jax.device_put((a,k))
        for name,n,m,s in r['menu']:
            label = key((name,n,m,s))
            isnet = name.startswith('w')
            if isnet:
                w = int(name[1:])
                tables = net.decode_data(weights,kind,n,w)
                blocks = ops[w,96 if w else 36]
            else:
                A,B = interpolation(n),interpolation(m)
            side = n if scale else 64

            def invoke():
                t0 = time.perf_counter()
                if isnet:
                    W,err,it = jax.block_until_ready(net.evolve(blocks,a,k,s,p.TOLS[0]))
                    t1 = time.perf_counter()
                    y = net.decode(tables,W[-1]).block_until_ready()
                    t2 = time.perf_counter()
                    elapsed = [t2-t0,t1-t0,t2-t1]
                    coef = np.asarray(W)
                    stats = [float(err),int(it)]
                else:
                    field = p.solve(kind,n,m,a,k,s,name=='fd',frames=1)[0]
                    y = (field if scale or n==m==64 else prolong(field,A,B)).block_until_ready()
                    elapsed = [time.perf_counter()-t0]
                    coef,stats = None,None
                y = y.reshape((1,)+(side,)*4)
                if scale:
                    y = p.restrict(y)
                return elapsed,y,coef,stats,np.asarray(p.metrics(y,ref,e))[0]

            reps = timed(invoke)
            row['times'][label] = [v[0] for v in reps]
            row['scores'][label] = [v[4] for v in reps]
            # Deterministic repetitions are required, otherwise retain no fit.
            assert all(bool(j.array_equal(v[1],reps[0][1])) for v in reps[1:])
            if isnet:
                d[label] = np.stack([v[2] for v in reps])
                row['stats'][label] = [v[3] for v in reps]
            elif scale:
                d[label] = np.asarray(reps[0][1])
            else:
                # Independent host reduction of the actual dense timed output,
                # preserving squared differences by spatial row.
                diff = np.asarray(reps[0][1][0])-cpu
                d[label] = np.einsum('ijkl,ijkl->i',diff,diff)
                del diff
            del reps
            if scale or s==256:
                print('timed',i,label,np.median(row['times'][label],0),row['scores'][label][0],flush=True)
        np.savez_compressed(p.OUT/f'case{i}.npz',**d)
        r['rows'].append(row)


if __name__=='__main__':
    from scipy.signal import resample
    x = np.arange(8,dtype=float)
    np.testing.assert_allclose(interpolation(8)@x,resample(x,64),atol=1e-13)
    a = j.eye(4)
    u = j.ones((4,)*4)
    assert bool(j.all(prolong(u,a,a)==u))
    assert len(menu(False,True))==116
    for side in [4,6,8,40,48]:
        v=np.arange(side,dtype=float)
        np.testing.assert_allclose(interpolation(side)@v,resample(v,64),atol=1e-11)
    print('timing inventories',len(menu(True)),len(menu(False)),len(menu(False,True)))


def extra(r,kind):
    weights = dict(np.load('weights.npz'))
    specs = [(w,96,s,l) for w in p.WIDTHS for s,l in [(8192,1),(16384,1),(16384,0)]]
    specs += [(40,b,512,1) for b in [96,128,160,192,224]]
    r.update(weight_sha=hashlib.sha256(Path('weights.npz').read_bytes()).hexdigest(),
             extra_steps=[8192,16384],extra_rules=[96,128,160,192,224])
    tables = {w:net.decode_data(weights,kind,64,w) for w in p.WIDTHS}
    operators = setup(r,weights,kind,set(spec[:2] for spec in specs))
    for i,(a,k) in enumerate(r['test']):
        truth = p.solve(kind,64,64,a,k,1024)
        row,d = dict(case=i,scores={},stats={}),dict(params=[a,k])
        store_ref(d,truth,kind,64)
        for spec in specs:
            w,b,s,l = spec
            C,err,it = net.evolve(operators[w,b],a,k,s,p.TOLS[l])
            assert float(err)<=p.TOLS[l]
            row['stats'][key(spec)] = [float(err),int(it)]
            d[key(spec)] = np.asarray(C)
            row['scores'][key(spec)] = np.asarray(dense_score(tables[w],C,truth,p.eq(kind,64)))
        np.savez_compressed(p.OUT/f'case{i}.npz',**d)
        r['rows'].append(row)
        print('extended',i,flush=True)
