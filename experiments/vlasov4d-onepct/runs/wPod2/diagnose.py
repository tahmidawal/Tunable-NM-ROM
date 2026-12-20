"""Replay cost-split and vary one factor at a time on its four open cases."""
import numpy as np
import jax
import jax.numpy as j
import physics as p
import neural
import bank
from cold import cardinal

# label, time steps, width, rule, native velocity side, interpolation
MENU = [('original',64,40,96,64,False), ('direct128',128,40,96,64,False),
        ('direct256',256,40,96,64,False), ('direct512',512,40,96,64,False),
        ('interp64',64,40,96,64,True), ('deploy',512,40,96,64,True),
        ('width16',512,16,96,64,True), ('width32',512,32,96,64,True),
        ('rule64',512,40,64,64,True), ('rule128',512,40,128,64,True),
        ('train96',512,40,96,96,True)]


def trunk(w, n):
    layers = [(w[f'w{i}'],w[f'b{i}']) for i in range(3)]
    return neural.mlp(layers, neural.features(j.arange(n)*12/n-6))


def tables(w, kind, n, r, interp):
    m = int(w.get('native',64))
    z = trunk(w,m if interp else n)
    P = j.asarray(cardinal(m,n)[0]) if interp else j.eye(n)
    X = j.asarray(bank.space(n)[0])
    return X,P,z,j.asarray(w['core'][:r]*m),p.eq(kind,n).ravel()


@jax.jit
def decode(data,C):
    X,P,z,core,F = data
    V = P@z
    def one(c):
        modes = V@j.tensordot(c,core,axes=1)@V.T
        return X@modes.reshape(13,-1)+F
    return jax.lax.map(one,C)


@jax.jit
def block(y,z,e):
    d = y-z
    return j.linalg.norm(d)/j.linalg.norm(z-e),j.stack([j.sum(t*t,axis=1) for t in (d,z-e)])


@jax.jit
def projected(truth,X,F):
    g = truth.reshape(len(X),-1)-F
    proj = X.T@g/len(X)
    return proj,j.linalg.norm(g-X@proj),j.linalg.norm(g)


def resample_perturb(y,kind,n):
    from beams import prolong
    nx,nv = y.shape[0],y.shape[-1]
    return prolong(y-p.eq(kind,nv),cardinal(nx,n)[0],cardinal(nv,n)[0])+p.eq(kind,n)


def run(r,w):
    kind = r['panel'][-1]
    ps = p.cases(kind,True)[:4]
    r.update(family=kind,params=ps,train=p.cases(kind,False),menu=MENU,mesh=144,
             seeds=dict(train=p.KINDS[kind][3],net=20261218,test=p.KINDS[kind][3]+1),
             reference=[64,64,1024],frames=[4,8,12,16],sample=[16,8,16],operators={})
    hi = neural.train(kind,m=96)
    np.savez_compressed(p.OUT/'train96.npz',**hi)
    ops = {}
    for _,s,width,b,m,interp in MENU:
        key = (width,b,m)
        if key in ops: continue
        W = hi if m==96 else w
        system,meta = neural.operators(W,kind,width,b,neural.select(W,width))
        r['operators'][str(key)] = meta
        ops[key] = jax.device_put(system)
        print(key,meta,flush=True)
    n = r['mesh']
    X = j.asarray(bank.space(n)[0])
    F = p.eq(kind,n).ravel()
    for i,(a,k) in enumerate(ps):
        ref = p.solve(kind,64,64,a,k,1024)
        low = p.restrict(ref[1::2])
        d = dict(sample_ref=np.asarray(low),params=[a,k])
        row = dict(case=i,scores={})
        # Keep compact reference projections for full trajectory replay.
        evidence = [jax.device_get(projected(resample_perturb(y,kind,n),X,F)) for y in ref]
        d['proj'],d['orth'],d['amp'] = map(np.stack,zip(*evidence))
        states = {}
        for name,s,width,b,m,interp in MENU:
            C,err,it = neural.evolve(ops[width,b,m],a,k,s,1e-10)
            assert np.isfinite(C).all() and float(err)<=1e-10
            states[name] = (tables(hi if m==96 else w,kind,n,width,interp),C)
            d[name+'_C'] = np.asarray(C)
            row['scores'][name] = dict(full=[],sample=[],residual=float(err),iterations=int(it))
        for ti,y in enumerate(ref):
            z = resample_perturb(y,kind,n).reshape(n*n,-1)
            for name,(tab,C) in states.items():
                pred = decode(tab,C[ti:ti+1])[0]
                value,sums = jax.device_get(block(pred,z,F))
                row['scores'][name]['full'].append(value)
                d.setdefault(name+'_blocks',[]).append(sums.reshape(2,n,n).sum(-1))
                if ti%2:
                    sample = pred.reshape((n,)*4)[::9,::9,::9,::9]
                    rel = j.linalg.norm(sample-low[ti//2])/j.linalg.norm(low[ti//2]-p.eq(kind,16))
                    row['scores'][name]['sample'].append(float(rel))
                    if name=='original':
                        d.setdefault('original_sample',[]).append(np.asarray(sample))
                del pred
            del z
        np.savez_compressed(p.OUT/f'case{i}.npz',**d)
        r['rows'].append(row)
        print(i,{name:float(max(row['scores'][name]['full'])) for name in states},flush=True)
