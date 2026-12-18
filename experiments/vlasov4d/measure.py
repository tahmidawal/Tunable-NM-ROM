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
            row['stats'][key(spec)] = [float(err),int(it)]
            d[key(spec)] = np.asarray(C)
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
    raise ValueError(panel)
