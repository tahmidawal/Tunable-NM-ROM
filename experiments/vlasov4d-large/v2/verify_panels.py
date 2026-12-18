"""Independent CPU replay using NumPy, SciPy and immutable evidence only."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import expit
from scipy.signal import resample
from audit import Gate, verify, sha, rescore, CHECK

WEIGHTS = Path('runs/v2t/output/weights.npz')


def write(tag, obj):
    CHECK.mkdir(exist_ok=True)
    path = CHECK/(tag+'.json')
    path.write_text(json.dumps(obj, indent=1, allow_nan=False, default=lambda a: a.tolist())+'\n')


def population(seed, n):
    return np.random.default_rng(seed).uniform([.030,.49],[.034,.51], (n, 2))


def network(w,t,n):
    angles = np.outer(2*np.pi*np.arange(n)/n,np.arange(1,n//2+1))
    z = np.column_stack([np.cos(angles),np.sin(angles[:,:-1])])
    for i in range(3):
        z = z@w[t+'w'+str(i)]+w[t+'b'+str(i)]
        if i<2:
            z *= expit(z)
    return z


def factors(w,n,m):
    # Resampling down directly applies a low-pass filter. Evaluate the entire
    # trigonometric interpolant on a common refinement and sample the requested nodes.
    def cardinal(z,size):
        length = np.lcm(len(z),size)
        return resample(z,length,axis=0)[::length//size]
    U = cardinal(network(w,'x',112),n)
    V = cardinal(network(w,'v',128),m)
    X = np.einsum('ia,jb,abd->ijd',U,U,w['spatial'],optimize=True)
    return X.reshape(n*n,-1),V


def training():
    out,r,job = verify('v2t')
    assert r['train'] == population(2026121851,8).tolist()
    assert r['mesh'] == [112,128] and r['width'] == 24 and r['train_frames'] == 9
    assert r['iterations'] == 4000 and r['architecture'] == [[111,192,192,48],[127,192,192,32]]
    w = dict(np.load(WEIGHTS))
    assert all(np.isfinite(v).all() for v in w.values())
    gate = Gate()
    X,V = factors(w,112,128)
    gate.compare(X.T@X/len(X),np.eye(96))
    gate.compare(V.T@V/len(V),np.eye(32))
    for tag in ['x','v']:
        gate.compare(w[tag+'loss'][[0,-1]],r['objectives'][tag])
    C = np.load(out/'codes.npz')['C']
    basis = w['core'].reshape(24,-1)
    gate.compare(basis@basis.T,np.eye(24))
    gate.compare(C.T@C,np.diag(w['spectrum'][:24]**2))
    codes = C.reshape(8,9,24)
    for i in range(8):
        data = np.load(out/f'target{i}.npz')['data']
        gate.compare(data@basis.T,codes[i])
        residual = np.maximum(0,1-np.sum(data*data,axis=1))
        gate.compare(residual,np.array(r['outside'][i*9:i*9+9])**2)
        for tag,c in [('real',codes[i]),('swap',codes[(i+1)%8]),('shift',np.roll(codes[i],1,0))]:
            e = np.linalg.norm(c@basis-data,axis=1)
            gate.compare(e,r['readout'][i*9:i*9+9],tag)
            gate.compare(np.hypot(e,np.sqrt(residual)),r['relative'][i*9:i*9+9],tag)
    rep = dict(job=job,sha=sha(WEIGHTS),objectives=r['objectives'],checks=gate.finish(),
               max_readout=max(r['readout']),max_error=max(r['relative']))
    write('train',rep)
    print(rep)


if __name__ == '__main__' and sys.argv[1]=='train':
    training()


def fit(signal,a):
    t = np.arange(1,9)*.3/8
    return float(np.polyfit(t,np.log(abs(signal/a)),1)[0])


def norm(x):
    return np.linalg.norm(x.reshape(len(x),-1),axis=1)


def test_rule(out,r,w):
    with np.load(out/'tests.npz') as tests:
        for rank in r['width']:
            power = w['core'][:rank].reshape(rank,-1)**2
            idx = tests[str(rank)]
            order = np.argsort(-power.sum(0),kind='stable')
            assert np.array_equal(idx,order[:len(idx)])
            assert len(idx)%4==0 and len(idx)>=4*rank
            seen = power[:,idx].sum(1).min()
            assert seen>=.98 and (len(idx)==4*rank or power[:,idx[:-4]].sum(1).min()<.98)
            for b in ([192,240] if rank==16 and r['panel'] in ('match','a3') else [192]):
                state = r['settings'][f'{rank}_{b}']
                assert state['M']==len(idx) and state['m']==b**4 and abs(state['seen']-seen)<1e-9


def check_moments(gate, data, key, m):
    stats = data[key+'_stats']
    rows = data[key+'_rows']
    v = np.linspace(-6, 6, m, endpoint=False)
    kin = 72*((rows[:, 0]+rows[:, 1])@v**2)/m
    electric = .5*data[key+'_ef'].sum(1)
    other = np.stack([2*data[key+'_mode'], 144*rows[:, 0].mean(1), kin+electric,
                      12*np.sqrt(rows[:, 2].mean(1)), electric], 1)
    gate.compare(other, stats)
    return stats


def reference_rows():
    records = []
    for i in range(6):
        out, result, job = verify(f'v2r{i}')
        row = result['rows'][0]
        assert row['case'] == i
        stats = np.array(row['stats'])
        rate = fit(stats[1:, 0], row['params'][0])
        samples = np.load(out/f'case{i}.npz')['sample']
        records.append(dict(sample=samples, rate=rate, init=stats[0, 1:4], row=row))
    return records


def verify_menu(scale,extension=False):
    if scale:
        return [(method,x,v,s) for x,v in [(96,120),(100,120),(108,128),(120,128),(128,144)]
                for method,s in [('real',16),('w16',48)]]
    rows = []
    def add(method,grids,steps):
        rows.extend((method,n,m,s) for n,m in grids for s in steps)
    ref = [(112,128)]
    add('fft',[(40,96),(48,80),(48,96),(64,64),(64,96),(80,112),(96,120),(112,120)],[48])
    add('fft',[(80,112),(96,120),(96,128)]+ref,[8,16])
    add('fft',ref,[32,48])
    add('real',[(64,128),(72,128),(80,120),(80,128),(96,120),(96,128)]+ref,[8])
    add('real',[(80,128),(96,128)]+ref,[16,32])
    add('real',ref,[48])
    add('fd',[(96,120)]+ref,[16])
    for arm in ['linear','fourth']:
        add(arm,ref,[8,16,32,48])
    for w in [8,12,16,24]:
        add('w'+str(w),ref,[48])
    if extension:
        add('delta',[(64,128),(72,128),(76,128),(78,128),(80,128),(84,128),(96,128)]+ref,[8])
        add('delta',[(x,v) for x in [72,76,78,80,84,96] for v in [112,120]],[8])
        add('delta',[(80,v) for v in [80,88,96,100,104,108,116,124]],[8])
        add('delta',[(80,128),(96,128)]+ref,[16,32])
        add('delta',ref,[48])
    return rows


def replay(gate,truth,axes,w,C,other,samples,expected,width):
    X,V = axes
    n,m = int(np.sqrt(len(X))),len(V)
    if width:
        R,T = truth['R'],truth['T']
        core = w['core'][:width].reshape(width,-1)
        def coords(c):
            raw = (c@core).reshape(len(c),96,32,32)
            return np.einsum('ij,tjkl->tikl',R,T@(raw@T.T),optimize=True)
        def distance(h):
            return np.hypot(truth['orth'],n*m*norm(h-truth['proj']))/truth['amp']
        space = X.reshape(n,n,-1)[:2,:2]
        raw = (C@core).reshape(len(C),96,32,32)
        values = V[::9]@(raw@V[::9].T)
    else:
        def coords(c):
            A,B = c[:,0],c[:,1]
            proj = np.stack((A,A.transpose(0,2,1),B,B.transpose(0,2,1)),axis=1)
            return np.concatenate([proj.real,-proj.imag],axis=1).reshape(len(c),8,-1)/np.sqrt(2)
        def distance(h):
            return np.hypot(truth['rem'],n*norm(h-truth['lin']))/truth['amp']
        z = np.arange(2)*2*np.pi/n
        phases = np.stack([x*z[:,None]+y*z for x,y in [(12,1),(1,12),(13,-2),(-2,13)]],-1)
        space = np.concatenate([np.cos(phases),np.sin(phases)],-1)*np.sqrt(2)
        values = coords(C).reshape(len(C),8,m,m)[:,:,::9,::9]
    v = np.linspace(-6,6,m,endpoint=False)[::9]
    h = sum(np.exp(-.5*((v-u)/.128)**2) for u in [-3,3])/(2*.128*np.sqrt(2*np.pi))
    sample = np.einsum('ijd,tduv->tijuv',space,values)+np.outer(h,h)
    gate.compare(sample,samples)
    pred = coords(C)
    gate.compare(distance(pred),expected)
    gate.compare(distance(coords(other)),expected,'swap')
    gate.compare(distance(np.roll(pred,1,axis=0)),expected,'shift')
    return pred


def panels(attempt):
    out,r,job = verify(attempt)
    scale = r['panel']=='scale'
    assert r['panel'] in ('scale','match','a3')
    count = 3 if scale else 6
    assert len(r['rows'])==count and r['reps']==3 and r['rule']==192 and r['finer']==240
    assert r['requested']==(2 if scale else 8)
    assert r['weight_sha']==sha(WEIGHTS)==sha(out.parent/'weights.npz')
    assert r['weight_sha']==json.loads((CHECK/'train.json').read_text())['sha']
    w = dict(np.load(WEIGHTS))
    test_rule(out,r,w)
    refs = reference_rows()
    params = population(2026121852,6)
    assert len(np.unique(np.vstack([params,population(2026121850,2),population(2026121851,8)]).round(12),axis=0))==16
    expected_menu = verify_menu(scale,r['panel']=='a3')
    assert sorted(map(tuple,r['menu']))==sorted(expected_menu)
    labels = ['_'.join(map(str,spec)) for spec in expected_menu]
    assert len(set(labels))==len(labels)
    gate = Gate()
    physics,gaps = [],[]
    for i,row in enumerate(r['rows']):
        assert i==row['case'] and row['params']==params[i].tolist()==refs[i]['row']['params']
        assert set(row['results'])==set(labels)
        physics.append({})
    sizes = sorted(set((s[1],s[2]) for s in expected_menu)) if scale else [(112,128)]
    for n,m in sizes:
        X,V = factors(w,n,m)
        for i,row in enumerate(r['rows']):
            a,k = params[i]
            nxt = (i+1)%count
            truth = dict(np.load(out/f'c{i}x{n}.npz'))
            assert truth['params'].tolist()==row['params']
            R,T = truth['R'],truth['T']
            gate.compare(X.T@X/len(X),R.T@R)
            gate.compare(V.T@V/m,T.T@T)
            gate.compare(np.hypot(n*m*norm(truth['proj']),truth['orth']),truth['amp'])
            if not scale:
                gate.compare(np.hypot(n*norm(truth['lin']),truth['rem']),truth['amp'])
                gate.compare(truth['sample'][:,0,0,::2,::2],refs[i]['sample'][:,0,0,::3,::3])
                fine = dict(np.load(out/f'fine{i}.npz'))
                other = np.load(out/f'fine{nxt}.npz')['C']
                assert row['fine']['solver'][0]<=1e-10
                alt = replay(gate,truth,(X,V),w,fine['C'],other,fine['sample'],row['fine']['scores'],16)
            for key,spec in zip(labels,expected_menu):
                arm,x,v,s = spec
                if scale and (x,v)!=(n,m):
                    continue
                result = row['results'][key]
                times = np.array(result['times'])
                assert times.shape==(3,4) and np.isfinite(times).all() and (times>=0).all()
                assert (times[:,:3]>0).all()
                if arm.startswith('w') or arm=='delta' or (x,v)!=(n,m):
                    assert (times[:,3]>0).all()
                gate.compare(times[:,0],times[:,1:].sum(1))
                expected = np.array(result['scores'])
                assert expected.shape==(3,r['requested'])
                data = dict(np.load(out/f'c{i}_{key}.npz'))
                scores = rescore(data[key+'_blocks'])
                gate.compare(np.tile(scores,(3,1)),expected)
                stats = check_moments(gate,data,key,m)
                if not scale:
                    rate = fit(stats[:,0],a)
                    drift = abs(stats[:,1:4]/refs[i]['init']-1).max(0)
                    err = abs(rate-refs[i]['rate'])
                    physics[i][key] = dict(rate=rate,drift=drift,discrepancy=err,
                        flag=bool(rate>=0 or err>.02 or max(drift)>1e-4))
                with np.load(out/f'c{nxt}_{key}.npz') as d2:
                    if arm in ('fft','fd','real','delta'):
                        compare = np.stack([expected[0],stats[:,0]])
                        gate.compare(np.stack([rescore(d2[key+'_blocks']),d2[key+'_stats'][:,0]]),compare,'swap')
                        gate.compare(np.roll(np.stack([scores,stats[:,0]]),1,1),compare,'shift')
                        continue
                    width = int(arm[1:]) if arm.startswith('w') else None
                    if width:
                        assert max(np.array(result['solver'])[:,0])<=r['tolerance']==1e-10
                    stride = 4 if scale else 1
                    C = data[key+'_C'][stride-1::stride]
                    other = d2[key+'_C'][stride-1::stride]
                h = replay(gate,truth,(X,V),w,C,other,data[key+'_sample'],expected[0],width)
                if not scale and width==16:
                    gaps.append(max(n*m*norm(h-alt)/truth['amp']))
    rep = dict(job=job,checks=gate.finish(),rates=[r['rate'] for r in refs],physics=physics,gaps=gaps)
    write(r['panel'],rep)
    print(job,rep['checks'])


if __name__=='__main__' and sys.argv[1]!='train':
    panels(sys.argv[1])
