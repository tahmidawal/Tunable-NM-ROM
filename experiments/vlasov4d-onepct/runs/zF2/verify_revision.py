"""Raw field replay without archived projections and separate space/time checks."""
import numpy as np
from audit import background
from verify_model import factors,block_score


def check_raw(c,other,d,tag,kind,n,w,cell,gate):
    truth=c['truth']
    F=background(kind,8)
    f=d['raw']
    if tag.startswith('Bank'):
        X,V=factors(kind,w,n)
        X=X.reshape(n,n,-1)[::n//4,::n//4]
        V=V[::n//8]
        A=np.tensordot(d['C'],w['core'][:d['C'].shape[1]],axes=1)*(1 if kind=='N' else 64)
        f=np.einsum('abx,txij->tabij',X,V@A@V.T,optimize=True)+F
        gate.compare(f,d['raw'])
    def norm(x): return np.linalg.norm(x.reshape(len(x),-1),axis=1)
    for y,mode in [(truth,'real'),(other['truth'],'swap'),(np.roll(truth,1,0),'shift')]:
        gate.compare(norm(f-y)/norm(y-F),cell['sample_score'],mode)


def fields(out,r,gate):
    ds=[dict(np.load(out/f'case{i}.npz')) for i in range(2)]
    summary={}
    for arm in ('Real','FD8'):
        space=[]
        time=[]
        for i,d in enumerate(ds):
            phase=r['phases'][i]
            row=r['rows'][i][arm]
            spatial=[]
            for n in r['mesh']:
                z=np.arange(n)*2*np.pi/n
                a,b=np.meshgrid(z+2*np.pi*r['cfl'],z-2*np.pi*r['cfl'],indexing='ij')
                exact=np.cos(2*a-b+phase)+.35*np.sin(a+3*b-phase)
                y=d[arm+str(n)]
                gate.compare(y.mean(),exact.mean())
                spatial.append(np.linalg.norm(y-exact)/np.linalg.norm(exact))
            gate.compare(spatial,row['space'])
            space.append(spatial)
            temporal=[]
            for t in r['steps']:
                temporal.append(block_score(d[f'{arm}b{t}']))
                y=d[f'{arm}t{t}']
                z=d[arm+'ref']
                def error(q):
                    return np.linalg.norm((y-q).reshape(len(y),-1),axis=1)
                gate.compare(error(ds[1-i][arm+'ref']),error(z),'swap')
                gate.compare(error(np.roll(z,1,0)),error(z),'shift')
            gate.compare(temporal,row['time'])
            time.append(np.max(temporal,1)[:,0])
        e,h=map(lambda z:np.median(z,0),(space,time))
        slopes=lambda z:np.log2(z[:-1]/z[1:])
        sx,st=slopes(e),slopes(h)
        ok=7<=sx[e[1:]>1e-12][-1]<=9 and 1.7<=st[-1]<=2.3
        summary[arm]=dict(space=e,time=h,spatial=sx,temporal=st,qualified=bool(ok))
        print(arm,summary[arm])
    return summary


def rejects(out,r,n,cases,menu,gate):
    failed=r['screen'][str(n)]
    options={'_'.join(map(str,q)) for q in r['candidates'][str(n)]}
    assert not set(menu)&set(failed) and options==set(menu)|set(failed)
    assert len(options)==len(r['candidates'][str(n)])
    seen=set()
    for file in sorted(out.glob(f'rejected{n}part*.npz')):
        archive=dict(np.load(file))
        for key in archive:
            if not key.endswith('_raw'): continue
            tag=key[:-4]
            assert tag not in seen
            seen.add(tag)
            cell=failed[tag]
            score=block_score(archive[tag+'_blocks'])
            gate.compare(score,cell['error'])
            assert max(score[:,0])>.01
            check_raw(cases[0],cases[1],{'raw':archive[key]},tag,'N',n,None,cell,gate)
    assert seen==set(failed)
