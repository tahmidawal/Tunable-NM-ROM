"""CPU replay in the marginal space and full nonlinear block checks."""
import numpy as np
from audit import axis,interp,background
from matched import panel
from verify_model import block_score


def modes(n):
    z=np.arange(n)*2*np.pi/n
    return np.stack([np.ones(n),np.sqrt(2)*np.cos(z),np.sqrt(2)*np.cos(2*z),
                     np.sqrt(2)*np.sin(z),np.sqrt(2)*np.sin(2*z)],1)


def sample(h,H,d):
    n=len(H)
    take=np.arange(0,n,n//4)
    I=np.indices((len(take),)*(2*d))
    F=np.prod([H[take[v]] for v in I[d:]],axis=0)
    f=sum(h[:,take[I[j]],take[I[j+d]]]/H[take[I[j+d]]] for j in range(d))
    return (1+f)*F


def relative(h,H,y,d):
    # Independent quadratic norm using flattened pair inner products.
    v=np.tile(H,len(H))
    q=v@v
    a=h.reshape(len(h),-1)
    cross=np.sum(y['proj']*h,axis=(1,2))
    pred=d*q**(d-1)*(a*a).sum(1)+d*(d-1)*q**(d-2)*(a@v)**2
    return np.sqrt(np.maximum(0,y['amp']+pred-2*cross)/y['amp'])


def replay(out,r,gate):
    assert r['params']==np.random.default_rng(2026121975).uniform([.0008,.48],[.0012,.52],(4,2)).tolist()
    weights=dict(np.load(out.parent/'weights.npz'))
    z=axis(weights,64)
    bank=dict(np.load(out/'readout.npz'))
    gate.compare(z,bank['Z'])
    core=bank['core']
    Q=(core@z.T).reshape(len(core),-1)/8
    gate.compare(Q@Q.T,np.eye(len(Q)))
    gate.compare(np.linalg.svd(bank['coordinates'],compute_uv=False),bank['spectrum'])
    sweeps=[dict(np.load(out/f'sweep{i}.npz')) for i in range(4)]
    results={}
    for d in (1,2,3):
        rows=[row for row in r['rows'] if row['pairs']==d]
        assert len(rows)==4
        checks=[]
        for row in rows:
            ref=np.load(out/('ref%dd%d.npz'%(row['case'],d)))
            for tag in ('fine','half'):
                gate.compare(block_score(ref[tag]),row['checks'][tag])
            checks.append([max(np.array(row['checks']['fine'])[:,0]),max(np.array(row['checks']['half'])[:,0])/3])
        grids={}
        sweep={k:[] for k in r['settings']}
        for n in r['mesh']:
            x=modes(n)
            h=np.sqrt(np.diag(background('L',n)))
            V=interp(z,n)
            items={}
            ds=[dict(np.load(out/f'c{i}d{d}n{n}.npz')) for i in range(4)]
            for i,row in enumerate(rows):
                saved=ds[i]
                assert row['case']==i
                data=row['panels'][str(n)]
                def marginal(C):
                    return x@np.einsum('tr,rxv->txv',C,core[:C.shape[1]])@V.T
                for tag,C in sweeps[i].items():
                    err=relative(marginal(C),h,saved,d)
                    gate.compare(err,data['scores'][tag])
                    sweep[tag[1:]].append(max(err))
                    if tag in sweeps[(i+1)%4]:
                        gate.compare(relative(marginal(sweeps[(i+1)%4][tag]),h,saved,d),err,'swap')
                    gate.compare(relative(marginal(np.roll(C,1,0)),h,saved,d),err,'shift')
                assert set(data['cells'])=={'_'.join(map(str,q)) for q in r['menu'][str(n)]}
                for key,cell in data['cells'].items():
                    values=block_score(saved[key+'_blocks'])
                    gate.compare(values,cell['error'])
                    gate.compare(saved[key+'_wave'],cell['wave'])
                    gate.compare(ds[(i+1)%4][key+'_wave'],cell['wave'],'swap')
                    gate.compare(np.roll(cell['wave'],1),cell['wave'],'shift')
                    if key.startswith(('Bank','Lin')):
                        C=saved[key+'_C']
                        if key.startswith('Bank'):
                            gate.compare(C,sweeps[i]['w24_96'])
                            pred=marginal(C)
                        else:
                            z0=np.exp(2j*np.pi*np.arange(n)/n)
                            pred=(z0[None,:,None]*interp(C.T,n).T[:,None,:]).real
                        gate.compare(sample(pred,h,d),saved[key+'_sample'])
                        gate.compare(relative(pred,h,saved,d),values[:,0])
                    t=np.array(cell['times'])*1000
                    gate.compare(t[:,0],t[:,1:].sum(1))
                    assert t.shape==(3,4) and np.min(t[:,0])>0
                    items.setdefault(key,[]).append(dict(ms=np.median(t,axis=0),error=max(values[:,0]),
                        full=max(values[:,1]),field=None,slow=int(sum(t[:,0]>3*np.median(t[:,0])))))
            grids[n]=panel(items,n)
        sweep={tag:max(values) if len(values)==len(r['mesh'])*4 else None for tag,values in sweep.items()}
        choices=sorted([list(map(int,tag.split('_'))) for tag,value in sweep.items() if value is not None and value<=.01])
        fine,temporal=np.max(checks,axis=0)
        results[2*d]=dict(grids=grids,sweep=sweep,minimum=choices[0] if choices else None,
            fine=fine,time=temporal,qualified=bool(fine<.0025 and temporal<.001 and sweep['24_96']<=.01))
        print(2*d,results[2*d]['qualified'],choices[:1])
    return results
