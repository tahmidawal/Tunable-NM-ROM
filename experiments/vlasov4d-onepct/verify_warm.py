"""Independent CPU reductions and decoding of the nonlinear study."""
import numpy as np
from verify_model import block_score


def energies(y,row,d,gate):
    A,B=y['total'],y['harm']
    outside=(A-2*B[:,:2*d].sum(1))/A
    mean=B[:,2*d]/A
    for key,values in zip(['outside','mean','harmonic','mixed'],[outside,mean,2*B[:,-2]/A,2*B[:,-1]/A]):
        gate.compare(values,row[key])
    return [outside[-1],mean[-1],outside[-1]-mean[-1],row['mixed'][-1]]


def pilot(out,r,gate):
    summary={}
    for d in (1,2,3):
        ds=[dict(np.load(out/f'd{d}c{i}.npz')) for i in range(2)]
        entries=[]
        for i,y in enumerate(ds):
            row=r['rows'][2*d-2+i]
            assert row['d']==d and row['i']==i
            energy=energies(y,row,d,gate)
            gaps={}
            for tag in ['coarse','velocity','fine','half']:
                e=block_score(y[tag+'blocks'])
                gate.compare(e,row[tag])
                gaps[tag]=max(e[:,0])
                v=y[tag+'wave']
                gate.compare(ds[1-i][tag+'wave'],v,'swap')
                gate.compare(np.roll(v,1),v,'shift')
            entries.append(dict(energy=energy,gaps=gaps))
        summary[2*d]=entries
    return summary


def learn(out,r,gate):
    from audit import axis
    d=r['d']
    x,v,_=r['reference']
    a,b,c,z=[dict(np.load(out/(name+'.npz'))) for name in ('train','bank','dev','codes')]
    X,V,U=b['X'],b['V'],b['core'].reshape(24,-1)
    for M in [X,V,U.T]:
        gate.compare(M.T@M,np.eye(M.shape[1]))
    Q=axis(b,v,'v')/np.sqrt(v)
    gate.compare(Q,b['Q'])
    W=b['V0'].T.reshape(V.shape[1],*([Q.shape[1]]*d))
    for i in range(d): W=np.tensordot(W,Q.T,axes=(-d,0))
    gate.compare(W.reshape(V.shape[1],-1).T,V)
    gate.compare(np.linalg.svd(a['codes'],compute_uv=False),a['spec'])
    R=a['codes']@U.T
    gate.compare(R.T@R,np.diag(a['spec'][:24]**2))
    h=c['h'].reshape(len(r['params']),4,-1)
    gate.compare((h*h).sum(-1)+c['rem'],c['amp'])
    dot=h@U.T
    def score(C):
        return np.sqrt(np.maximum(0,1+(C*(C-2*dot[:,:,:C.shape[-1]])).sum(-1)/c['amp']))
    floors={w:np.max(score(dot[:,:,:w])) for w in r['width']}
    err={}
    for key,val in r['trials'].items():
        if val is None:
            assert key not in z
            continue
        e=score(z[key])
        gate.compare(e,val)
        err[key]=float(np.max(e))
    table={}
    for method,q in r['choice'].items():
        valid=[k for k in err if k.startswith(method)]
        good=[k for k in valid if err[k]<=.01]
        k=min(good,key=lambda k:tuple(map(int,k.split('_')[1:]))) if good else min(valid,key=err.get)
        assert q['passed']==bool(good) and k==f"{method}_{q['width']}_{q['rule']}"
        gate.compare(err[k],q['peak'])
        for i,neg in enumerate(['swap','shift']):
            gate.compare(score(np.roll(z[k],1,i)),r['trials'][k],neg)
        assert np.linalg.norm(b[method+'H'])>0
        table[method]=[dict(b=b,best=min([err[t] for t in valid if t.endswith('_'+str(b))],default=None))
                       for b in r[method.lower()]]
    return dict(spatial_loss=1-a['spatial'].sum()/len(R),velocity_loss=(a['spatial'].sum()-np.sum(a['spec']**2))/len(R),floors=floors,table=table,choice=r['choice'],training=r['training'])


def limit(out,r,gate):
    proof=[dict(np.load(out/f'proof{i}.npz')) for i in range(2)]
    for i,z in enumerate(proof):
        gate.compare(z['solver'],z['ref'])
        gate.compare(z['solver'],proof[1-i]['ref'],'swap')
        gate.compare(np.roll(z['solver'],1,axis=0),z['ref'],'shift')
    costs={}
    for n in r['mesh']:
        rows=[z for z in r['rows'] if z['side']==n]
        assert len(rows)==4
        for z in rows:
            assert z['peak']==max(sum(m[:3])-m[3] for m in (z['init'],z['march']))
        costs[n]=max(80*n**6,max(z['peak'] for z in rows))
    assert r['actual']==max(n for n in costs if costs[n]<=r['memory']*.85)
    for method in ('FFT','Delta','Rank','Real'):
        z=[dict(np.load(out/f'{method}{i}.npz')) for i in range(2)]
        for i,a in enumerate(z):
            gate.compare(np.linalg.norm(a['sample'].reshape(4,-1),axis=1),a['norm'])
            gate.compare(z[1-i]['sample'],a['sample'],'swap')
            gate.compare(np.roll(a['sample'],1,axis=0),a['sample'],'shift')
    return dict(peaks=costs,limit=r['memory']*.85,side=max(n for n in costs if costs[n]<=r['memory']*.85))
