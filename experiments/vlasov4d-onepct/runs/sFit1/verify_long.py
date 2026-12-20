"""Training audit and full-distribution replay for the longer nonlinear test."""
import numpy as np
from audit import axis,sha
from verify_model import block_score,factors
from pathlib import Path


def fit(out,r,gate):
    w=dict(np.load(out/'weights.npz'))
    d=np.stack([np.load(out/f'target{i}.npz')['data'] for i in range(8)])
    assert d.shape==(8,25,96*32**2)
    assert r['train']==np.random.default_rng(2026121851).uniform([.030,.49],[.034,.51],(8,2)).tolist()
    for tag in ('x','v'):
        V=axis(w,None,tag)
        gate.compare(V.T@V/len(V),np.eye(V.shape[1]))
        gate.compare(w[tag+'loss'][[0,-1]],r['objectives'][tag])
    S=w['spatial'].reshape(-1,96)
    gate.compare(S.T@S,np.eye(96))
    B=w['core'].reshape(24,-1)
    gate.compare(B@B.T,np.eye(24))
    C=np.load(out/'codes.npz')['C']
    x=d.reshape(len(C),-1)
    gate.compare(x@B.T,C)
    gate.compare(C.T@C,np.diag(w['spectrum'][:24]**2))
    assert np.all(np.diff(w['spectrum'])<=0)
    read=np.linalg.norm(x-C@B,axis=1)
    outside=np.sqrt(np.maximum(0,1-(x*x).sum(1)))
    gate.compare(read,r['readout'])
    gate.compare(outside,r['outside'])
    gate.compare(np.hypot(read,outside),r['relative'])
    C=C.reshape(8,25,-1)
    for i in range(8):
        gate.compare(d[(i+1)%8]@B.T,C[i],'swap')
        gate.compare(np.roll(d[i],1,axis=0)@B.T,C[i],'shift')
    return dict(training_worst=max(r['relative']),weights=sha(out/'weights.npz'))


def replay(out,r,gate):
    assert sha(out.parent/'extended.npz')==sha(Path('runs/fitN/output/weights.npz'))
    assert r['params']==np.random.default_rng(2026121976).uniform([.030,.49],[.034,.51],(4,2)).tolist()
    assert r['T']==.9 and r['frames']==24 and r['mesh']==[128,144] and r['steps']==144
    assert len(r['rows'])==4
    checks=[]
    for i,row in enumerate(r['rows']):
        d=np.load(out/f'ref{i}.npz')
        for k in ('fine','half'):
            gate.compare(block_score(d[k]),row[k])
        checks.append([np.max(row['fine'],axis=0),np.max(row['half'],axis=0)/3])
    gaps=np.max(checks,axis=0)
    result=dict(gaps=gaps,refs_ok=bool(gaps[0,1]<.0025 and gaps[1,1]<.001))
    for tag,file in [('frozen','weights'),('extended','extended')]:
        w=dict(np.load(out.parent/(file+'.npz')))
        X,_=factors('N',w,128)
        _,V=factors('N',w,144)
        from audit import background
        F=background('N',144)
        core=w['core'][:16]
        scores=[]
        for i,row in enumerate(r['rows']):
            cell=row[tag]
            assert cell['residual']<=1e-10
            d=dict(np.load(out/f'{tag}{i}.npz'))
            C=d['C']
            R,U=d['R'],d['U']
            gate.compare(X.T@X/len(X),R.T@R/len(X))
            gate.compare(V.T@V/len(V),U.T@U/len(V))
            B=np.einsum('ax,rxij->raij',R,U@core@U.T,optimize=True).reshape(len(C.T),-1)
            z=d['proj'].reshape(len(C),-1)
            fullnorm=np.sqrt(d['blocks'][:,2].sum(-1))
            def decode(c):
                dist=np.hypot(d['orth'],np.linalg.norm(z-c@B,axis=1))
                return np.column_stack((dist/d['amp'],dist/fullnorm))
            err=decode(C)
            gate.compare(err,cell['errors'])
            gate.compare(block_score(d['blocks']),err)
            gate.compare(decode(np.load(out/f'{tag}{(i+1)%4}.npz')['C']),err,'swap')
            gate.compare(decode(np.roll(C,1,0)),err,'shift')
            sample=np.einsum('abx,txij->tabij',X.reshape(128,128,-1)[::32,::32],
               V[::9]@np.tensordot(C,core,axes=1)@V[::9].T,optimize=True)+F[::9,::9]
            gate.compare(sample,d['sample'])
            best=np.linalg.solve(B@B.T,B@z.T).T
            scores.append(np.column_stack((err,decode(best))))
        windows={}
        for j in (8,16,24):
            e=np.max(np.array(scores)[:,:j],axis=1)
            windows[j]=dict(median=np.median(e,0),worst=e.max(0),misses=int((e[:,1]>.01).sum()),
                            qualified=bool(result['refs_ok'] and max(e[:,1])<=.01))
        result[tag]=windows
    print(result)
    return result
