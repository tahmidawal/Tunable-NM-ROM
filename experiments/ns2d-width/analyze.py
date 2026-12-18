"""Rebuild the decision from development only. Combine accepted comparisons after freezing."""
from pathlib import Path
import json
import sys
import numpy as np
from plan import C,series
from matches import clean,med,summary,ci,draws,matches
from accept import verify,sha,load
from check_matches import check

def dump(path,data):
    Path(path).write_text(json.dumps(clean(data),sort_keys=True,indent=2,allow_nan=False)+'\n')

def accept_attempt(attempt):
    proof,res=verify(attempt)
    config=res['config']
    dev=res['task'] in ('original','refit')
    count=config['dev_count' if dev else 'cases']
    seed=config['dev_seed' if dev else 'seed']
    z=np.random.default_rng(seed).random((count,5))
    z[:,0]/=8
    for i,key in enumerate(('a','b','nu'),2):
        a,b=config[key]
        z[:,i]=a+(b-a)*z[:,i] if i!=4 else a*(b/a)**z[:,i]
    np.testing.assert_allclose(z,res['parameters'],atol=1.e-16,rtol=0)
    dump('checks/accept-'+attempt+'.json',proof)
    return proof,res

R=C['widths']

class Cases:
    def __init__(self,res):
        self.rows=res['rows']
        self.n=len(res['parameters'])
        self.norm=np.array(res['meta']['norms'])
        with np.load(Path('runs')/res['attempt']/'archive/output/W.npz') as w:
            self.states={k:w[k] for k in self.rows}

    def labels(self,key):
        return [[key.format(r=r)+'/'+str(i) for r in R] for i in range(self.n)]

    def scores(self,key):
        return np.array([[max(self.rows[k]['scores'][1:]) for k in v] for v in self.labels(key)])

    def valid(self,key):
        return np.array([all(self.rows[k]['valid'] and max(self.rows[k]['scores'][1:])<1
                             for k in v) for v in self.labels(key)])

    def differences(self,key1,key2):
        # Ordered bank is an audited isometry on this output mesh.
        out=[]
        for i,(left,right) in enumerate(zip(self.labels(key1),self.labels(key2))):
            row=[]
            for k,h in zip(left,right):
                x,y=self.states[k],self.states[h]
                assert np.array_equal(x[:,-2:],y[:,-2:])
                diff=(x-y)[1:,:-2]/self.norm[i]
                d=np.linalg.norm(diff,axis=1)
                high=np.sum(diff[d.argmax(),32:]**2)
                row.append([d[0],d.max(),high/max(d.max()**2,1.e-300)])
            out.append(row)
        return np.array(out)

    def distance(self,a,b):
        return self.differences(a,b)[:,:,1]

def diagnostic(res):
    c=Cases(res)
    d=res['meta']['diagnostics']
    results=dict(projection=summary(c.scores('best/{r}')),omit=summary(c.scores('omit/{r}')))
    for t in ('active','full'):
        key=t+'/{r}/'
        recorded={}
        for m,s,l in [('GAL',80,'prod'),('LSPG',80,'prod'),('GAL',640,'tight'),('LSPG',640,'tight')]:
            name=key+f'{m}/{s}/{l}'
            recorded[m+str(s)]=dict(**summary(c.scores(name)),valid=bool(c.valid(name).all()))
        drift=c.differences(key+'GAL/640/tight','best/{r}')
        reset=c.distance(key+'restart/640/tight','best/{r}')
        block=dict(rollout=recorded,early=med(drift[:,:,0]),peak=med(drift[:,:,1]),tail=med(drift[:,:,2]),
                   reset=med(reset),gain=med(drift[:,:,1])/med(reset))
        for h in ('mass','gram','bad','jac','power','dense','coarse'):
            if h not in d[f'{t}/{R[0]}/0']: continue
            v=np.array([[d[f'{t}/{r}/{i}'][h] for r in R] for i in range(c.n)])
            block[h]=(v.min(0) if h=='bad' else v.max(0))
        assert block['bad'].min()>1.e6
        if t=='full': assert block['power'].max()<1.e-9
        if 'dense' in block:
            assert block['dense'].max()<1.e-9
            assert block['coarse'].max(0).min()>1.e-7
        results[t]=block
    if res['task']=='original':
        x='active/{r}/GAL/'
        pairs=dict(time=('320/tight','640/tight'),solver=('640/tight','640/tighter'),
                   coarse=('20/tight','640/tight'),loose=('80/loose','80/tight'))
        results['sensitivity']={n:med(c.distance(x+a,x+b)) for n,(a,b) in pairs.items()}
        results['sensitivity']['test']=med(c.distance(x+'640/tight','full/{r}/GAL/640/tight'))
    return results

def select(data):
    candidates=[]
    base=None
    for bank in ('original','refit'):
        for test in ('active','full'):
            row=data[bank][test]['rollout']
            eligible=all(entry['valid'] for entry in row.values())
            y=np.array([row[k]['median'] for k in sorted(row)])
            if base is None: base=y
            rise=(y[:,1:]/y[:,:-1]).max()
            better=(y[:,-1]<base[:,-1]).all()
            candidates.append(dict(bank=bank,test=test,eligible=eligible,preferred=eligible and rise<=1.1 and better,
                                   score=float(np.exp(np.log(y).mean())),max_ratio=rise))
    winner=min((r for r in candidates if r['eligible']),key=lambda r:(not r['preferred'],r['score']))
    return dict(winner=winner,candidates=candidates)

def decision(attempts):
    results={}
    proofs={}
    for a in attempts:
        proof,res=accept_attempt(a)
        assert res['task'] in ('original','refit')
        proofs[res['task']]=proof
        results[res['task']]=diagnostic(res)
    assert set(proofs)=={'original','refit'}
    obj=select(results)
    from amendment import repeat
    obj["a1"]=repeat(proofs,accept_attempt,diagnostic,select)
    assert all(obj["winner"][k]==obj["a1"]["prior_choice"][k] for k in ("bank","test"))
    bank=obj['winner']['bank']
    obj.update(development=results,proofs=proofs)
    obj['sha256']=proofs['refit']['gate']['hashes']['bank.npz'] if bank=='refit' else sha(Path('runs')/proofs['original']['attempt']/'archive/frozen.npz')
    return clean(obj)

def fit(Y):
    x=np.log(R)
    w=(x-x.mean())/np.sum((x-x.mean())**2)
    bootstrap=np.log(np.median(Y[draws(len(Y))],axis=1))@w
    return dict(**summary(Y),slope=np.log(med(Y))@w,ci=ci(bootstrap))

def floor(res):
    case=Cases(res)
    result={}
    for method in C['methods']:
        steps=[s for t,m,s,l in series(res['task']) if m==method]
        if not steps: continue
        s=max(steps)
        prefix='fixed/{r}/'+method+'/'
        a,b,c=[prefix+f'{i}/{l}' for i,l in ((s//2,'tight'),(s,'tight'),(s,'tighter'))]
        ids=case.valid(a)&case.valid(b)&case.valid(c)
        assert ids.any()
        e=case.scores(b)[ids]
        ratios=np.array([abs(med(case.scores(a)[ids])-med(e)),med(case.distance(a,b)[ids]),
                         med(case.distance(b,c)[ids])])/med(e)
        result[method]=dict(**fit(e),projection=summary(case.scores('best/{r}')[ids]),
                            ids=np.flatnonzero(ids),checks=ratios,converged=ratios.max()<C['floor'],steps=s)
    return result

if __name__=='__main__':
    if sys.argv[1]=='select':
        obj=decision(sys.argv[2:])
        dump('checks/decision.json',obj)
        print(obj['candidates'])
        print('Selected',obj['winner'],obj['sha256'])
    elif sys.argv[1]=='floor':
        for a in sys.argv[2:]: print(clean(floor(accept_attempt(a)[1])))
    else: raise ValueError(sys.argv[1])
