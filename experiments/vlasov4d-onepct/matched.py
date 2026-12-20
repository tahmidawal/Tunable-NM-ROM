"""Repeat both pass/fail and time selection within paired case resamples."""
import json
from pathlib import Path
import sys
import numpy as np
from audit import write

B=2000
SEED=20261211
TARGET=.01


def source(tag,n):
    method,x,v,_=tag.split('_')
    x,v=int(x),int(v)
    if (x==n or method.startswith('Lin')) and v==n: return 'native'
    if max(x,v)<=n: return 'coarse'
    return 'transfer'


def cells(items,n):
    result={}
    for label,rows in sorted(items.items()):
        t=np.array([r['ms'] for r in rows])
        e=np.array([r['error'] for r in rows])
        _,x,v,steps=label.split('_')
        result[label]=dict(ms=np.median(t,0),median=np.median(e),worst=max(e),
            full=max(q['full'] for q in rows),field=(max(q['field'] for q in rows) if rows[0]['field'] is not None else None),
            source=source(label,n),misses=int(sum(e>TARGET)),slow=sum(q['slow'] for q in rows),
            points=max(1,int(x))**2*int(v)**2 if int(x) else int(v))
    return result


def estimates(time,err,points,small=False):
    if small:
        # Retain the smallest eligible grid first, then break ties by time and name.
        size=np.where(err<=TARGET,points,np.inf)
        time=np.where(size==size.min(axis=1,keepdims=True),time,np.inf)
    values=np.where(err<=TARGET,time,np.inf)
    return values.argmin(1),values.min(1)


def panel(items,n,strict=False):
    stats=cells(items,n)
    bank,=[x for x in items if x.startswith('Bank_')]
    keys=sorted(k for k in items if k!=bank)
    allkeys=keys+[bank]
    times=np.array([[x['ms'][0] for x in items[k]] for k in allkeys])
    error=np.array([[x['error'] for x in items[k]] for k in allkeys])
    ncase=times.shape[1]
    draws=np.random.default_rng(SEED).integers(0,ncase,(B,ncase))
    draws=np.vstack([np.arange(ncase),draws])
    t=np.median(times[:,draws],axis=-1).T
    e=error[:,draws].max(-1).T
    if strict:
        med=np.median(error[:,draws],axis=-1).T
        e=np.where((med<=med[:,[-1]])&(e<=e[:,[-1]]),e,np.inf)
    methods=sorted(set(k.split('_')[0] for k in keys))
    ratios={}
    for method in methods+['Any']:
        for mode in ('all','native','coarse','smallest'):
            if method=='Any' and mode=='smallest': continue
            ix=[i for i,k in enumerate(keys) if (method=='Any' or k.startswith(method+'_'))
                and (mode=='all' or stats[k]['source']==('coarse' if mode=='smallest' else mode))]
            if not ix:
                continue
            pick,speed=estimates(t[:,ix],e[:,ix],np.array([stats[keys[i]]['points'] for i in ix]),mode=='smallest')
            valid=np.isfinite(speed)&(e[:,-1]<=TARGET)
            ratioset=(speed/t[:,-1])[1:][valid[1:]]
            win=keys[ix[pick[0]]] if valid[0] else None
            ratios[method+'_'+mode]=dict(winner=win,ratio=speed[0]/t[0,-1] if win else None,
                ci=np.percentile(ratioset,[2.5,97.5]) if len(ratioset)>0 and win else None,
                misses=B-len(ratioset))
    return dict(cells=stats,bank=bank,matches=ratios)


def generate(check=False):
    results=dict(B=B,seed=SEED,target=TARGET,panels={})
    for kind in 'LTN':
        if kind=="N" and not Path("checks/bNr.json").exists(): continue
        data=json.loads(Path("checks/b"+kind+("r" if kind=="N" else "")+".json").read_text())
        results['panels'][kind]={n:panel(items,int(n)) for n,items in data['summary'].items()}
    write('matched',results,check)


if __name__=='__main__': generate('--check' in sys.argv)
