"""Reduce the common H200 timing job with paired bootstrap reselection."""
from pathlib import Path
import json
import sys
import numpy as np
from audit import write
from matched import B,SEED

MODES=('state','common','dense')
ARMS=('Product','Factor','Global')
LIMIT=.01


def read(path):
    return json.loads(Path(path).read_text())


def reduce(rows,p,mode,batch,quality):
    keys=sorted(k for k,c in rows.items() if c['mode']==mode and c['batch']==batch)
    items=[rows[k] for k in keys]
    m=4 if batch==1 else 5
    rng=np.random.default_rng(SEED)
    ix=np.vstack((np.arange(m),rng.integers(m,size=(B,m))))
    T=[]
    OK=[]
    for c in items:
        reps=np.asarray(c['rep'])
        if batch==1:
            T.append(np.median(np.median(reps,1)[ix],axis=1))
            OK.append(np.max(np.asarray(c['errors'])[ix],1)<=LIMIT)
        else:
            T.append(np.median(np.median(reps[:,ix],axis=2),axis=0))
            OK.append(np.full(len(ix),c['peak']<=LIMIT))
    T=np.stack(T)
    np.testing.assert_allclose(T[:,0],[q['ms'] for q in items],atol=1e-12,rtol=0)
    valid=np.where(OK,T,np.inf)
    groups={}
    for j,c in enumerate(items):
        method,x,y,bits=c['spec']
        labels=[method]
        if method not in ARMS:
            labels+=['Grid','Grid'+str(bits)]
            if mode!='common' and c['peak']+quality['space']+quality['temporal']<=LIMIT:
                labels+=['Conservative']
        elif method=='Global':labels+=[method+str(y)]
        for q in labels:groups.setdefault(q,[]).append(j)
    def best(name):
        return valid[groups[name]].min(0)
    def match(a,b):
        ok=np.isfinite(a)&np.isfinite(b)
        if not ok[0]:return None
        ci=(a[1:][ok[1:]]/b[1:][ok[1:]])
        return dict(ratio=a[0]/b[0],ci=np.percentile(ci,[2.5,97.5]),omitted=B-len(ci))
    out={}
    for name,ii in groups.items():
        z=best(name)
        ok=np.isfinite(z[0])
        j=ii[valid[ii,0].argmin()] if ok else min(ii,key=lambda i:items[i]['peak'])
        a=items[j]
        method,x,v,bits=a['spec']
        unknowns={'Product':(x*v)**p,'Factor':x*v,'Global':x,'Lin':2*p*v**p}.get(method,(x*v)**p)
        trains={'Product':24,'Factor':24,'Global':v}.get(method,0)
        out[name]=dict(key=keys[j],ok=bool(ok),method=method,unknowns=unknowns,trains=trains,
                       ms=a['ms'],peak=a['peak'],ratio=match(best('Grid'),z),
                       ratio64=match(best('Grid64'),z))
    return out


def generate(check,last=False):
    proof=read('checks/xLastTime.json' if last else 'checks/xTime.json')
    result={'job':proof['job']['job'],'seed':SEED,'B':B,'panels':{}}
    for d,s in proof['summary'].items():
        result['panels'][d]={str(b):{m:reduce(s['entries'],int(d),m,b,s['quality']) for m in (['state'] if last else MODES)}
                             for b in ([1,2] if d=='3' else [1,2,64])}
    write('final_matched' if last else 'three_matched',result,check)


if __name__=='__main__':
    generate('--check' in sys.argv)
    if Path('checks/xLastTime.json').exists():generate('--check' in sys.argv,True)
