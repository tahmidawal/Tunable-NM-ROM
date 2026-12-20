"""Rebuild nonlinear timings directly from raw repetitions using scalar medians."""
from itertools import product
from pathlib import Path
from statistics import median
import json
import sys
import numpy as np
from audit import write


def quantile(values,p):
    ordered=sorted(values)
    k=(len(ordered)-1)*p
    i=int(k)
    return ordered[i]+(k-i)*(ordered[min(i+1,len(ordered)-1)]-ordered[i])


def verify_group(doc,r,d,group):
    n=r['mesh'][0]
    raw=[x['cells'] for x in r['rows'] if 2*x['d']==d]
    options={}
    banks={}
    for k in raw[0]:
        method,x,v,steps=raw[0][k]['spec']
        if method in ('Tensor','Sparse'):
            banks[method]=k
            continue
        category='native' if x in (n,0) and v==n else 'coarse' if v<=n and x<=n else 'transfer'
        for a in [method,'Any']:
            for scope in ['all']+(['native'] if category=='native' else ['coarse','smallest'] if category=='coarse' else []):
                options.setdefault(a+'_'+scope,[]).append(k)
    size=len(raw)
    ordered=list(product(range(size),repeat=size))
    multisets={tuple(sorted(draw)) for draw in ordered}
    original=tuple(range(size))
    draws=np.random.default_rng(doc['seed']).integers(size,size=(doc['B'],size))
    boost=[tuple(sorted(row.tolist())) for row in draws]
    peaks={k:[max(x[0] for x in z[k]['error']+z[k]['final_error']) for z in raw] for k in raw[0]}
    counts=0
    bounds={}
    for cost,reported in group['matches'].items():
        assert set(options)==set(reported)
        reps={k:[median(row[0] for row in z[k][cost]) for z in raw] for k in raw[0]}
        time={}
        for ix in multisets:
            time[ix]={k:median(a[i] for i in ix) for k,a in reps.items()
                      if max(peaks[k][i] for i in ix)<=doc['target']}
        for scope,keys in options.items():
            def choose(ix):
                valid=[k for k in keys if k in time[ix]]
                def order(k):
                    _,x,v,_=raw[0][k]['spec']
                    points=max(x,1)*v if scope.endswith('_smallest') else 0
                    return points,time[ix][k],k
                return min(valid,key=order,default=None)
            winners={ix:choose(ix) for ix in multisets}
            match=reported[scope]
            assert winners[original]==match['key']
            for name,tag in banks.items():
                results={ix:time[ix][key]/time[ix][tag] for ix,key in winners.items()
                         if key is not None and tag in time[ix]}
                samples=[results[ix] for ix in boost if ix in results]
                compare=match[name]
                assert compare['misses']==len(boost)-len(samples)
                assert compare['ratio']==results.get(original)
                if original in results:
                    np.testing.assert_allclose(compare['ci'],[quantile(samples,p) for p in (.025,.975)],rtol=1e-12)
                else: assert compare['ci'] is None
                if scope=='Any_all':
                    full=[results[tuple(sorted(ix))] for ix in ordered]
                    bounds[cost+name]=[min(full),max(full)]
                counts+=1
    return dict(multisets=len(multisets),ordered=len(ordered),bounds=bounds,checks=counts)


def run(check):
    path=Path('checks/warm.json')
    if not path.exists(): return
    doc=json.loads(path.read_text())
    evidence={}
    for n,series in doc['panels'].items():
        r=json.loads(Path(f'runs/sRace{n}/output/result.json').read_text())
        evidence[n]={d:verify_group(doc,r,int(d),p) for d,p in series.items()}
    write('warm_selection',evidence,check)


if __name__=='__main__': run('--check' in sys.argv)
