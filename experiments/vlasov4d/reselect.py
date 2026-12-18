"""Repeat real-data matching from the raw timings, sorting by cost before filtering."""
import json
from pathlib import Path
from statistics import median
import numpy as np


def independent(z,records,c):
    cases=records['rows']
    options=sorted([k for k in cases[0]['times'] if not k.startswith("w")])
    models=[f"w{w}_64_64_256" for w in c['widths']+[0]]
    keys=options+models
    def matrix(field):
        return np.array([[median(row[0] for row in case[field][k]) for k in keys] for case in cases])
    n=len(cases)
    times,scores=matrix("times"),matrix("scores")
    assert np.isfinite(times).all() and np.isfinite(scores).all()
    results={(model,group):[] for model in models for group in ["median","worst","both"]}
    rng=np.random.default_rng(c["seed"])
    for draw in range(c["B"]+1):
        idx=rng.choice(n,n,replace=True) if draw else np.arange(n)
        def midpoint(y):
            s=np.sort(y[idx],axis=0)
            return .5*(s[(n-1)//2]+s[n//2])
        t,e,w=midpoint(times),midpoint(scores),np.max(scores[idx],axis=0)
        order=np.argsort(t[:len(options)],kind='stable')
        for j,model in enumerate(models,start=len(options)):
            for group in ('median','worst','both'):
                result=results[model,group]
                for i in order:
                    if group!='median' and w[i]>w[j]:
                        continue
                    if group!='worst' and e[i]>e[j]:
                        continue
                    result.append((options[i],t[i]/t[j]))
                    break
                else:
                    result.append((None,None))
    for model,row in zip(models,z['rows'],strict=True):
        assert model.split('_')[0]=='w'+str(row['width'])
        for group,m in row['matches'].items():
            first,*others=results[model,group]
            assert first[0]==m['winner'] and first[1]==m['ratio']
            assert sum(x[0] is None for x in others)==m['unmatched']
            assert sum(x[0]==first[0] and first[0] is not None for x in others)==m['repeat_winner']
            vals=sorted(q for _,q in others if q is not None)
            if vals:
                np.testing.assert_allclose(np.quantile(vals,[.025,.975]),m['ci'],rtol=1e-13)
            else:
                assert m['ci']==[None,None]


if __name__=='__main__':
    a=json.loads(Path('checks/fits-v2.json').read_text())
    for k in 'LT':
        for key in ("match","challenge"):
            panel=key+k
            path=Path("runs")/a["jobs"][panel]["attempt"]/"output/result.json"
            independent(a[k][key],json.loads(path.read_text()),a['config'])
            print(panel,"all paired selections, point ratios, counts and intervals reproduced")
