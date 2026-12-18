"""Cross-check selection directly from timed trajectories, independent of fits.py."""
from collections import Counter
from pathlib import Path
import json
import statistics
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def check(result,panel):
    cfg=result['config']
    rows=result['rows']
    n=cfg['cases']
    reps=cfg['match_reps']
    # Use the logged order, without relying on the panel builder's configuration list.
    logged=result['meta']['timing_order']
    names=list(dict.fromkeys(k[5:].rsplit('/',2)[0] for k in logged))
    assert len(logged)==len(names)*n*reps==len(rows)==len(set(logged))
    assert set(names)==set(panel['configurations'])
    models=[k for k in names if k.startswith('model/')]
    assert sorted(int(k.split('/')[1]) for k in models)==cfg['widths']
    rng=np.random.default_rng(cfg['boot_seed'])
    ids=np.array([range(n)]+[rng.choice(n,n).tolist() for _ in range(cfg['bootstrap'])])
    def bycase(name,i):
        return [rows[f'cost/{name}/{j}/{i}'] for j in range(reps)]
    def bystat(values):
        mid=np.median(values[ids],axis=1)
        high=values[ids].max(axis=1)
        return mid,high
    times={}
    for name in names:
        y=[statistics.median(r['seconds']['total'] for r in bycase(name,i)) for i in range(n)]
        times[name]=np.median(np.array(y)[ids],axis=1)
        assert times[name][0]==panel['configurations'][name]['time']['median'][0]
    count=0
    for window,frames in [('dense',range(1,21)),('outputs',[4,8,12,16,20])]:
        observed={}
        for name in names:
            stats=panel['configurations'][name][window]
            if not all(r['valid'] and r['scores'] for i in range(n) for r in bycase(name,i)):
                assert not stats['stable']
                continue
            y=np.array([max(statistics.median(r['scores'][t] for r in bycase(name,i)) for t in frames) for i in range(n)])
            assert bool(y.max()<=1.)==stats['stable']
            if stats['stable']:
                observed[name]=bystat(y)
                assert [s[0] for s in observed[name]]==[stats['median'],stats['worst']]
        for model in models:
            width=model.split('/')[1]
            opts=panel[window][width]['choices']
            if model not in observed:
                assert not opts
                continue
            for stat,metrics in [('median',[0]),('worst',[1]),('joint',[0,1])]:
                answer=opts[stat]
                costs=np.full(len(ids),np.inf)
                selected=np.full(len(ids),'',dtype=object)
                for k,statistic in observed.items():
                    if k in models: continue
                    use=times[k]<costs
                    for j in metrics: use &= statistic[j]<=observed[model][j]
                    selected[use]=k
                    costs[use]=times[k][use]
                assert (selected[0] or None)==answer['winner']
                hist=Counter(selected[1:])
                assert hist.pop('',0)==answer['unmatched']
                assert dict(hist)==answer['frequencies']
                if selected[0]:
                    ratio=costs/times[model]
                    assert ratio[0]==answer['speedup']
                    sample=ratio[1:][np.isfinite(ratio[1:])]
                    np.testing.assert_allclose(np.quantile(sample,[.025,.975]),answer['ci'],atol=1e-14,rtol=0)
                count+=1
    print('Reproduced',count,'matches including resampled winner frequencies and intervals for',result['attempt'])


if __name__=='__main__':
    fits=read('checks/fits.json')
    for key,task in [('match',fits['primary']),('alternate','match2')]:
        if key in fits:
            check(read(f'runs/w{task}/archive/output/result.json'),fits[key])
