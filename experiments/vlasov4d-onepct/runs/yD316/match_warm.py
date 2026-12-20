"""Reselect every eligible grid in each paired bootstrap, for each cost definition."""
import json
from pathlib import Path
import sys
import numpy as np
from audit import write
from matched import B,SEED,TARGET,source,estimates


BANKS=('Tensor','Sparse')
COSTS=('solve','dense')
SCOPES=('all','native','coarse','smallest')


def panel(group,n,d):
    items=group['items']
    stats={}
    banks={}
    for k,rows in sorted(items.items()):
        arm,x,v,t=k.split('_')
        if arm in BANKS: banks[arm]=k
        error=np.array([z['error'] for z in rows])
        record=dict(arm=arm,source='bank' if arm in BANKS else source(k,n),
                    points=(max(1,int(x))*int(v))**(d//2),median=np.median(error),worst=max(error),
                    misses=int(sum(error>TARGET)),full=max(z['full'] for z in rows))
        for cost in COSTS:
            record[cost]=np.median([z[cost]['ms'] for z in rows],0)
            record[cost+'slow']=sum(z[cost]['slow'] for z in rows)
        stats[k]=record
    assert set(banks)==set(BANKS)
    keys=list(stats)
    ids={k:i for i,k in enumerate(keys)}
    methods=sorted({x['arm'] for x in stats.values()}-set(BANKS))
    size=len(items[keys[0]])
    draws=np.random.default_rng(SEED).integers(size,size=(B,size))
    ix=np.vstack([np.arange(size),draws])
    errors=np.array([[r['error'] for r in items[k]] for k in keys])[:,ix].max(-1).T
    matches={}
    for cost in COSTS:
        times=np.median(np.array([[r[cost]['ms'][0] for r in items[k]] for k in keys])[:,ix],-1).T
        out={}
        for arm in methods+['Any']:
            for scope in SCOPES:
                grid=[k for k in keys if stats[k]['arm'] in methods and (arm=='Any' or stats[k]['arm']==arm)
                        and (scope=='all' or stats[k]['source']==('coarse' if scope=='smallest' else scope))]
                if not grid: continue
                jj=[ids[k] for k in grid]
                pick,fast=estimates(times[:,jj],errors[:,jj],np.array([stats[k]['points'] for k in grid]),scope=='smallest')
                winner=grid[pick[0]] if np.isfinite(fast[0]) and group['quality']['pass'] else None
                point=dict(key=winner,least_error=min(grid,key=lambda k:stats[k]['worst']))
                for bank,k in banks.items():
                    ok=np.isfinite(fast)&(errors[:,ids[k]]<=TARGET)
                    ratio=fast/times[:,ids[k]]
                    valid=ratio[1:][ok[1:]]
                    ok0=bool(ok[0] and winner)
                    point[bank]=dict(ratio=ratio[0] if ok0 else None,
                                     ci=np.percentile(valid,[2.5,97.5]) if ok0 and valid.size else None,
                                     misses=B-valid.size)
                out[arm+'_'+scope]=point
        matches[cost]=out
    return dict(cells=stats,methods=methods,matches=matches,banks=banks,
                quality=group['quality'],modes=group['modes'],cases=size)


def generate(check):
    panels={}
    for path in sorted(Path('checks').glob('sRace*.json')):
        doc=json.loads(path.read_text())
        n=int(doc['job']['panel'][5:])
        assert n not in panels
        panels[n]={int(d):panel(group,n,int(d)) for d,group in doc['summary'].items()}
    if panels: write('warm',dict(panels=panels,seed=SEED,B=B,target=TARGET),check)


if __name__=='__main__':
    generate('--check' in sys.argv)
