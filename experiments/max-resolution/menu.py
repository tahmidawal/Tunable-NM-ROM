import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
A4=json.loads((ROOT/'symmetric.json').read_text())
TRAIN={'b2':[0,1000],'b3':[923701],'easy':[2026121801],'shear':[2026121901],
       'hard':[2026111111,2026111131,2026111141],'landau':[2026121801],'stream':[2026121811]}


def config(tag,plan):
    cfg=dict(plan['panels'][tag],count=plan['dev']+plan['cases'],symmetric=True)
    if cfg['d']==4:
        cfg.update(A4['vp'])
    cfg.update(A4['panels'][tag])
    cfg.update(tiled=tag in ('easy','shear'),train=TRAIN[tag])
    cfg['sizes']=[n for n in cfg['sizes'] if n<=dict(b2=32768,b3=1024,easy=32768,shear=32768,
                                                    hard=512,landau=288,stream=288)[tag]]
    return cfg


def grid(cfg,method):
    for m in cfg['sources']:
        if method in ('CG','MGPCG') and m>cfg['cap'][method]:
            continue
        if method=='MGPCG':
            k=m
            while k>8 and k%2==0:
                k//=2
            if k>8:
                continue
        yield m


def schedules(cfg,method):
    d=cfg['d']
    k=method if method in ('CC','UB') else {2:'planar',3:'cube',4:'vp'}[d]
    return A4['schedules'][k],dict(CC=50,UB=200,planar=20,cube=160,vp=128)[k]


def ranks(rows,name,model):
    passes=[r for r in rows if r['dev'] and r['method']==name and r['qualifies']]
    if not passes:
        return []
    if model:
        groups={}
        for r in passes:
            key=r['width'],r['rule'],r['steps']
            if key not in groups or groups[key]['mesh']>r['mesh']:
                groups[key]=r
        first=min(groups.values(),key=lambda a:a['ms'])
    else:
        first=min(passes,key=lambda a:(a['mesh'],a['steps']))
    return [first['id']]+[r['id'] for r in sorted(passes,key=lambda a:a['ms']) if r!=first]


def endpoint(tag,plan):
    c=config(tag,plan)
    assert tag in ('landau','shear')
    n=c['score']
    c.update(endpoint=True,hours=2,sizes=[n],anchor=n)
    for key in ('sources','decode'):
        c[key]=[m for m in c[key] if m<=n]
        assert c[key][-1]==n
    return c
