"""A7 immutable candidate lists and ranking. No JAX import."""
import itertools
import json
from pathlib import Path
from menu import config as previous

A7=json.loads(Path(__file__).with_name('delivery7.json').read_text())
RULES=('median','strict')


def config(tag,plan,extended=False):
    c=previous(tag,plan)
    c.update(A7['panels'][tag],count=A7['dev']+A7['test'],dev=A7['dev'])
    if extended and tag=='hard':
        sides,steps=c['solvers']['CNAB2']
        c.update(extended=True,hours=4,interface=128,decode=c['decode']+[88,96,112,128],
                 solvers={'CNAB2':[sides+[84,88,92,96,104,112,120,128],steps+[160]]})
    elif extended:
        assert tag=='b2'
        sides,steps=c['solvers']['CC']
        c.update(extended=True,hours=3,bank=[[64,5],[96,10]]+c['bank'],decode=[8,12]+c['decode'],
                 solvers={'CC':[sorted([8,12,16,20,24,28,36]+sides),[5,10]+steps]})
    assert c['seed']!=plan['panels'][tag]['seed'] and c['seed'] not in c['train']
    def rule(width):
        if tag=='b2':
            return 'gauss96' if width>128 else 'fib4181'
        if tag=='b3':
            return 'lat32768' if width==512 else 'gl24'
        return {'shear':1024,'hard':0.98}.get(tag,96)
    c['models']={'Span' if tag=='hard' else 'Model':[[w,rule(w),s] for w,s in c['bank']]}
    if 'head' in c:
        c['models']['Head']=[[96,584,s] for s in c['head']]
    assert c['anchor'] in c['sizes'] and c['anchor']>=c['interface']
    return c


def specs(c):
    for name,entries in c['models'].items():
        for (w,r,s),m in itertools.product(entries,c['decode']):
            yield name,w,r,s,m
    for name,(src,steps) in c['solvers'].items():
        for m,s in itertools.product(src,steps):
            yield name,None,None,s,m


def key(r):
    return r['method'],r['width'],r['rule'],r['steps'],r['mesh']


def passes(row,rule):
    return row['accepted'] and (row['error'] if rule=='median' else max(row['peaks']))<=A7['target']


def rankings(c,rows):
    order={}
    for name in [*c['models'],'Standard']:
        group=[r for r in rows if r['dev'] and (r['method']==name or name=='Standard' and not r['model']) and r['accepted']]
        order[name]={}
        for rule in RULES:
            metric=lambda r:r['error'] if rule=='median' else max(r['peaks'])
            passing=sorted((r for r in group if passes(r,rule)),key=lambda r:r['core_ms'])
            keep=passing[:1+A7['retries']]
            if passing:
                safest=min(passing,key=metric)
                if safest not in keep:
                    keep.append(safest)
            order[name][rule]=dict(order=[r['id'] for r in keep],n=len(passing),
                diagnostic=None if passing or not group else min(group,key=metric)['id'])
    return order
