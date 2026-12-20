"""Fixed A10 grids, cohort seeds, pass criteria and clock definitions."""
from pathlib import Path
import json
import numpy as np
from menu7 import config as previous,key

A10=json.loads(Path(__file__).with_name('selection10.json').read_text())
RULES=('strict','median')
NAMES=('CC','CNAB2','FD-FFT','Strip','Strang')
A11=dict(attempt='landaup_2',seeds=[20261220816,20261220916],buffers=3)
EDGE=json.loads(Path(__file__).with_name('edge12.json').read_text())


def config(tag,plan,retry=False,edge=False):
    c=previous(tag,plan)
    a=(EDGE if edge else A10['panels'])[tag]
    if edge:
        assert not retry
        c.update(edge=a)
    # Each phase has its own generator. Do not construct an evaluation draw at screen time.
    for field in ('diagnostic','decode','bank','head','solvers','sources'):
        c.pop(field,None)
    c.update(seed=a['seeds'][0],eval_seed=a['seeds'][1],count=A10['dev'],dev=A10['dev'],
             hours=a['hours'],sizes=[a['n']],anchor=a['n'],interface=a['K'],selection10=True)
    if retry:
        assert tag=='landau'
        c.update(seed=A11['seeds'][0],eval_seed=A11['seeds'][1],retry=A11)
    assert len(set([c['seed'],c['eval_seed'],*c['train']]))==2+len(c['train'])
    c['models']={k:[] for k in c['models']}
    for name,w,q,s,m in specs(tag,edge):
        assert m<=a['K']<a['n']
        if w and [w,q,s] not in c['models'][name]:
            c['models'][name].append([w,q,s])
    return c


def specs(tag,edge=False):
    a=(EDGE if edge else A10['panels'])[tag]
    for group in ('model','head'):
        for w,s,sides in a.get(group,[]):
            name=('Head' if group=='head' else 'Span') if tag=='hard' else 'Model'
            q=96
            if tag=='b2': q='gauss96' if w>128 else 'fib4181'
            if tag=='b3': q='lat32768' if w>384 else 'gl24'
            if tag=='hard': q=584 if name=='Head' else .98
            if tag=='shear': q=1024
            for m in sides:
                yield name,w,q,s,m
    for name in NAMES:
        for sides,steps in a.get(name,[]):
            for m in sides:
                for s in steps:
                    yield name,None,None,s,m


def pass_eval(r,rule):
    return bool(r['accepted'] and r['error']<=A10['target'] and
                (rule=='median' or max(r['peaks'])<=A10['target']))


def pass_dev(r):
    return pass_eval(r,'strict') and r['error']<=A10['margin']


def rank(c,rows):
    groups={}
    for name in [*c['models'],'Standard']:
        subset=[r for r in rows if r['dev'] and (r['method']==name if r['model'] else name=='Standard')]
        ok=sorted((r for r in subset if pass_dev(r)),key=lambda r:r['core_ms'])
        groups[name]=dict(order=[r['id'] for r in ok],blind=ok[0]['id'] if ok else None)
    return groups


def batch_memory(tag,c,spec,B):
    """GB planning envelope. No stacked final output. Includes two working fields plus workspace."""
    method,w,q,s,m=spec
    K=c['interface']
    d=c['d']
    work=c['work'] if w else m
    if method=='Head':work=128
    if d==4:
        # Two frames at K, one native trajectory and contraction or complex FFT workspaces.
        # A11 includes input and output of the batch transpose and its autotuning buffer.
        copies=c['retry']['buffers'] if c.get('retry') else 1
        count=copies*2*K**4+(4 if w else 20)*m**4
        if m==K and w:
            count=3*K**4
    elif tag=='hard':
        count=18*K**3+3*work**3+(36 if w else 84)*m**3
        if s%5: count+=3*(s+1)*m**3
    else:
        count=24*K**d+112*m**d+4*work**d
    return 8+8*B*count/1e9


def physical(tag,p):
    if tag=='b3':
        return np.column_stack([np.asarray(p[k]).reshape(len(p['B']),-1) for k in ('B','c','w','rho','A','nu')])
    return np.asarray(p)


def separation(tag,x,y):
    x,y=physical(tag,x),physical(tag,y)
    z=np.vstack([x,y])
    assert len(x)==A10['dev'] and len(y)==A10['test'] and len(np.unique(z,axis=0))==len(z)
    return float(np.min(np.max(abs(x[:,None]-y[None]),axis=-1)))
