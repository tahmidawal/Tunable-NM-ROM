"""Independently reconstruct the frozen ranking, complete traversal, oracle and batches."""
from collections import defaultdict
import json
import math
from statistics import median
from pathlib import Path
import numpy as np
from menu10 import A10,A11,EDGE,config,key,specs,batch_memory,physical


def raw(r):
    times=defaultdict(list)
    errs=defaultdict(list)
    for z in r['runs']:
        if z['part']=='total':
            i=z['case']
            times[i].append(z['seconds']['core'])
            if z['lattices'] is not None:
                errs[i].append(max(max(v[-r['outputs']:]) for v in z['lattices']))
    ms=median(map(median,times.values()))*1000
    peaks=[max(errs[i]) if len(errs[i])==len(times[i]) else None for i in sorted(times)]
    assert peaks==r['peaks']
    assert math.isclose(ms,r['core_ms'],rel_tol=1e-12)
    mid=median(peaks) if None not in peaks else None
    assert r['error']==mid
    if r['accepted']:
        assert mid is not None and all(z['ok'] for z in r['runs'])
        assert max(peaks)<=1 and r['audit']['worst']<r['audit']['limit']
        return ms,mid,max(peaks)
    return ms,math.inf,math.inf


def selection(data,out):
    tag=data['panel']
    c=data['config']
    retry=out.parents[1].name==A11['attempt']
    edge=tag in EDGE and out.parents[1].name==tag+'p_2'
    assert config(tag,data['plan'],retry,edge)==c and data['protocol']==A10
    assert 'H200' in data['gpu'] and data['precision']=='highest' and data['jax_backend']=='gpu'
    cohorts=data['cohorts']
    X,Y=[physical(tag,cohorts[phase]['parameters']) for phase in ['dev','eval']]
    assert X.shape==Y.shape and len(X)==A10['dev']==A10['test']
    assert len(set(map(tuple,np.vstack([X,Y]))))==len(X)+len(Y)
    sep=min(max(abs(x-y)) for x in X for y in Y)
    assert sep==data['separation'] and sep>1e-12
    seed_plan=A11 if retry else (EDGE if edge else A10['panels'])[tag]
    for phase,seed in zip(['dev','eval'],seed_plan['seeds']):
        a=cohorts[phase]
        assert seed==a['seed'] and seed not in c['train']
        assert [v['seed'] for v in a['training']]==c['train']
        assert all(v['minimum']>1e-12 for v in a['training'])
    previous=Path('runs')/(tag+'q_1')/'archive/output/result.json'
    old=json.loads(previous.read_text())
    assert not set(map(tuple,physical(tag,old['parameters']))).intersection(map(tuple,np.vstack([X,Y])))
    if retry:
        first=json.loads(Path('runs/landaup_1/archive/output/result.json').read_text())
        for draw in first['cohorts'].values():
            assert not set(map(tuple,physical(tag,draw['parameters']))).intersection(map(tuple,np.vstack([X,Y])))
    rows=data['rows']
    menu=list(specs(tag,edge))
    if edge:
        prior=json.loads((Path('runs')/(tag+'p_1')/'archive/output/result.json').read_text())
        assert all(key(x) in menu for x in prior['rows'] if x['dev'] and x['screen'])
        assert np.array_equal(X,physical(tag,prior['cohorts']['dev']['parameters']))
        assert not set(map(tuple,Y)).intersection(map(tuple,physical(tag,prior['cohorts']['eval']['parameters'])))
    dev=rows[:len(menu)]
    assert [key(r) for r in dev]==menu
    assert all(r['dev'] and r['source'] is None for r in dev)
    assert not any(r['dev'] for r in rows[len(dev):])
    values={}
    ids={r['id']:r for r in dev}
    for i,r in enumerate(rows):
        assert r['id']==f'cell{i:04d}' and r['side']==c['anchor']
        assert r['reps']==A10['reps'] and r['batch'] in [1,*A10['batches']]
        assert r['work']==(128 if r['method']=='Head' else c['work'] if r['model'] else r['mesh'])
        v=values[r['id']]=raw(r)
        assert r['strict']==(v[2]<=A10['target'])
        assert r['screen']==(v[1]<=A10['margin'] and v[2]<=A10['target'])
        if not r['dev']:
            assert key(r)==key(ids[r['source']])
        if r['batch']==1:
            assert r['series']==r['mode']=='single'
        else:
            assert r['mode']=='batch' and r['series']=='batch'+str(r['batch'])
            copies=r['batch']//len(Y)
            for k in range(A10['reps']):
                block=[z for z in r['runs'] if z['rep']//copies==k]
                assert len(block)==r['batch'] and all(z['seconds']==block[0]['seconds'] for z in block)
    ordered=sorted((r for r in dev if r['screen']),key=lambda r:values[r['id']][0])
    test=rows[len(dev):len(dev)+len(ordered)]
    assert all(r['batch']==1 for r in test)
    assert [r['source'] for r in test]==[r['id'] for r in ordered]
    val={r['source']:values[r['id']] for r in test}
    frozen=json.loads((out/'frozen.json').read_text())
    assert frozen['seeds']==[c['seed'],c['eval_seed']] and frozen['dev']==list(ids)
    assert set(data['rank'])==set(frozen['rank'])==set(c['models'])|{'Standard'}
    selected=[]
    for name,g in data['rank'].items():
        order=[r['id'] for r in ordered if (r['method'] if r['model'] else 'Standard')==name]
        before=dict(order=order,blind=next(iter(order),None))
        assert frozen['rank'][name]==before
        for rule,pos in (('strict',2),('median',1)):
            passing=[x for x in order if val[x][pos]<=A10['target']]
            before[rule]=min(passing,key=lambda x:val[x][0],default=None)
        assert g==before
        for k in ('blind','strict','median'):
            if g[k] and g[k] not in selected:
                selected.append(g[k])
    expected=[]
    skips=[]
    for x in selected:
        for b in A10['batches']:
            gb=batch_memory(tag,c,key(ids[x]),b)
            if gb>A10['memory_limit_gb']:
                assert b>16
                skips.append(dict(source=x,batch=b,GB=gb))
            else:
                expected.append((x,b))
    assert skips==data['skipped']
    assert expected==[(r['source'],r['batch']) for r in rows[len(dev)+len(test):]]
