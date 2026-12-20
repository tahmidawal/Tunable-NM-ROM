"""Reconstruct the blind and adaptive choices from the recorded invocations."""
from collections import defaultdict
from statistics import median
from math import isclose
from menu7 import A7,specs,key,config


def selection(d):
    c=d['config']
    assert c==config(d['panel'],d['plan'],c.get('extended',False)) and d['delivery']==A7
    assert c['train']==[a['seed'] for a in d['training']]
    assert all(a['minimum']>1e-12 and a['seed']!=c['seed'] for a in d['training'])
    assert 'H200' in d['gpu'] and d['jax_backend']=='gpu' and d['precision']=='highest'
    rows=d['rows']
    ids={r['id']:r for r in rows}
    assert len(rows)==len(ids)
    dev=[r for r in rows if r['dev']]
    assert [key(r) for r in dev]==list(specs(c))
    assert rows[:len(dev)]==dev
    assert all(r['side']==c['anchor'] and r['series']=='single' for r in dev)
    evaluation={}
    for r in rows:
        times=defaultdict(list)
        for x in r['runs']:
            if x['part']=='total':
                times[x['case']].append(x['seconds']['core'])
        core=median(median(t) for t in times.values())*1000
        assert isclose(core,r['core_ms'],rel_tol=1e-12)
        assert r['strict']==bool(r['accepted'] and max(r['peaks'])<=A7['target'])
        assert r['work']==(128 if r['method']=='Head' else c['work'] if r['model'] else r['mesh'])
        if r['dev']:
            continue
        k=r['source']
        spec=key(ids[k])
        if r['series'] in ('default','highest'):
            assert r['mode']=='float32'
            spec=(*spec[:-1],c['diagnostic'])
        assert key(r)==spec and ids[k]['dev']
        j=k,r['side'],r['series']
        assert j not in evaluation
        evaluation[j]=r
    expected=set()
    assert set(d['rank'])==set(c['models'])|{'Standard'}
    for name,rules in d['rank'].items():
        group=[r for r in dev if r['accepted'] and (r['method']==name if r['model'] else name=='Standard')]
        for rule in ('median','strict'):
            metric=lambda r: (max if rule=='strict' else median)(r['peaks'])
            good=sorted((r for r in group if metric(r)<=A7['target']),key=lambda r:r['core_ms'])
            order=[r['id'] for r in good[:A7['retries']+1]]
            if good:
                best=min(good,key=metric)['id']
                if best not in order:
                    order.append(best)
            g=rules[rule]
            assert g['order']==order and g['n']==len(good)
            diag=min(group,key=metric)['id'] if group and not good else None
            blind=order[0] if good else diag
            assert g['diagnostic']==diag and g['blind']==blind
            tested=[]
            fallback=None
            for x in order or ([diag] if diag else []):
                lookup=x,c['anchor'],'single'
                expected.add(lookup)
                r=evaluation[lookup]
                tested.append(x)
                if good and r['accepted'] and metric(r)<=A7['target']:
                    fallback=x
                    break
            assert tested==g['tested'] and fallback==g['fallback']
            for x in set([blind,fallback])-{None}:
                expected.update((x,n,'single') for n in c['sizes'])
                expected.add((x,c['anchor'],'batch'))
    if c.get('diagnostic') and (x:=d['rank']['Model']['median']['blind']):
        expected.update((x,c['diagnostic'],mode) for mode in ('highest','default'))
    assert set(evaluation)==expected
