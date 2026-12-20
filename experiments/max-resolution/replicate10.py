"""Standalone replication of the paired CSV. No imports from the reporting path."""
import csv
from collections import defaultdict,Counter
import json
from pathlib import Path
from math import isclose
from statistics import median
import re
import struct


def read(f):
    return json.loads(Path(f).read_text())


def close(x,y):
    if x is None:
        assert not y,y
    else:
        assert isclose(x,float(y),rel_tol=1e-10,abs_tol=1e-12),(x,y)


def stats(row):
    clocks=defaultdict(lambda:defaultdict(list))
    errors=defaultdict(list)
    for r in row['runs']:
        if r['part']=='split':
            for k in ('encode','solve','bank'):
                clocks[k][r['case']].append(r['seconds'][k])
            continue
        if r['part']!='total':
            continue
        for k,v in r['seconds'].items():
            clocks[k][r['case']].append(v)
        if r['lattices'] is not None:
            errors[r['case']].append([max(lat[-row['outputs']:]) for lat in r['lattices']])
    times={k:1000*median(map(median,g.values())) for k,g in clocks.items()}
    spread={k:median((max(x)-min(x))/median(x) for x in clocks[k].values()) if times[k] else None
            for k in ('core','total','native','convert','output')}
    finite=all(len(errors[c])==len(x) for c,x in clocks['total'].items())
    if not finite:
        assert not row['accepted']
        return times,spread,None,None,[]
    bycase=[[max(rep) for rep in zip(*values,strict=True)] for values in errors.values()]
    peaks=[max(r) for r in bycase]
    return times,spread,median(peaks),max(peaks),list(map(median,zip(*bycase,strict=True)))


def check(points,pairs):
    jobs={}
    measurements={}
    by_source={}
    for r in points:
        j=r['job']
        if j not in jobs:
            d=read(r['evidence'])
            assert d['job']==j and d['jax_backend']=='gpu' and d['precision']=='highest'
            assert d['protocol']==read('selection10.json')
            jobs[j]=d,{x['id']:x for x in d['rows']}
        d,ids=jobs[j]
        x=ids[r['cell']]
        assert r['study']==('A12' if 'edge' in d['config'] else 'A10') and r['panel']==d['panel']
        if r['study']=='A12':
            assert d['config']['edge']==read('edge12.json')[r['panel']]
        assert r['commit']==d['commit'] and r['gpu']==d['gpu'] and 'H200' in r['gpu']
        assert (x['method'],x['mesh'],x['steps'],x['side'],x['batch'])==(r['method'],int(r['mesh']),int(r['steps']),int(r['n']),int(r['batch']))
        assert r['choice']==(x['source'] or '') and r['dev']==str(x['dev'])
        assert int(r['cases'])==len(x['peaks'])==16
        assert r['accepted']==str(x['accepted']) and json.loads(r['case_peaks'])==x['peaks']
        assert int(r['seed'])==d['cohorts']['dev' if x['dev'] else 'eval']['seed']
        assert (j,x['id']) not in measurements
        a=measurements[j,x['id']]=stats(x)
        t,spread,e,w,lats=a
        for field in ('native','convert','core','output','total','encode','solve','bank'):
            hide=x['batch']>1 and field in ('output','total')
            close(None if hide else t.get(field),r[field+'_ms'])
            if field in spread:
                close(None if hide else spread[field],r[field+'_spread'])
        close(e,r['median'])
        close(w,r['worst'])
        close(t['output']/t['total'] if x['batch']==1 else None,r['share'])
        for i,k in enumerate(('aligned','shifted')):
            close(lats[i] if len(lats)>i else None,r[k])
        if not x['dev']:
            index=j,x['source'],x['batch']
            assert index not in by_source
            by_source[index]=x
    expected=set()
    selections={}
    assert sum(len(d['rows']) for d,_ in jobs.values())==len(points)
    for j,(d,ids) in jobs.items():
        a=d['protocol']
        passing=[]
        for k,x in ids.items():
            t,s,e,w,_=measurements[j,k]
            if x['dev'] and x['accepted'] and e<=a['margin'] and w<=a['target']:
                passing.append(k)
        speed=lambda k:measurements[j,k][0]['core']
        sequence=[x['source'] for x in d['rows'] if not x['dev'] and x['batch']==1]
        assert sorted(passing,key=speed)==sequence
        for name in [*d['config']['models'],'Standard']:
            pool=[x for x in sequence if (ids[x]['method'] if ids[x]['model'] else 'Standard')==name]
            for rule in ['strict','median']:
                good=[]
                for x in pool:
                    y=by_source[j,x,1]
                    t,s,e,w,_=measurements[j,y['id']]
                    if y['accepted'] and e<=a['target'] and (rule=='median' or w<=a['target']):
                        good.append(x)
                for sel in ['blind','oracle']:
                    pick=next(iter(pool),None) if sel=='blind' else min(good,key=lambda x:speed(by_source[j,x,1]['id']),default=None)
                    selections[j,name,rule,sel]=(pick,pool)
                    if name!='Standard':
                        expected.update((j,name,rule,sel,B) for B in [1,*a['batches']])
    for r in points:
        j=r['job']
        x=jobs[j][1][r['cell']]
        side=x['method'] if x['model'] else 'Standard'
        source=x['source'] or x['id']
        for field,rule,sel in [('blind','strict','blind'),('oracle_strict','strict','oracle'),('oracle_median','median','oracle')]:
            pick,pool=selections[j,side,rule,sel]
            assert r[field]==str(source==pick)
        assert r['rank']==(str(pool.index(source)+1) if source in pool else '')
        assert r['dev_pass']==str(source in pool)
    results=defaultdict(Counter)
    for r in pairs:
        j,name,rule,sel,B=r['job'],r['model'],r['rule'],r['selection'],int(r['batch'])
        expected.remove((j,name,rule,sel,B))
        d,ids=jobs[j]
        assert r['study']==('A12' if 'edge' in d['config'] else 'A10')
        a=d['protocol']
        assert int(r['dev_cases'])==a['dev'] and int(r['eval_cases'])==a['test']
        assert int(r['K'])==d['config']['interface'] and int(r['n'])==d['config']['anchor']
        times=[]
        noise=[]
        ok=[]
        memory=False
        for side,key in [('model',name),('standard','Standard')]:
            pick,pool=selections[j,key,rule,sel]
            assert r[side+'_selection']==(pick or '') and int(r[side+'_passes'])==len(pool)
            row=by_source.get((j,pick,B))
            if pick:
                one=by_source[j,pick,1]
                assert one['id']==r[side+'_single_cell']
                t=measurements[j,one['id']][0]
                close(t['output'],r[side+'_single_output_ms'])
                close(t['total'],r[side+'_single_total_ms'])
                close(t['output']/t['total'],r[side+'_single_share'])
            if not row:
                if pick:
                    memory=True
                    assert any(q['source']==pick and q['batch']==B for q in d['skipped'])
                assert not r[side+'_cell'] and not r[side+'_time_ms']
                ok.append(False)
                continue
            assert r[side+'_cell']==row['id']
            t,s,e,w,_=measurements[j,row['id']]
            for suffix,x in [('time_ms',t['core']),('spread',s['core']),('median',e),('worst',w)]:
                close(x,r[side+'_'+suffix])
            times.append(t['core'])
            noise.append(s['core'])
            ok.append(row['accepted'] and e<=a['target'] and (rule=='median' or w<=a['target']))
        band=max(a['floor'],a['spread_factor']*max(noise)) if len(times)==2 else None
        close(band,r['band'])
        if all(ok):
            x,y=times
            close(y/x,r['ratio'])
            close((y-x)/y,r['margin'])
            v='tie' if abs(x-y)<=min(x,y)*band else 'model' if x<y else 'standard'
        else:
            assert not r['ratio'] and not r['margin']
            v='memory limit' if memory else 'model only' if ok[0] else 'standard only' if ok[1] else 'neither'
        assert v==r['verdict']
        results[rule,sel,B][v]+=1
    assert not expected
    return results


def figures(report):
    names=set(re.findall(r'!\[.*?\]\((figures/[^)]+\.png)\)',report))
    assert names=={str(p) for p in Path('figures').glob('*.png')}
    for name in names:
        b=Path(name).read_bytes()
        assert b.startswith(b'\x89PNG') and b.endswith(b'IEND\xaeB\x60\x82')
        x,y,unit=struct.unpack_from('>IIB',b,b.index(b'pHYs')+4)
        assert x==y and unit==1 and round(.0254*x)==200
    print(len(names),'linked 200 dpi figures')


def main():
    with open('points.csv',newline='') as f,open('comparisons.csv',newline='') as g:
        points=list(csv.DictReader(f))
        pairs=list(csv.DictReader(g))
    results=check(points,pairs)
    assert len(results)==12 and all(sum(v.values())==8 for v in results.values())
    print(len(points),'timed cells,',len(pairs),'paired rows')
    for group,v in sorted(results.items()):
        print(*group,dict(v))
    text='\n'.join(Path(f).read_text() for f in ('REPORT.md','DELIVERY.md','LAB-LOG-ENTRY.md'))
    figures(text)
    with open('boundary-points.csv',newline='') as f,open('boundary-comparisons.csv',newline='') as g:
        points=list(csv.DictReader(f))
        pairs=list(csv.DictReader(g))
    checks=check(points,pairs)
    assert len(checks)==12 and all(sum(v.values())==3 for v in checks.values())
    print(len(points),'separate boundary timings,',len(pairs),'paired rows')
    for f in re.findall(r'\]\(([^)]+)\)',text):
        if not f.startswith(('http','#')):
            assert Path(f).exists(),f


if __name__=='__main__':
    main()
