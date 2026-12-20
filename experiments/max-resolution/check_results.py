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
    values={}
    lookup={}
    for r in points:
        job=r['job']
        if job not in jobs:
            data=read(r['evidence'])
            assert data['job']==job and data['commit']==r['commit'] and 'H200' in data['gpu']
            jobs[job]=data,{x['id']:x for x in data['rows']}
        data,idx=jobs[job]
        row=idx[r['cell']]
        assert data['gpu']==r['gpu'] and data['precision']==r['precision']
        assert (row['method'],row['mesh'],row['steps'],row['side'])==(r['method'],int(r['mesh']),int(r['steps']),int(r['n']))
        assert r['study']==({'hard':'A9','b2':'A8'}[data['panel']] if data['config'].get('extended') else 'A7')
        times,sp,e,w,lats=stats(row)
        assert (job,r['cell']) not in values
        values[job,r['cell']]=times,sp,e,w
        assert row['series']==r['series'] and r['choice']==(row['source'] or '')
        assert r['jax_backend']==data['jax_backend']=='gpu'
        assert r['strict']==str(row['strict'])
        for field in ('native','convert','core','output','total','encode','solve','bank'):
            batch=row['mode']=='batch'
            close(None if batch and field in ('output','total') else times.get(field),r[field+'_ms'])
        for field in ('native','convert','output','core'):
            close(sp[field],r[field+'_spread'])
        close(None if batch else sp['total'],r['total_spread'])
        close(times['output']/times['total'] if row['series']=='single' else None,r['share'])
        close(e,r['median'])
        close(w,r['worst'])
        if lats:
            close(lats[0],r['aligned'])
            close(lats[1] if len(lats)==2 else None,r['shifted'])
        if not row['dev']:
            key=job,row['source'],row['series'],row['side']
            assert key not in lookup
            lookup[key]=row
    assert sum(len(d['rows']) for d,_ in jobs.values())==len(points)
    expected=set()
    assert len(jobs)==len({(d['panel'],bool(d['config'].get('extended'))) for d,_ in jobs.values()})
    for j,(data,idx) in jobs.items():
        c=data['config']
        for k in c['models']:
            for rule in ['median','strict']:
                for sel in ['blind','optimistic']:
                    for series,part,ns in [('single','total',c['sizes']),('single','core',[c['anchor']]),('batch','core',[c['anchor']])]:
                        expected.update((j,k,rule,sel,series,part,n) for n in ns)
    verdicts=defaultdict(Counter)
    for r in pairs:
        job=r['job']
        data,idx=jobs[job]
        a=data['delivery']
        n=int(r['n'])
        choice=r['selection']
        rule=r['rule']
        series,part=r['series'],r['part']
        expected.remove((job,r['model'],rule,choice,series,part,n))
        assert int(r['K'])==data['config']['interface']
        times=[]
        ok=[]
        noise=[]
        for side,name in [('model',r['model']),('standard','Standard')]:
            order=data['rank'][name][rule]
            k=order['blind'] if choice=='blind' else order['fallback'] or order['blind']
            assert (k or '')==r[side+'_selection']
            assert str(k!=order['blind'])==r[side+'_replaced']
            if not k:
                assert not r[side+'_cell']
                ok.append(False)
                continue
            row=lookup[job,k,series,n]
            assert row['id']==r[side+'_cell']
            t,s,e,w=values[job,row['id']]
            close(t[part],r[side+'_time_ms'])
            close(s[part],r[side+'_spread'])
            close(e,r[side+'_median'])
            close(w,r[side+'_worst'])
            if series=='single':
                close(t['output']/t['total'],r[side+'_share'])
                close(t['output'],r[side+'_output_ms'])
            times.append(t[part])
            noise.append(s[part])
            ok.append(bool(order['n'] and row['accepted'] and e<=a['target'] and (rule=='median' or w<=a['target'])))
        band=max(a['floor'],a['spread_factor']*max(noise)) if len(noise)==2 else None
        close(band,r['band'])
        if all(ok):
            x,y=times
            close(y/x,r['ratio'])
            close((y-x)/y,r['margin'])
            v='tie' if abs(y-x)<=band*min(x,y) else 'model' if x<y else 'standard'
        else:
            assert not r['ratio'] and not r['margin']
            v='model only' if ok[0] else 'standard only' if ok[1] else 'neither'
        assert v==r['verdict']
        if part=='core' and series=='single':
            verdicts[r['study'],rule,choice][v]+=1
    assert not expected
    return verdicts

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
    assert sum(results['A7','median','blind'].values())==8
    assert sum(results['A8','median','blind'].values())==1
    assert sum(results['A9','median','blind'].values())==2
    print(len(points),'timed cells,',len(pairs),'paired rows')
    for group,v in sorted(results.items()):
        print(*group,dict(v))
    report=Path('REPORT.md').read_text()
    assert 'Interim report' not in report
    figures(report)
    for f in re.findall(r'\]\(([^)]+)\)',report):
        if not f.startswith('http') and not f.startswith('#'):
            assert Path(f).exists(),f
    assert '31 of 50' not in report.split('## What changed')[0]


if __name__=='__main__':
    main()
