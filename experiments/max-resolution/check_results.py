"""Rebuild delivery comparisons without importing the analysis or plotting code."""
import csv
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import median
import re
import struct


def read(path):
    return json.loads(Path(path).read_text())


def measurements(cell,plan):
    totals=defaultdict(list)
    errors=defaultdict(list)
    for run in cell['runs']:
        if run['part']!='total':
            continue
        c=run['case']
        totals[c].append(run['seconds']['total'])
        if run['lattices'] is not None:
            errors[c].append([max(e[-cell['outputs']:]) for e in run['lattices']])
    cases=range(plan['dev'],plan['dev']+plan['cases'])
    assert set(totals)==set(cases) and all(len(totals[c])==plan['reps'] for c in cases)
    t=1000*median(median(rep) for rep in totals.values())
    if any(len(errors[c])!=plan['reps'] for c in cases):
        assert not cell['accepted']
        return t,None,None,[],False
    peaks=[[max(rep) for rep in zip(*errors[c],strict=True)] for c in cases]
    e=median(max(vals) for vals in peaks)
    worst=max(max(vals) for vals in peaks)
    lattices=list(map(median,zip(*peaks,strict=True)))
    valid=cell['accepted'] and e<=plan['target']
    return t,e,worst,lattices,valid


def check(rows):
    d=read(rows[0]['evidence'])
    plan=d['plan']
    assert 'H200' in d['gpu'] and d['jax_backend']=='gpu' and d['precision']=='highest'
    assert len(rows)==len(d['rows'])
    records={r['cell']:r for r in rows}
    assert len(records)==len(rows)
    models=d['config']['models']
    result=defaultdict(Counter)
    times={}
    standard=defaultdict(list)
    for cell in d['rows']:
        key=cell['id']
        r=records[key]
        assert r['job']==d['job'] and r['gpu']==d['gpu'] and r['commit']==d['commit']
        assert (int(r['n']),r['method'],r['role'])==(cell['side'],cell['method'],cell['mode'])
        if cell['dev']:
            continue
        t,e,worst,lats,passes=measurements(cell,plan)
        times[key]=t
        assert isclose(t,float(r['total_ms']),rel_tol=1e-12)
        assert passes==(r['gate']=='met')
        if e is not None:
            assert isclose(float(r['median_error']),e) and isclose(float(r['worst_error']),worst)
            assert isclose(float(r['aligned_error']),lats[0])
            if int(r['n'])>int(r['score']):
                assert len(lats)==2 and isclose(float(r['shifted_error']),lats[1])
            else:
                assert len(lats)==1 and not r['shifted_error']
        if cell['mode']=='transfer':
            selected=d['selected'][r['n']][r['method']]==key
            assert selected==(r['chosen']=='True')
        if cell['method'] not in models and passes:
            # Earlier fallback attempts cannot be valid, even before filtering the CSV.
            assert r['chosen']=='True'
            standard[r['n'],r['role']].append(key)
    for r in rows:
        if r['chosen']!='True' or r['method'] not in models:
            continue
        mode=r['role']
        candidates=standard[r['n'],'restriction' if mode=='restriction' else 'transfer']
        best=min(candidates,key=times.get,default='')
        assert r['comparator_cell']==best
        if not best or r['gate']!='met' or not d['rank'][r['method']]:
            assert not r['ratio'] and not r['margin_pct']
            continue
        a,b=times[r['cell']],times[best]
        assert isclose(b/a,float(r['ratio']))
        assert isclose((b-a)/b*100,float(r['margin_pct']),abs_tol=1e-10)
        tie=d['overlay']['tie']
        v='tie' if abs(b-a)<=tie*min(a,b) else ('model' if b>a else 'standard')
        assert v==r['verdict']
        result[mode][v]+=1
    return result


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
    groups=defaultdict(list)
    with open('points.csv',newline='') as f:
        for r in csv.DictReader(f):
            if r['study'] in ('A4','A6'):
                groups[r['study'],r['job']].append(r)
    counts=defaultdict(Counter)
    for (study,job),rows in groups.items():
        for mode,result in check(rows).items():
            counts[study,mode].update(result)
    report=Path('REPORT.md').read_text()
    for key,c in sorted(counts.items()):
        print(*key,'pairs',sum(c.values()),dict(c))
        if key in [('A4','transfer'),('A4','direct')]:
            assert (f"Of {sum(c.values())} eligible comparisons, the model was faster in **{c['model']}** "
                    f"and the standard solver in **{c['standard']}**. **{c['tie']}** fell within the timing tie band.") in report
    assert all(counts['A4',mode] for mode in ['transfer','direct','float32','restriction'])
    figures(report)


if __name__=='__main__':
    main()
