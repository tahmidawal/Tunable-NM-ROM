"""Queries and paired verdicts for the A7 report. All latency values are in ms."""
from pathlib import Path
import csv
import io
import json
import numpy as np
from menu7 import A7,RULES,passes
from analyze import PLAN,LABEL,ms,pct,seq,fit
from verify import digest
from verify7 import selection
from a4stats import grid_errors
from tables import status,counts,number

RULE={'median':'Median','strict':'Median and worst'}
TAGS={'b2':'Burgers 2D','b3':'Burgers 3D','easy':'Vortex pair','shear':'Double shear',
      'hard':'NS 3D','landau':'Landau','stream':'Two-stream'}


def ranges(r,k):
    x=[]
    for i in sorted({a['case'] for a in r['runs']}):
        t=[a['seconds'][k] for a in r['runs'] if a['case']==i and a['part']=='total']
        x.append(np.ptp(t)/np.median(t) if max(t)>0 else 0.)
    return np.array(x)


def spread(r,k):
    return float(np.median(ranges(r,k))) if r else None


def worst(r):
    return max(r['peaks']) if r and None not in r['peaks'] else None


def score(r):
    return pct(r['error'])+' / '+pct(worst(r)) if r else '—'


def share(r):
    return ms(r,'output')/ms(r) if r and r['series']=='single' else None


def outcome(q,band):
    return 'model' if q>1+band else 'standard' if q<1/(1+band) else 'tie'


def brief(r):
    if not r:
        return '—'
    width=f"R{r['width']} " if r['width'] else ''
    return f"{LABEL[r['method']]} {width}{r['mesh']}/{r['steps']}"


class Panel:
    def __init__(self,d,path):
        self.data=d
        self.cfg=c=d['config']
        self.name=c['name']
        self.tag=d['panel']
        self.study=('A9' if self.tag=='hard' else 'A8') if c.get('extended') else 'A7'
        self.d=c['d']
        self.sides=c['sizes']
        self.models=list(c['models'])
        self.K=c['interface']
        self.anchor=c['anchor']
        self.path=str(path)
        self.ids={r['id']:r for r in d['rows']}
        self.index={(r['source'],r['side'],r['series']):r for r in d['rows'] if not r['dev']}
        self.rank=d['rank']

    def name_for(self,name):
        return TAGS[self.tag]+(' '+name.lower() if self.tag=='hard' else '')

    def refgap(self,n):
        if self.d==4:
            return max(self.data['disagreement'][str(n)][self.cfg['dev']:])

    def label(self,n):
        return str(n)+('†' if n>=self.cfg['ref'][0] else '')+('!' if (self.refgap(n) or 0)>A7['ref_warning'] else '')

    def chosen(self,name,rule,adaptive):
        d=self.rank[name][rule]
        return (d['fallback'] if adaptive else None) or d['blind']

    def row(self,name,rule,adaptive,n,series='single'):
        return self.index.get((self.chosen(name,rule,adaptive),n,series))

    def replaced(self,name,rule,adaptive):
        return self.chosen(name,rule,adaptive)!=self.chosen(name,rule,False)

    def distinguish(self,name,rule,adaptive):
        return any(self.replaced(k,rule,adaptive) for k in (name,'Standard'))

    def pair(self,name,rule='median',adaptive=False,n=None,series='single',what='core'):
        return Pair(self,name,rule,adaptive,n or self.anchor,series,what)

    def ladder(self,name,rule,adaptive):
        return [self.pair(name,rule,adaptive,n,what='total') for n in self.sides]


class Pair:
    def __init__(self,p,name,rule,adaptive,n,series,what):
        self.p,self.name,self.rule,self.adaptive,self.n,self.series,self.what=p,name,rule,adaptive,n,series,what
        names=[name,'Standard']
        self.replaced=[p.replaced(k,rule,adaptive) for k in names]
        self.label=p.name_for(name)+(' ‡' if any(self.replaced) else '')
        self.a,self.b=[p.row(k,rule,adaptive,n,series) for k in names]
        ab=[self.a,self.b]
        self.a_ok,self.b_ok=[bool(r and p.rank[k][rule]['order'] and passes(r,rule)) for r,k in zip(ab,names)]
        self.times=[ms(r,what) for r in ab]
        self.spreads=[spread(r,what) for r in ab]
        self.band=max(A7['floor'],A7['spread_factor']*max(self.spreads)) if all(ab) else None
        self.raw=self.times[1]/self.times[0] if all(self.times) else None
        self.q=self.raw if self.a_ok and self.b_ok else None
        self.margin=1-1/self.q if self.q else None
        self.result=(outcome(self.q,self.band) if self.q else 'model only' if self.a_ok else
                     'standard only' if self.b_ok else 'neither')

    def data(self):
        x=dict(study=self.p.study,family=self.p.tag,model=self.name,rule=self.rule,selection='optimistic' if self.adaptive else 'blind',
               part=self.what,series=self.series,job=self.p.data['job'],n=self.n,K=self.p.K,
               ref_disagreement=self.p.refgap(self.n),ratio=self.q,margin=self.margin,band=self.band,verdict=self.result)
        for i,(k,r) in enumerate(zip(['model','standard'],[self.a,self.b])):
            x.update({k+'_'+s:v for s,v in dict(cell=r and r['id'],selection=r and r['source'],
                replaced=self.replaced[i],method=r and r['method'],mesh=r and r['mesh'],steps=r and r['steps'],
                time_ms=self.times[i],spread=self.spreads[i],median=r and r['error'],worst=worst(r),
                output_ms=ms(r,'output') if self.series=='single' else None,share=share(r)).items()})
        return x


def entries(panels):
    return [(p,k) for p in panels for k in p.models]


def load():
    panels={}
    extra=[]
    stats=[]
    for path in sorted(Path('runs').glob('*q_*/job.id')):
        folder=path.parent
        s=json.loads((folder/'verified.json').read_text())
        stats.append(s)
        assert path.read_text().strip()==s['job']
        assert s['manifest']==digest(folder/'archive/ARCHIVE.sha256')
        if s['status']!='COMPLETED' or 'excluded' in s:
            continue
        f=folder/'archive/output/result.json'
        assert digest(f)==s['result_sha']
        d=json.loads(f.read_text())
        assert s['job']==d['job'] and s['commit']==d['commit'] and d['plan']==PLAN
        selection(d)
        p=Panel(d,f)
        if p.cfg.get('extended'):
            extra.append(p)
            continue
        assert p.tag not in panels
        panels[p.tag]=p
    assert set(panels)==set(A7['panels'])
    assert sorted(p.tag for p in extra)==['b2','hard']
    assert all(p.data['parameters']==panels[p.tag].data['parameters'] for p in extra)
    return [panels[t] for t in PLAN['panels']],stats,extra


def csv_text(records):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    return buf.getvalue()


def exports(panels):
    pairs=[]
    rows=[]
    for p,k in entries(panels):
        for rule in RULES:
            for fb in (False,True):
                for pair in [p.pair(k,rule,fb),p.pair(k,rule,fb,series='batch'),*p.ladder(k,rule,fb)]:
                    pairs.append(pair.data())
    for p in panels:
        d=p.data
        c=p.cfg
        for r in d['rows']:
            lats=grid_errors(r)
            batch=r['series']=='batch'
            data=dict(study=p.study,panel=p.tag,job=d['job'],gpu=d['gpu'],commit=d['commit'],jax_backend=d['jax_backend'],
                seed=c['seed'],dtype=d['dtype'],precision=d['precision'],series=r['series'],cell=r['id'],choice=r['source'],
                dev=r['dev'],method=r['method'],width=r['width'],quadrature=r['rule'],steps=r['steps'],
                input_side=r['work'],mesh=r['mesh'],K=c['interface'] if r['series']=='single' or batch else None,
                n=r['side'],N=r['side']**p.d,reference=c['ref'][0],ref_steps=c['ref'][1],refgap=p.refgap(r['side']),
                reps=r['reps'],batch=A7['batch'] if batch else 1,iterations=counts(r),
                median=r['error'],worst=worst(r),aligned=lats[0] if len(lats) else None,
                shifted=lats[1] if len(lats)>1 else None,gate=status(r),strict=r['strict'],gap=r.get('gap'),
                native_spread=spread(r,'native'),convert_spread=spread(r,'convert') if ms(r,'convert') else None,
                output_spread=spread(r,'output') if ms(r,'output') else None,
                core_spread=spread(r,'core'),total_spread=None if batch else spread(r,'total'),share=share(r),
                replay=r['audit']['worst'],case_peaks=json.dumps(r['peaks']),evidence=p.path)
            for field in ['native','convert','core','output','total','encode','solve','bank']:
                data[field+'_ms']=None if batch and field in ('output','total') else ms(r,field)
            rows.append(data)
    return {'points.csv':csv_text(rows),'comparisons.csv':csv_text(pairs)}
