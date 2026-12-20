"""Summarize settings within each A4 allocation only."""
import csv
import io
import json
from pathlib import Path
import numpy as np
import analyze
import menu
import tables
import verify4
from verify import digest
from analyze import PLAN,LABEL,ms,fit,valid_split

MODES={'transfer':'Own-grid inputs','restriction':'Charged input conversion',
       'direct':'Bank evaluated at every output point','float32':'Direct float32 decoder'}
LABEL['Persistence']='No advance'


def verdict(ratio):
    bound=1+menu.A4['tie']
    if ratio>bound:
        return 'model'
    if ratio<1/bound:
        return 'standard'
    return 'tie'


def grid_errors(row):
    peaks=[]
    for case in sorted(set(r['case'] for r in row['runs'])):
        values=[r['lattices'] for r in row['runs'] if r['case']==case and r['part']=='total']
        if None in values:
            return []
        peaks.append(np.max(np.array(values)[:,:,-row['outputs']:],axis=(0,2)))
    return np.median(peaks,axis=0)


class Panel:
    def __init__(self,data,path):
        self.data=data
        self.cfg=c=data['config']
        self.name=c['name']
        self.tag=data['panel']
        self.d=c['d']
        self.sides=c['sizes']
        self.models=list(c['models'])[::-1]
        self.methods=list(c['cap'])
        self.modes=[k for k in MODES if not ((k=='float32' and not self.tag.startswith('b'))
                    or (k=='restriction' and self.d==4))]
        self.evidence=str(path)
        self.index={}
        self.by_id={r['id']:r for r in data['rows']}
        self.test=[]
        for r in data['rows']:
            if r['dev']:
                continue
            n,name,mode=r['side'],r['method'],r['mode']
            if mode=='transfer' and data['selected'].get(str(n),{}).get(name)!=r['id']:
                continue
            self.index[mode,name,n]=r
            self.test.append(r)
        self.fit={}
        self.cross={}
        draws=np.random.default_rng(PLAN['seed']).integers(0,PLAN['cases'],(PLAN['bootstrap'],PLAN['cases']))
        for mode in self.modes:
            for name in self.models+(self.methods if mode in ('transfer','restriction') else []):
                rows=self.rows(mode,name)
                stages=[r for r in rows if valid_split(r)]
                if name in self.models:
                    self.cross[mode,name]=next((r['side'] for r in stages if ms(r,'decode')>ms(r,'solve')),None)
                for what in (['solve','decode','total'] if name in self.models else ['total']):
                    series=rows if what=='total' else stages
                    for interval in (['below 192','192 and up'] if self.d==4 else ['all']):
                        sub=[r for r in series if interval=='all' or (r['side']<192)==(interval=='below 192')]
                        k=(mode,name,what,interval)
                        self.fit[k]=fit(sub,what,self.d,draws)

    def rows(self,mode,name):
        return [r for n in self.sides if (r:=self.index.get((mode,name,n))) and r['accepted']]

    def side_label(self,n):
        return str(n)+('†' if n>=self.cfg['ref'][0] else '')

    def frame_size(self,n):
        return analyze.Panel.frame_size(self,n)

    def fallback(self,r):
        order=self.data['rank'][r['method']]
        return bool(order and r['source']!=order[0])

    def pair(self,name,n,mode='transfer'):
        a=self.index.get((mode,name,n))
        stdmode='restriction' if mode=='restriction' else 'transfer'
        candidates=[r for k in self.methods if (r:=self.index.get((stdmode,k,n))) and r['qualifies']]
        b=min(candidates,key=ms,default=None)
        ratio=None
        if not a or not a['accepted']:
            result='unavailable'
        elif not a['qualifies'] or not self.data['rank'][name]:
            result='model miss'
        elif not b:
            result='standard miss'
        else:
            ratio=ms(b)/ms(a)
            result=verdict(ratio)
        return a,b,ratio,result


def load():
    old,prior=analyze.load()
    original={p.tag:p for p in old}
    panels={}
    stats=[]
    for path in sorted(Path('runs').glob('*s_*/job.id')):
        folder=path.parent
        stat=json.loads((folder/'verified.json').read_text())
        stats.append(stat)
        assert stat['job']==path.read_text().strip()
        if stat['status']!='COMPLETED' or 'excluded' in stat:
            continue
        f=folder/'archive/output/result.json'
        assert digest(f)==stat['result_sha']
        assert digest(folder/'archive/ARCHIVE.sha256')==stat['manifest']
        d=json.loads(f.read_text())
        assert d['job']==stat['job'] and d['commit']==stat['commit']
        assert d['plan']==PLAN and d['overlay']==menu.A4
        tag=d['panel']
        assert tag not in panels and d['config']==menu.config(tag,PLAN)
        assert 'H200' in d['gpu'] and d['jax_backend']=='gpu' and d['precision']=='highest'
        assert d['parameters']==original[tag].data['parameters']
        verify4.selection(d)
        panels[tag]=Panel(d,f)
    assert set(panels)==set(PLAN['panels'])
    assert sum(s['seconds'] for s in prior+stats)<=PLAN['budget']
    return [panels[k] for k in PLAN['panels']],stats,old,prior


def point_csv(panels,old):
    rows=[]
    for p in panels+old:
        new=isinstance(p,Panel)
        for r,item in zip(p.data['rows'],tables.records(p),strict=True):
            extra=dict(study='A6' if p.cfg.get('endpoint') else 'A4' if new else 'A5' if p.tag=='cal' else 'historical',input_side=r.get('work'),
                       source_choice=r.get('source'),chosen='',fallback='',comparator_cell='',ratio='',margin_pct='',verdict='',
                       aligned_error=r['error'],shifted_error=None,decode_at_source_ms=None,
                       decode_precision='float32' if r.get('mode')=='float32' else 'float64')
            if new or p.tag=='cal':
                sub=grid_errors(r)
                extra.update(aligned_error=sub[0] if len(sub) else None,
                             shifted_error=sub[1] if len(sub)>1 else None,
                             decode_at_source_ms=ms(r,'synthesis'))
                if new and not r['dev']:
                    k,n,mode=r['method'],r['side'],r['mode']
                    chosen=p.index.get((mode,k,n)) is r
                    extra.update(chosen=chosen,fallback=p.fallback(r))
                    if chosen and r['model']:
                        _,b,q,v=p.pair(k,n,mode)
                        extra.update(comparator_cell=b['id'] if b else '',ratio=q,
                                     margin_pct=100*(1-1/q) if q else None,verdict=v)
            rows.append(dict(item,**extra))
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()
