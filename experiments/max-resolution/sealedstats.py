"""A10 data access. Each pair uses one allocation and fixed settings across batch sizes."""
import json
from pathlib import Path
from menu10 import A10,EDGE,RULES,batch_memory,key
from freshstats import (Panel as Prior,entries,PLAN,ms,spread,worst,share,score,brief,
                        csv_text,outcome,grid_errors,counts,status,digest)
import verify10

BATCHES=[1,*A10['batches']]
SELECTIONS=['blind','oracle']


def eligible(row,rule):
    return bool(row and row['accepted'] and row['error']<=A10['target']
                and (rule=='median' or worst(row)<=A10['target']))


class Panel(Prior):
    def __init__(self,d,path):
        super().__init__(d,path)
        self.study='A12' if 'edge' in self.cfg else 'A10'
        self.n=self.anchor
        self.rows={(r['source'],r['batch']):r for r in d['rows'] if not r['dev']}
        self.gaps={z['source']:z for z in d['skipped']}

    def gap(self,phase):
        if self.d==4:
            return max(self.data['cohorts'][phase]['disagreement'][str(self.n)])

    def refgap(self,n):
        return self.gap('eval')

    def compare(self,name,rule='strict',selection='blind',batch=1):
        return Comparison(self,name,rule,selection,batch)


class Comparison:
    def __init__(self,p,name,rule,selection,batch):
        self.p,self.name,self.rule,self.selection,self.batch=p,name,rule,selection,batch
        self.label=p.name_for(name)
        self.groups=[p.rank[name],p.rank['Standard']]
        self.keys=[g[rule if selection=='oracle' else 'blind'] for g in self.groups]
        self.a,self.b=self.rows=[p.rows.get((x,batch)) for x in self.keys]
        self.singles=[p.rows.get((x,1)) for x in self.keys]
        self.ok=[eligible(r,rule) for r in self.rows]
        self.band=self.q=self.margin=None
        self.t=[ms(r,'core') for r in self.rows]
        self.s=[spread(r,'core') for r in self.rows]
        if all(self.rows):
            self.band=max(A10['floor'],A10['spread_factor']*max(self.s))
        if all(self.ok):
            self.q=self.t[1]/self.t[0]
            self.margin=1-1/self.q
            self.verdict=outcome(self.q,self.band)
        elif any(x and not r for x,r in zip(self.keys,self.rows)):
            self.verdict='memory limit'
        else:
            self.verdict='model only' if self.ok[0] else 'standard only' if self.ok[1] else 'neither'

    def reason(self,i):
        if not self.groups[i]['order']:
            return 'no development pass'
        if not self.keys[i]:
            return 'no evaluation pass'
        if not self.rows[i]:
            return 'memory limit'
        if not self.rows[i]['accepted']:
            return 'numerical failure'
        return 'pass' if self.ok[i] else 'accuracy miss'

    def data(self):
        p=self.p
        r=dict(study=p.study,family=p.tag,model=self.name,rule=self.rule,selection=self.selection,
               batch=self.batch,part='core',job=p.data['job'],n=p.n,K=p.K,dev_cases=A10['dev'],eval_cases=A10['test'],
               ratio=self.q,margin=self.margin,band=self.band,verdict=self.verdict)
        for i,(k,x,one) in enumerate(zip(['model','standard'],self.rows,self.singles)):
            r.update({k+'_'+s:v for s,v in dict(selection=self.keys[i],cell=x and x['id'],
                single_cell=one and one['id'],passes=len(self.groups[i]['order']),gate=self.reason(i),
                method=x and x['method'],mesh=x and x['mesh'],steps=x and x['steps'],time_ms=self.t[i],
                spread=self.s[i],median=x and x['error'],worst=worst(x),single_output_ms=ms(one,'output'),
                single_total_ms=ms(one),single_share=share(one)).items()})
        return r


def load():
    panels={}
    follow={}
    stats=[]
    for f in sorted(Path('runs').glob('*p_*/job.id')):
        root=f.parent
        s=json.loads((root/'verified.json').read_text())
        assert f.read_text().strip()==s['job'] and digest(root/'archive/ARCHIVE.sha256')==s['manifest']
        stats.append(s)
        if s['status']!='COMPLETED' or s.get('excluded'):
            continue
        path=root/'archive/output/result.json'
        assert s['result_sha']==digest(path)
        d=json.loads(path.read_text())
        assert s['commit']==d['commit'] and d['job']==s['job'] and d['plan']==PLAN
        assert d['frozen_sha']==digest(path.with_name('frozen.json'))
        verify10.selection(d,path.parent)
        dest=follow if 'edge' in d['config'] else panels
        assert d['panel'] not in dest
        dest[d['panel']]=Panel(d,path)
    assert set(panels)==set(A10['panels'])
    assert set(follow)==set(EDGE)
    return [panels[t] for t in A10['panels']],stats,[follow[t] for t in EDGE]


def points(p):
    d,c=p.data,p.cfg
    for r in d['rows']:
        phase='dev' if r['dev'] else 'eval'
        lats=grid_errors(r)
        name=r['method'] if r['model'] else 'Standard'
        g=p.rank[name]
        choice=r['id'] if r['dev'] else r['source']
        order=g['order']
        B=r['batch']
        record=dict(study=p.study,panel=p.tag,job=d['job'],gpu=d['gpu'],commit=d['commit'],
              jax_backend=d['jax_backend'],dtype=d['dtype'],precision=d['precision'],seed=d['cohorts'][phase]['seed'],
              dev=r['dev'],cases=c['count'],series=r['series'],batch=B,cell=r['id'],choice=r['source'],
              method=r['method'],width=r['width'],quadrature=r['rule'],steps=r['steps'],input_side=r['work'],
              mesh=r['mesh'],K=p.K,n=p.n,N=p.n**p.d,reference=c['ref'][0],ref_steps=c['ref'][1],refgap=p.gap(phase),
              reps=r['reps'],iterations=counts(r),accepted=r['accepted'],median=r['error'],worst=worst(r),
              aligned=lats[0] if len(lats) else None,shifted=lats[1] if len(lats)>1 else None,
              gate=status(r),strict=r['strict'],dev_pass=choice in order,rank=order.index(choice)+1 if choice in order else None,
              blind=choice==g['blind'],oracle_strict=choice==g['strict'],oracle_median=choice==g['median'],
              split_gap=r.get('gap'),share=share(r),replay=r['audit']['worst'],case_peaks=json.dumps(r['peaks']),
              estimate_gb=batch_memory(p.tag,c,key(r),B),evidence=p.path)
        for field in ['native','convert','core','output','total','encode','solve','bank']:
            value=None if B>1 and field in ('output','total') else ms(r,field)
            record[field+'_ms']=value
            if field not in ('encode','solve','bank'):
                record[field+'_spread']=spread(r,field) if value else None
        yield record


def exports(panels):
    rows=[r for p in panels for r in points(p)]
    pairs=[p.compare(k,rule,selection,B).data() for rule in RULES for selection in SELECTIONS
           for p,k in entries(panels) for B in BATCHES]
    return {'points.csv':csv_text(rows),'comparisons.csv':csv_text(pairs)}
