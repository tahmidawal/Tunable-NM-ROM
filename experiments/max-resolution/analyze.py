"""Deterministic summaries, always inside a single family allocation."""
from pathlib import Path
import json
import numpy as np
from verify import digest,manifest,selection

PLAN=json.loads(Path('plan.json').read_text())
ROLES={'native':'Native grid','coarse':'Coarse grid plus interpolation','continuity':'Earlier step count'}
LABEL={'Model':'Bank','Span':'Span','Head':'Head','CNAB2':'Spectral','Strip':'Strip',
       'FD-FFT':'FD-FFT','CG':'FD CG','MGPCG':'FD MG-PCG','CC':'CC','UB':'UB',
       'Strang':'Spectral Strang','Centered':'Centered Strang'}
META=json.loads(Path('presentation.json').read_text())
SNAPS=META['snapshots']


def pct(x):
    return 'nonfinite' if x is None else f'{x*100:.4g}%'


def seq(values):
    return ', '.join(map(str,values)) or '—'


def ms(row,key='total'):
    if not row or key not in row['times']:
        return None
    return float(1000*np.median(row['times'][key]))


def iterations(row):
    stats=list(row['counts'].values())
    return {k:float(np.median([s[k] for s in stats])) for k in stats[0]} if stats else {}


def valid_split(r):
    return r['accepted'] and r.get('gap',1)<=PLAN['additivity']


def fit(rows,key,d,draws):
    if len(rows)<3:
        return None
    x=np.log([r['side']**d for r in rows])
    x-=np.mean(x)
    y=np.array([r['times'][key] for r in rows])
    def slope(t):
        return (x@np.log(np.median(t,axis=-1)))/(x@x)
    return dict(sides=[r['side'] for r in rows],alpha=float(slope(y)),
                interval=np.percentile(slope(y[:,draws]),META['interval']).tolist())


class Panel:
    def __init__(self,data):
        self.data=data
        self.tag=data['panel']
        self.cfg=c=data['config']
        self.name=c['name']
        self.d=c['d']
        self.sides=c['sizes']
        self.models=list(c['models'])[::-1]
        self.methods=list(c['cap'])
        self.test=[r for r in data['rows'] if not r['dev']]
        self.index={}
        for r in self.test:
            for role in r['roles']:
                k=role,r['method'],r['side']
                assert k not in self.index
                self.index[k]=r
        self.fit={}
        self.cross={}
        self.pairs={}
        self.ranges={}
        rng=np.random.default_rng(PLAN['seed'])
        draws=rng.integers(0,PLAN['cases'],(PLAN['bootstrap'],PLAN['cases']))
        for name in self.models:
            good=self.rows('model',name,True)
            stages=[r for r in good if valid_split(r)]
            self.cross[name]=next((r['side'] for r in stages if ms(r,'decode')>ms(r,'solve')),None)
            self.ranges[name]=[r['side'] for r in good]
            for key in ('solve','decode','total'):
                self.fit[name+' '+key]=fit(good if key=='total' else stages,key,self.d,draws)
            self.pairs[name]=[self.compare(name,n) for n in self.sides]
        for role in ROLES:
            if c.get("replication") and role!="coarse":
                continue
            for name in self.methods:
                rows=self.rows(role,name,True)
                self.fit[role+' '+name]=fit(rows,'total',self.d,draws)

    def rows(self,role,name,valid=False):
        return [r for n in self.sides if (r:=self.index.get((role,name,n)))
                and (not valid or r['accepted'])]

    def compare(self,model,n):
        arm=self.index.get(('model',model,n))
        sources=[r for name in self.methods if (r:=self.index.get(('coarse',name,n))) and r['qualifies']]
        best=min(sources,key=ms) if sources else None
        if not arm or not arm['accepted']:
            verdict='model unavailable'
        elif not self.data['choices'][model]['target'] or not arm['qualifies']:
            verdict='model missed target'
        elif not best:
            verdict='no qualifying comparator'
        elif ms(arm)<ms(best):
            verdict='faster'
        elif ms(arm)>ms(best):
            verdict='slower'
        else:
            verdict='tie'
        return dict(n=n,model=arm,standard=best,verdict=verdict)

    def wins(self,name,decision):
        return [p['n'] for p in self.pairs[name] if p['verdict']==decision]

    def side_label(self,n):
        return str(n)+('†' if n>=self.cfg['ref'][0] else '')

    def frame_size(self,n):
        if self.tag.startswith('b'):
            return (n+1)**self.d
        return n**self.d*(self.d if self.d<4 else 1)


def check_cohorts(stats):
    """Reused case IDs must mean exactly the same inputs and reference bytes."""
    seen={}
    for stat in stats:
        root=Path('runs',stat['attempt'],'archive')
        assert digest(root/'ARCHIVE.sha256')==stat['manifest']
        if stat['status']!='COMPLETED':
            continue
        files=manifest(root/'ARCHIVE.sha256')
        result=root/'output/result.json'
        assert digest(result)==files['output/result.json']
        data=json.loads(result.read_text())
        key=data['panel'].removesuffix('x')
        cfg=data['config']
        assert cfg['seed']==PLAN['panels'][key]['seed']
        refs=[files[f'output/ref_{i}.npy'] for i in range(cfg['count'])]
        assert len(set(refs))==len(refs)
        if cfg.get('replication'):
            assert cfg['dev']==PLAN['dev']+PLAN['cases']
            assert len(refs)==cfg['dev']+PLAN['cases']
        params=data['parameters']
        if key=='b3':
            n=PLAN['dev']+PLAN['cases']
            params={k:params[k][:n] for k in ('B','c','w','rho','A','nu','s_star')}
            refs=refs[:n]
        assert seen.setdefault(key,(refs,params))==(refs,params)


def load():
    stats=[]
    panels={}
    for path in sorted(Path('runs').glob('*/job.id')):
        folder=path.parent
        if folder.name.split("_")[0].endswith(("s","z","q","p")) or folder.name.startswith("cal_"):
            continue
        stat=json.loads((folder/'verified.json').read_text())
        stats.append(stat)
        assert stat['job']==path.read_text().strip()
        if stat['status']!='COMPLETED' or 'excluded' in stat:
            continue
        f=folder/'archive/output/result.json'
        assert stat['result_sha']==digest(f)
        data=json.loads(f.read_text())
        assert data['plan']==PLAN and data['job']==stat['job'] and data['commit']==stat['commit']
        assert data['panel'] not in panels and 'H200' in data['gpu']
        selection(data)
        panels[data['panel']]=Panel(data)
        panels[data['panel']].evidence=str(f)
    order=[*PLAN['panels'],'easyx','shearx','b3x']
    assert set(panels)==set(order)
    check_cohorts(stats)
    assert sum(s['seconds'] for s in stats)<=PLAN['budget']
    return [panels[k] for k in order],stats
