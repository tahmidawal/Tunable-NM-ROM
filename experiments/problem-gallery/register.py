"""Freeze historical comparators and case ranks. CPU only, no trajectory generation."""
from pathlib import Path
import hashlib, json, re
from statistics import median
import numpy as np

D=Path(__file__).resolve().parent
E=D.parent
C=E/'cost-split'
V=E.parents[1]/'2026-12-18-vlasov4d-large/experiments/vlasov4d-large'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def source(p):
    obj=json.loads(p.read_text())
    rec={k:obj[k] for k in ('gpu','job_id','job','commit','precision','jax_backend','dtype','seeds') if k in obj}
    rec.update(file=str(p.relative_to(E.parents[1])),sha=sha(p))
    return obj,rec
def peak(x):
    return median(map(max,x))
def timed(tag,side):
    x,meta=source(C/f'runs/{tag}_1/archive/output/result.json')
    c=x['plan']['panels'][tag].copy()
    c.update(side=side,history=meta,setup=x['setup'],timing={})
    for n in (side,c['sizes'][-1]):
        rows={}
        for row in x['rows']:
            if row['side']!=n:continue
            errors=[None]*4
            for r in row['runs']:
                if r['part']=='total' and r['rep']==0 and r['ok']:
                    errors[r['case']]=r['errors'][-c['outputs']:]
            rows[row['method']]=errors if row['accepted'] else None
        c['timing'][n]=rows
    c['target']=c['timing'][side]['Model']
    if c['d']==4:
        ck,acc=('s2l','n2lb') if tag=='landau' else ('m2t','n2t')
        runs=E/'vlasov4d/runs'
        v,c['accuracy_source']=source(runs/acc/'output/result.json')
        c['accuracy']=[[t[0] for t in row['scores']['40_96_2048_1']] for row in v['rows']]
        c.update(ck=ck,acc=acc,accurate_steps=2048)
        w1,w2=runs/ck/'weights.npz',runs/acc/'output/weights.npz'
        c['hashes']=[sha(w1),sha(w2)]
        with np.load(w1) as a,np.load(w2) as b:
            c['different_arrays']=[k for k in a.files if not np.array_equal(a[k],b[k])]
    return c
panels={t:timed(t,n) for t,n in dict(b2=256,b3=64,easy=256,shear=1024,hard=128,landau=64,stream=64).items()}
v,src=source(V/'v2/runs/v2ma/output/result.json')
assert sha(D/'beam/weights.npz')==v['weight_sha']
panels['beam']=dict(name='Vlasov–Poisson · cold beams',seed=v['seeds']['test'],count=len(v['rows']),T=v['T'],
  width=16,rule=v['rule'],steps=v['steps'],outputs=v['frames'],ref=v['reference'],side=v['reference'],
  d=4,score=v['reference'],setup=v['settings']['16_192'],history=src,hashes=[v['weight_sha']],
  target=[r['results']['w16_112_128_48']['scores'][0] for r in v['rows']],
  classical=[r['results']['real_80_128_8']['scores'][0] for r in v['rows']])
for tag,c in panels.items():
    x=c['target']
    order=sorted(range(len(x)),key=lambda i:(max(x[i]),i))
    c['gallery']=[order[0],order[(len(x)-1)//2],order[-1]]
    c['hours']=2 if tag in ['b3','hard','shear','beam','landau','stream'] else 1
    print(tag,c['gallery'],peak(x),peak(c.get('accuracy',x)),c.get('different_arrays',''))
(D/'plan.json').write_text(json.dumps(panels,indent=2)+'\n')
