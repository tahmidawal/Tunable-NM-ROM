"""Matched timing reductions on exactly the scheduled wide-family services."""
from pathlib import Path
import json
import sys
import numpy as np
from audit import write
from matched import B,SEED

MODES=('state','common','dense')
RULES=('Tensor','Sobol')
LOOK=('Affine','Kernel','Quadratic')
ARM=('FFT','FFT4','Delta','Delta4','Real','Rank4','Lin')
SETS=(*ARM,*LOOK)
CEILING=.01


def read(f):
    return json.loads(Path(f).read_text())


def reduce_panel(z,raw,fit,mode,which):
    large=which!='single'
    entries={}
    for k,v in z['entries'].items():
        if v['mode']!=mode: continue
        if which=='single' and v['batch']!=1: continue
        if which=='pairs' and v['batch']!=2: continue
        if which=='batch' and (v['batch']==1 or (v['batch']==2 and any(
            k.rsplit('_',1)[0]==a.rsplit('_',1)[0] and b['batch']>2 for a,b in z['entries'].items()))): continue
        entries[k]=v
    keys=sorted(entries)
    spec=[entries[k]['spec'][0] for k in keys]
    rng=np.random.default_rng(SEED)
    samples=5 if large else 4
    draw=np.vstack((np.arange(samples),rng.integers(samples,size=(B,samples))))
    values=[]
    errors=[]
    counts={}
    for k in keys:
        a=entries[k]
        rep=np.asarray(a['rep'])
        if large:
            values.append(np.median(np.median(rep[:,draw],axis=2),axis=0))
            errors.append(np.full(len(draw),a['peak']))
        else:
            values.append(np.median(np.median(rep,axis=1)[draw],axis=1))
            errors.append(np.max(np.array(a['errors'])[draw],axis=1))
        assert abs(values[-1][0]-a['ms'])<=1.e-8*max(1,a['ms'])
        counts[k]=dict(ms=a['ms'],peak=a['peak'],med=a['median'],batch=a['batch'],slow=a['slow'],miss=sum(q>CEILING for q in a['errors']))
    T,E=np.array(values).T,np.array(errors).T
    results={}
    for arm in SETS+('Grid','Grid32','Grid64','Any'):
        group=ARM if arm.startswith('Grid') else SETS if arm=='Any' else (arm,)
        ix=[i for i,m in enumerate(spec) if m in group]
        if arm in ('Grid32','Grid64'):
            ix=[i for i in ix if entries[keys[i]]['spec'][3]==int(arm[4:])]
        if not ix:continue
        valid=np.where(E[:,ix]<=CEILING,T[:,ix],np.inf)
        time=valid.min(1)
        selected=ix[valid[0].argmin()]
        passed=np.isfinite(time[0])
        name=keys[selected] if passed else keys[min(ix,key=lambda i:E[0,i])]
        info=dict(key=name,passed=bool(passed))
        for rule in RULES:
            ib=spec.index(rule)
            ok=np.isfinite(time)&(E[:,ib]<=CEILING)
            ratios=(time/T[:,ib])
            ci=ratios[1:][ok[1:]]
            save=time[0]-T[0,ib]
            charge=raw['offline']
            build=charge['generation']+charge['training']+charge['assembly'][rule]
            elapsed=fit['generation']+fit['fit']+fit['search']+fit['validation']
            def queries(cost):return int(np.ceil(cost*1000/save)) if ok[0] and save>0 else None
            info[rule]=dict(ratio=ratios[0] if ok[0] else None,invalid=B-len(ci),
                            ci=np.percentile(ci,[2.5,97.5]) if ok[0] and len(ci)>0 else None,
                            rebuild=build,pay=queries(build),including_search=queries(elapsed))
        results[arm]=info
    return dict(points=counts,banks={a:keys[spec.index(a)] for a in RULES},matches=results)


def generate(check):
    if not Path('checks/wBench.json').exists():return
    z=read('checks/wBench.json')['summary']
    raw=read('runs/wBench/output/result.json')
    out=dict(job=raw['job_id'],B=B,seed=SEED,panels={})
    for d in (1,2,3):
        block=z[str(2*d)]
        r=raw['bydim'][str(d)]
        fit=read(f'runs/wMore{d}/output/result.json')
        info={}
        for mode in MODES:
            for name in (['single','batch','pairs'] if d==3 else ['single','batch']):
                info[mode+'_'+name]=reduce_panel(block,r,fit,mode,name)
        out['panels'][d*2]=info
    write('wide_matched',out,check)


if __name__=='__main__':generate('--check' in sys.argv)
