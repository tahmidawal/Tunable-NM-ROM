"""E1 retuned grids, equal-batch comparisons, sampling counts and log fits."""
import numpy as np
from pathlib import Path
import json,sys
import audit
from verify_empirical import name

B,SEED=2000,20261211
BATCH=(1,2,8,64)
GRIDS=('Real','FFT','Delta','FFT4','Delta4')
ROM=('Full','Tensor','EQ','DEIM','JointEQ','JointDEIM','POD','PodEQ')
LEVELS={'100':.01,'50':.005,'25':.0025}

def read(tag):return json.loads(Path('runs',tag,'output/result.json').read_text())

def replay(r):
    # Shared indices across all eligible settings and methods.
    rng=np.random.default_rng(SEED)
    case=rng.integers(24,size=(B,24))
    draws={}
    for b in BATCH:
        nr=5 if b>=8 else 3
        groups=max(1,24//b)
        samples=rng.integers(nr,size=(B,nr,groups))
        draws[b]=samples,case[:,:groups]//b
    boot={}
    for k,q in r['times'].items():
        idx,grp=draws[q['batch']]
        t=np.asarray(q['timing'])
        inner=np.median(t[idx,grp[:,None,:]],axis=1)
        boot[k]=np.median(inner,axis=1)
    return boot

def expense(spec,r,dev):
    pod=spec[0] in ('POD','PodEQ')
    a=r['freeze']['rules'][name(spec[:-1])]
    base=dev['P' if pod else 'F']['cost']
    return base['pod' if pod else 'full']+a['fit_seconds']+(base['snapshots'] if a['rule'] else 0.)

def estimates(r,dev):
    boot=replay(r)
    data=r['times']
    design=r['freeze']['dev']
    results={}
    for level,target in LEVELS.items():
        pool={k:q for k,q in data.items() if q['peak']<=target and design[k.rsplit('_',2)[0]]<=.8*target}
        services={}
        for mode in ['state','dense']:
            panels={}
            for batch in (*BATCH,0):
                sub={k:q for k,q in pool.items() if q['mode']==mode and batch in (0,q['batch'])}
                part={}
                for meth in ('Grid',*ROM,*GRIDS):
                    choices=[k for k,q in sub.items() if q['spec'][0] in (GRIDS if meth=='Grid' else (meth,))]
                    if not choices:continue
                    key=min(choices,key=lambda k:sub[k]['ms'])
                    q=sub[key]
                    ans=dict(key=key,**{v:q[v] for v in ('spec','batch','steps','ms','med','peak')})
                    if meth in ROM:
                        a=r['freeze']['rules'][name(q['spec'][:-1])]
                        ans.update(setup=expense(q['spec'],r,dev),points=a['points'],stage=a['stage'])
                    else:ans['cells']=(q['spec'][1]*q['spec'][2])**r['p']
                    dist=np.minimum.reduce([boot[k] for k in choices])
                    if meth=='Grid':base=dist
                    elif 'Grid' in part:
                        delta=part['Grid']['ms']-q['ms']
                        ans.update(ratio=part['Grid']['ms']/q['ms'],ci=np.quantile(base/dist,[.025,.975]))
                        if meth in ROM and delta>0:ans['pay']=int(np.ceil(1000*ans['setup']/delta))
                    part[meth]=ans
                panels[str(batch)]=part
            services[mode]=panels
        results[level]=services
    return results

def source(a,p):return f"z{('E' if a=='F' else 'Q' if a=='P' and p==1 else a)}{p}"

def sites(p,dev):
    out={}
    for level,target in LEVELS.items():
        d={}
        for job in dev.values():
            for spec,count,t in job['picks']:
                if t!=target:continue
                key=name(spec[:-1])
                tag=spec[0]
                q=job['rules'][key]
                assert tag not in d or d[tag]['key']==key
                score=job['screen'][key+'_64_16']['peak']
                d[tag]=dict(key=key,dev=score,**{k:q[k] for k in ['positions','points','stage','fit_seconds']})
        out[level]=d
    return out

def fits(records):
    # Log RMS residuals and held-out dimension errors, in multiplicative units.
    d=np.array([2.,4.,6.])
    levels={}
    for level in LEVELS:
        fits={}
        for tag in ROM:
            vals=[records[str(p)][level].get(tag) for p in (1,2,3)]
            if not all(vals):continue
            rank=np.array([int(x['key'].split('_')[1])*(int(x['key'].split('_')[2]) if tag.startswith('Joint') else 1) for x in vals])
            y=np.log([x['points'] for x in vals])
            tests={}
            for typ in ('dimension','rank','geometric'):
                def fit(idx):
                    if typ=='geometric':
                        slope,offset=np.polyfit(d[idx],y[idx],1)
                        return slope*d+offset,[np.exp(offset),np.exp(slope)]
                    z=np.log(rank if typ=='rank' else d)
                    offset=np.mean((y-z)[idx])
                    return z+offset,[np.exp(offset)]
                prediction,coeff=fit(np.ones(3,dtype=bool))
                hold=[fit(np.arange(3)!=i)[0][i]-y[i] for i in range(3)]
                tests[typ]=dict(coeff=coeff,residual=np.exp(np.mean((prediction-y)**2)**.5),loo=np.exp(np.mean(np.square(hold))**.5))
            fits[tag]=tests
        levels[level]=fits
    return levels

if __name__=='__main__':
    stats={}; records={}
    for p in [1,2,3]:
        dev={a:read(source(a,p)) for a in ('F' if p==3 else 'FP')}
        records[str(p)]=sites(p,dev)
        if Path(f'checks/zT{p}.json').exists():
            r=read(f'zT{p}')
            stats[str(p)]=estimates(r,dev)
            print(p,len(r['times']),'timings')
    doc=dict(B=B,seed=SEED,levels=LEVELS,points=records,fits=fits(records),cells=stats)
    audit.write('empirical_stats',doc,'--check' in sys.argv)
