"""V2 summaries. Uses pilot/Burgers log slopes and requalifying bootstrap."""
from pathlib import Path
import json
import subprocess
import numpy as np

from accept import sha
from cross2 import evidence
from audit2 import JOBS, W, S, B as RULES, verify2
from fits import fit, slope, med, summary, clean, SEED, B

CHECK=Path('checks')


def peak(rows,key,group='scores',col=0):
    return np.array([np.max(np.array(row[group][key])[:,col]) for row in rows])


def full(r):
    rows=r['rows']
    n,s=r['spatial'],r['temporal']
    q={}
    for name in ('fft','fd'):
        for key,suffix,points,x in [('space','N',n,1/np.array(n)),
                                    ('time','S',s,r['T']/np.array(s)),
                                    ('half','S',s,r['T']/np.array(s))]:
            if key=='half':
                y=np.array([[max(row['scores']['half'+name+'S'+str(t)]) for t in s] for row in rows])
            else:
                y=np.array([peak(rows,name+suffix+str(t)) for t in points]).T
            q[name+'_'+key]=dict(fit(x,y),**summary(y))
    stats=np.array([row['stats'] for row in rows])
    scaled=stats/stats[:,0:1,:]
    q.update(time=np.max(peak(rows,'time'))/3,velocity=np.max(peak(rows,'velocity')),
             tail=np.max([row['tail'] for row in rows]),mass=np.max(abs(scaled[:,:,0]-1)),
             energy=med(scaled[:,:,2]),perturbation=med(scaled[:,:,1]),
             energy_range=[np.min(scaled[:,-1,2]),np.max(scaled[:,-1,2])])
    return q


def reduced(r,records):
    extra="extra_steps" in r
    steps=r.get("extra_steps",S)
    ruleset=r.get("extra_rules",RULES)
    rows=r['rows']
    if not extra:
        ns=[16,32,64]
        mesh_errors=np.array([peak(rows,str(n),'mesh') for n in ns]).T
        mesh=dict(fit(1/np.array(ns),mesh_errors),**summary(mesh_errors),N=ns)
        mesh['flat']=max(abs(mesh['ci']))<=.1
    floor=[]
    time={}
    y=[]
    for w in W:
        stats=[rec[str(w)] for rec in records]
        C,A=[np.array([z[name] for z in stats]) for name in ('noise','anchor')]
        if not extra:
            D=np.array([z['dist'] for z in stats])
            time[w]=fit(r['T']/np.array(S[:-1]),D,C)
        errors=np.column_stack([peak(rows,f'{w}_96_{s}_1') for s in steps])
        last=errors[:,-1]
        y.append(last)
        change=abs(med(errors[:,-2])-med(last))/med(last)
        solver=med(C if extra else C[:,-1])/med(last)
        m=r['settings'][f'{w}_96']
        floor.append(dict(w=w,M=m['M'],seen=m['seen'],errors=med(errors),
                          distribution=med(peak(rows,f'{w}_96_{steps[-1]}_1',col=1)),
                          change=change,solver=solver,anchor=med(A),estimate=med(A)/3/med(last),
                          qualified=change<.01 and solver<.01,**summary(last)))
    width=dict(rows=floor,all=fit(W,np.array(y).T),
               qualified=fit(W,np.array(y).T,admissible=np.array([v['qualified'] for v in floor])))
    if not extra:
        pilot=summary(peak(rows,'0_36_2048_1'))
        pilot.update(distribution=med(peak(rows,'0_36_2048_1',col=1)))
    rules=[]
    for i,b in enumerate(ruleset):
        name=f'40_{b}_512_1'
        invalid=sum(name in z['invalid'] for z in records)
        z=dict(order=b,m=r['settings'][f'40_{b}']['m'],invalid=invalid)
        if not invalid:
            z.update(summary(peak(rows,name)))
            if b!=ruleset[-1]:
                z['finest']=med([rec['quad']['finest'][i] for rec in records])
                z['next']=med([rec['quad']['next'][i] for rec in records])
        rules.append(z)
    ii=[i for i,z in enumerate(rules[:-1]) if not z['invalid']]
    assert all(set(rec['invalid'])<=set(['40_24_512_1']) for rec in records)
    m=[rules[i]['m'] for i in ii]
    d=np.array([[rec['quad']['finest'][i] for i in ii] for rec in records])
    quad=dict(rows=rules,fit=fit(m,d),registered=not extra and len(ii)==len(ruleset)-1)
    if extra:
        return dict(width=width,quad=quad,steps=steps)
    return dict(mesh=mesh,width=width,pilot=pilot,time=time,quad=quad,loss=r['loss'])


def choose(ids,t,e,w,t0,e0,w0):
    """Columns are classical configurations. Row zero is the cohort, others draws."""
    result={}
    for group,eligible in [('median',e<=e0[:,None]),('worst',w<=w0[:,None]),
                           ('both',(e<=e0[:,None])&(w<=w0[:,None]))]:
        ix=np.argmin(np.where(eligible,t,np.inf),axis=1)
        matched=eligible.any(1)
        speed=t[np.arange(len(t)),ix]/t0
        j=ix[0]
        ratios=speed[1:][matched[1:]]
        ci=np.percentile(ratios,[2.5,97.5]) if len(ratios) else [None,None]
        result[group]=dict(winner=ids[j] if matched[0] else None,
                           seconds=t[0,j] if matched[0] else None,
                           median=e[0,j] if matched[0] else None,worst=w[0,j] if matched[0] else None,
                           ratio=speed[0] if matched[0] else None,ci=ci,
                           unmatched=int((~matched[1:]).sum()),win=bool(matched[0] and len(ratios) and ci[0]>1),
                           repeat_winner=int(((ix[1:]==j)&matched[1:]).sum()) if matched[0] else 0)
    return result


def match(r):
    rows=r['rows']
    ids=sorted(x for x in rows[0]['times'] if x.startswith(('fft','fd')))
    challenge=r['panel'].startswith('challenge')
    assert len(ids)==(110 if challenge else 72) and len(rows)==6
    idx=np.vstack([np.arange(len(rows)),np.random.default_rng(SEED).integers(0,len(rows),(B,len(rows)))])
    def values(keys):
        times=np.array([[med(row['times'][k])[0] for k in keys] for row in rows])
        errors=np.array([[med(row['scores'][k])[0] for k in keys] for row in rows])
        return times,errors
    ct,ce=values(ids)
    t,e,w=med(ct[idx],1),med(ce[idx],1),ce[idx].max(1)
    classical={k:dict(seconds=t[0,i],median=e[0,i],worst=w[0,i],above=int((ce[:,i]>.01).sum()))
               for i,k in enumerate(ids)}
    result=[]
    for width in W+[0]:
        label=f'w{width}_64_64_256'
        tt,ee=values([label])
        t0=med(tt[idx,0],1)
        e0=med(ee[idx,0],1)
        w0=ee[idx,0].max(1)
        z=choose(ids,t,e,w,t0,e0,w0)
        result.append(dict(width=width,seconds=t0[0],stages=med([med(x['times'][label]) for x in rows]),
                           above=int((ee>.01).sum()),median=e0[0],worst=w0[0],matches=z))
    step={}
    for name in ([] if challenge else ['fft','fd','w40']):
        ss=[64,128,256]
        keys=[f'{name}_64_64_{s}' for s in ss]
        times,err=values(keys)
        step[name]=dict(fit(ss,times),error=summary(err))
    return dict(rows=result,steps=step,classical=classical)


def scale(r):
    row=r['rows'][0]
    N=np.array(sorted(set(x[1] for x in r['menu'])))
    paths={}
    for name,col in [('fft',0),('fd',0),('model',0),('evolve',1),('decode',2)]:
        arm='w40' if name not in ('fft','fd') else name
        labels=[f'{arm}_{n}_{n}_64' for n in N]
        timings=np.array([row['times'][x] for x in labels])[:,:,col]
        y=med(timings,1)
        unit=y/N**4
        use=(N>=64)&(unit<=1.5*min(unit[N>=64]))
        use=np.logical_and.accumulate(use[::-1])[::-1]
        if name=='evolve' or use.sum()<3:
            use[:]=False
        paths[name]=dict(median=y,low=timings.min(1),high=timings.max(1),
                         score=[med(row['scores'][x])[0] for x in labels],
                         fit_N=N[use],slope=slope(N[use]**4,y[use]))
    return dict(N=N,paths=paths)


def read(panel):
    a=JOBS[panel]
    out,r,rec=verify2(a)
    path=CHECK/('accept-'+a+'.json')
    stored=json.loads(path.read_text())
    assert all(stored[k]==v for k,v in rec.items()) and stored['gate']['real']['failed']==0
    controls=[z for k,z in stored['gate'].items() if k!='real']
    assert (controls or panel=='scaleL') and all(z['failed']>0 for z in controls)
    rec.update(checked=stored['gate']['real']['count'],worst=stored['gate']['real']['worst'],
               caught=sum(z['failed'] for z in controls),tried=sum(z['count'] for z in controls),
               log_warning='hwloc_set_cpubind' in (out.parent/'logs'/(rec['job']+'.err')).read_text(),
               gate_sha=sha(path))
    return r,stored['details'],rec


def main():
    raw,details,inv={},{},{}
    for panel in JOBS:
        raw[panel],details[panel],inv[panel]=read(panel)
    failed=Path('runs/n2l')
    for manifest in ['MANIFEST','FAILED','LOGS']:
        subprocess.run(['sha256sum','-c',manifest+'.sha256','--quiet'],cwd=failed,check=True)
    job,name,state,seconds,code,cwd=(failed/'accounting.txt').read_text().strip().split('|')
    assert state=='FAILED' and name=='v4_n2l' and 'Out of range float values' in (failed/'logs'/(job+'.err')).read_text()
    inv['failed']=dict(attempt='n2l',job=job,seconds=int(seconds),commit=(failed/'COMMIT.txt').read_text().strip(),
                       gpu=(failed/'logs'/(job+'.out')).read_text().splitlines()[1].split(',')[0])
    assert len(set(x['job'] for x in inv.values()))==len(inv)
    seconds=sum(x['seconds'] for x in inv.values())
    assert seconds<=40*3600
    config=dict(horizon=raw['refL']['T'],widths=W,steps=S,rules=RULES,seed=SEED,B=B,
                time_points=raw['refL']['temporal'],space_points=raw['refL']['spatial'],
                reference=raw['refL']['reference'],velocity=raw['refL']['velocity_check'],
                frames=4,CI=95,flat=.1,bar=.01,eta=.98,threshold=10,grid=64,dim=4,vmax=6,
                deployment=256,scaling_steps=64,scale_side=16,reps=raw['matchL']['reps'],plateau=1.5,
                tol=raw['learnL']['tolerances'],training=raw['learnL']['training'],hidden=[128,128],
                epochs=[8000,512],drift=1.9,thermal=.65,mass=1,limit=1e-8,cap=40,ref_limit=.002,
                tail_limit=.001,spatial_lattice=7,quad_steps=512,pilot_width=16,pilot_rule=36,fourier=14,
                harmonics=13,degree=2,mode_tail=16,q1_time_grid=32,q1_space_steps=512,
                grids=sorted(set((x[1],x[2]) for x in raw["matchL"]["menu"])),
                cost_steps=sorted(set(x[3] for x in raw["matchL"]["menu"])),
                runtime={k:raw["learnL"][k] for k in ["jax_backend","precision","dtype","jax"]})
    results=dict(cross=evidence(raw),config=config,jobs=inv,seconds=seconds,hours=seconds/3600,scale=scale(raw['scaleL']))
    for kind in 'LT':
        r=raw['ref'+kind]
        meta={k:r[k] for k in ['lo','hi','seeds','family']}
        meta.update(train=len(r['train']),test=len(r['test']))
        results[kind]=dict(meta=meta,q1=full(r),match=match(raw['match'+kind]),
                           challenge=match(raw['challenge'+kind]),
                           sensitivity=reduced(raw["extra"+kind],details["extra"+kind]),
                           **reduced(raw['learn'+kind],details['learn'+kind]))
    (CHECK/'fits-v2.json').write_text(json.dumps(clean(results),indent=1,allow_nan=False)+'\n')
    print('v2 accepted',len(JOBS),'failed',1,'allocated GPU seconds',seconds)


if __name__=='__main__':
    main()
