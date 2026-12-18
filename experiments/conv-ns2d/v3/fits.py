"""Paired fits for the registered 2D study. Adapted from conv-complexity/fits.py."""
import json
import math
import numpy as np
from pathlib import Path
import accept
import selfconv
from plan import C,levels
QUAD=C["quadrature"]
B,SEED = C['bootstrap'],C['boot_seed']
NOISE_FLOOR = 1e-13

def slope(x, y):
    """Least-squares slope of log y on log x; NaN unless >= 2 distinct x and every value finite and > 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(np.unique(x)) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all() and (x > 0).all() and (y > 0).all()):
        return float('nan')
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def pairwise(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return [float(np.log(y[i + 1] / y[i]) / np.log(x[i + 1] / x[i])) if y[i] > 0 and y[i + 1] > 0 else float('nan')
            for i in range(len(x) - 1)]


def clean(o):
    """Strict JSON: NaN / inf -> None, numpy scalars -> Python."""
    if isinstance(o,np.ndarray):
        return clean(o.tolist())
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def med(x):
    return np.median(x,axis=0)


def ci(x):
    return np.percentile(x,[2.5,97.5],axis=0).tolist() if len(x) else [None,None]


def draws(n):
    return np.random.default_rng(SEED).integers(0,n,size=(B,n))


def summary(Y):
    Y = np.array(Y,float)
    if not len(Y):
        return dict(cases=0,median=[],worst=[],outliers=[],median_ci=[])
    v = med(Y)
    return dict(cases=len(Y),median=v.tolist(),worst=Y.max(0).tolist(),
                outliers=(Y>C['outlier']*v).sum(0).tolist(),median_ci=ci(np.median(Y[draws(len(Y))],axis=1)))


def fit(x,Y,cont=None):
    """Jointly resample each case across every step, level and tolerance comparison."""
    Y = np.asarray(Y,float)
    x = np.array(x,float)
    base = dict(x=x.tolist(),**summary(Y),rate=None,ci=[None,None],pair=[],used=[],short=1.)
    if not len(Y):
        return base
    assert Y.shape[1]==len(x) and np.isfinite(Y).all() and (Y>=0).all()
    ix = draws(len(Y))
    m = np.vstack([med(Y),np.median(Y[ix],axis=1)])
    valid = m>0
    if cont is not None:
        c = np.vstack([med(cont),np.median(cont[ix],axis=1)])
        threshold = C['qual']*np.maximum(c[:,:-1],c[:,1:])
        valid &= (m>=threshold)
        base.update(threshold=threshold[0].tolist(),contamination=c[0].tolist(),
                    case_order=[float(np.median(np.log2(a[(a>0)&(b>0)]/b[(a>0)&(b>0)])))
                                if ((a>0)&(b>0)).any() else None for a,b in zip(Y.T,Y.T[1:])])
    good = valid.sum(1)>=2
    coefs = np.full(B+1,np.nan)
    # Vectorized OLS, with independent qualifying sets per resample.
    if good.any():
        u = np.log(x)
        mask = valid[good]
        dev = (u-(mask@u/mask.sum(1))[:,None])*mask
        coefs[good] = (dev*np.log(np.where(mask,m[good],1.))).sum(1)/(dev*dev).sum(1)
    if good[0]:
        assert abs(slope(x[valid[0]],m[0,valid[0]])-coefs[0])<1e-9
    base.update(rate=float(coefs[0]) if good[0] else None,ci=ci(coefs[1:][good[1:]]) if good[0] else [None,None],
                short=float((~good[1:]).mean()),used=valid[0].tolist(),pair=pairwise(x,m[0]))
    return base


def errors(rows,keys,ids):
    return np.array([[max(rows[f'{k}/{i}']['scores'][1:]) for k in keys] for i in ids])


def valid(rows,keys,count=C['cases']):
    return [i for i in range(count) if all(rows[f'{k}/{i}']['valid'] for k in keys)]


def q1(rows):
    ids=list(range(C['cases']))
    out={}
    for key,grid,kind in [('space',C['spectral'],'ps'),('time',C['fom_time'][:-1],'time'),
                          ('fdSpace',C['fd'],'fd'),('fdTime',C['fd_time'][:-1],'time')]:
        Y=errors(rows,[f'{key}/{d}' for d in grid],ids)
        a=dict(levels=grid,**summary(Y))
        if kind=='time': a['fit']=fit(C['T']/np.array(grid),Y)
        elif kind=='fd': a['fit']=fit(1/np.array(grid[1:]),Y[:,1:])
        else: a['cutoff']=[(d-1)//3 for d in grid]
        out[key]=a
    for key in ('newton','timeGap','spaceGap'):
        out[key]=summary(errors(rows,[key],ids))
    out['residual']=max(row.get('max_res',0) for row in rows.values())
    return out

def q2(rows):
    N=C['meshes']
    out={}
    for r in C['widths']:
        for m in C['methods']:
            keys=[f'mesh/{r}/{m}/{n}' for n in N]
            ids=valid(rows,keys)
            a=fit(1/np.array(N),errors(rows,keys,ids))
            a['flat']=a['ci'][0] is not None and max(abs(np.array(a['ci'])))<=C['flat']
            out[f'{r}/{m}']=a
    return out

def q34(rows,d):
    orders,floors = {},{}
    S = C['steps']
    for m in C['methods']:
        common = valid(rows,[f'run/{r}/{m}/{s}/{l}' for r in C['widths'] for s in S[-2:] for l in levels[1:]])
        widths = []
        for r in C['widths']:
            for lev,other in zip(levels,levels[1:]):
                tag = f'{r}/{m}/{lev}'
                rec = d[tag]
                keys = [f'run/{r}/{m}/{s}/{lev}' for s in S]
                ids = valid(rows,keys+[f'run/{r}/{m}/{s}/{other}' for s in S])
                D = np.array(rec['distance']).T[ids]
                Z = np.array(rec['contaminant']).T[ids]
                a = fit(C['T']/np.array(S[:-1]),D,Z)
                a.update(ids=ids,total=summary(errors(rows,keys,ids)))
                orders[tag]=a
            e = errors(rows,[f'run/{r}/{m}/{s}/tight' for s in S[-2:]],common)
            if common:
                delta = abs(med(e)[1]-med(e)[0])
                dist = med(np.array(rec['distance'][-1])[common])
                contam = med(np.array(rec['contaminant'][-1])[common])
                floor = med(e)[1]
                widths.append(dict(r=r,delta=delta/floor,dist=dist/floor,solver=contam/floor,
                                   converged=max(delta,dist,contam)<C['floor']*floor))
        f = fit(C['widths'],errors(rows,[f'run/{r}/{m}/{S[-1]}/tight' for r in C['widths']],common))
        f.update(anchors=widths,ids=common)
        floors[m]=f
    return orders,floors


def q6(rows,d):
    ret = {}
    for r in C['widths']:
        Q = QUAD
        ids = valid(rows,[f'quad/{r}/{q}' for q in Q]+[f"run/{r}/LSPG/{C['quad_steps']}/{l}" for l in levels[1:]])
        x = np.array(Q[:-1])**2//16
        rec = d[f'quad/{r}']
        a = fit(x,np.array(rec['finest']).T[ids])
        a.update(ids=ids,consecutive=summary(np.array(rec['consecutive']).T[ids]))
        if ids:
            s = med(np.array(d[f'{r}/LSPG/tight']['contaminant'][C['steps'].index(C['quad_steps'])])[ids])
            a.update(noise=s,small=(np.array(a['median'])<=max(NOISE_FLOOR,C['qual']*s)).tolist())
        ret[r]=a
    return ret


def extension(res):
    from plan import fine
    assert res['meta']['levels']==[list(v) for v in fine]
    rows=res['rows']
    D,Y=selfconv.extension(res)
    keys={r:[f'run/{r}/LSPG/{s}/{level}' for s,level in fine] for r in C['widths']}
    ids=valid(rows,sum(keys.values(),[]))
    anchors=[]
    if ids:
        for j,r in enumerate(C['widths']):
            coarse,floor,_=med(errors(rows,keys[r],ids))
            delta=abs(coarse-floor)
            dist,contam=med(D[ids,j])
            anchors.append(dict(r=r,delta=delta/floor,dist=dist/floor,solver=contam/floor,
                                converged=max(delta,dist,contam)<C['floor']*floor))
    a=fit(C['widths'],errors(rows,[v[1] for v in keys.values()],ids))
    a.update(anchors=anchors,ids=ids)
    return dict(levels=fine,refined=a,projection=fit(C['widths'],Y),projection_cases=Y,checks=D)


def saturation(grid,Y):
    points = np.square(grid)
    rate = points/med(Y)
    use = np.logical_and.accumulate((rate>=C['plateau']*rate.max())[::-1])[::-1]
    return dict(throughput=rate,region=np.array(grid)[use].tolist(),**summary(Y),
                fit=fit(points[use],Y[:,use]) if use.sum()>=3 else None)


def scale(rows):
    out = {}
    for kind in ['PS','model']:
        for axis in ('mesh','steps'):
            fixed = C['mesh_steps'] if kind=='model' else C['cost_fixed']
            coords = C['scale'] if axis=='mesh' else C['steps' if kind=='model' else 'cost_steps']
            grid = [(n,fixed) if axis=='mesh' else (C['cost_grid'],n) for n in coords]
            keys = [[f'cost/{kind}/{n}/{s}/{rep}' for rep in range(C['reps'])] for n,s in grid]
            ids = valid(rows,sum(keys,[]),C['cost_cases'])
            assert len(ids)==C['cost_cases']
            a = dict(grid=coords,ids=ids,stages={})
            for stage in (['total','project','evolve','decode'] if kind=='model' else ['total']):
                times = np.array([[[rows[f'{k}/{i}']['seconds'][stage] for k in block] for block in keys] for i in ids])
                Y = np.median(times,axis=2)
                p = fit(coords,Y) if axis=='steps' else summary(Y) if stage=='evolve' else saturation(coords,Y)
                a['stages'][stage]=p
            Y = np.stack([errors(rows,block,ids) for block in keys],axis=1)
            a['scores'] = summary(np.median(Y,axis=2))
            a['max_repetition_gap'] = float(np.ptp(Y,axis=2).max())
            out[kind+'/'+axis] = a
    return out


def choose(names,times,stats,model,allow):
    """Row zero is the actual cohort. Each other row may select a different optimum."""
    ok = np.logical_and.reduce([v<=v[:,[model]] for v in stats]) & allow
    t = np.where(ok,times,np.inf)
    choice = t.argmin(axis=1)
    ratio = t.min(axis=1)/times[:,model]
    good = np.isfinite(ratio)
    winners,counts = np.unique(choice[1:][good[1:]],return_counts=True)
    answer = dict(unmatched=int((~good[1:]).sum()),
                  frequencies={names[i]:int(n) for i,n in zip(winners,counts)})
    answer.update(winner=names[choice[0]] if good[0] else None,
                  speedup=ratio[0] if good[0] else None,
                  ci=ci(ratio[1:][good[1:]]) if good[0] else [None,None])
    return answer


def matches(rows):
    from plan import costs
    specs = costs('match')
    names = ['/'.join(map(str,s)) for s in specs]
    n = C['cases']
    ids = np.vstack([np.arange(n),draws(n)])
    T,E = [],[]
    records = {}
    for name in names:
        bycase = [[rows[f'cost/{name}/{rep}/{i}'] for rep in range(C['match_reps'])] for i in range(n)]
        t = np.array([[r['seconds']['total'] for r in reps] for reps in bycase])
        t = np.median(t,axis=1)
        T.append(t)
        failures = sum(any(not r['valid'] for r in reps) for reps in bycase)
        missing = sum(any(not r['scores'] for r in reps) for reps in bycase)
        e = np.array([[r['scores'][1:] if r['scores'] else [np.inf]*C['outputs'] for r in reps] for reps in bycase])
        diff = np.ptp(e[np.isfinite(e).all((1,2))],axis=1)
        E.append(np.median(e,axis=1))
        records[name] = dict(time=summary(t[:,None]),failures=failures,missing=missing,
                             rep_gap=diff.max() if diff.size else None)
        if name.startswith('model/'):
            records[name]['stages']={}
            for stage in ('project','evolve','decode'):
                y=np.array([[a['seconds'][stage] for a in calls] for calls in bycase])
                records[name]['stages'][stage]=summary(np.median(y,axis=1)[:,None])
    times = np.median(np.stack(T,axis=1)[ids],axis=1)
    out = dict(configurations=records)
    for win,stride in [('dense',1),('outputs',4)]:
        err = np.stack(E,axis=1)[:,:,stride-1::stride].max(axis=2)
        md,mx = np.median(err[ids],axis=1),err[ids].max(axis=1)
        choices = {}
        for j,name in enumerate(names):
            d = records[name]
            d[win]=dict(median=md[0,j],worst=mx[0,j],outliers=int((err[:,j]>C['outlier']*md[0,j]).sum()),
                         above_one=int((err[:,j]>1).sum()),
                         stable=bool(mx[0,j]<=1 and d['failures']==0))
        for j,(kind,r,_) in enumerate(specs):
            if kind!='model': continue
            key = names[j]
            eligible = np.array([not k.startswith('model') and records[k][win]['stable'] for k in names])
            matches_ = {}
            if records[key][win]['stable']:
                for metric,stats in [('median',[md]),('worst',[mx]),('joint',[md,mx])]:
                    res = choose(names,times,stats,j,eligible)
                    res['by_family'] = {arm:choose(names,times,stats,j,eligible & np.array([k.startswith(arm) for k in names]))
                                        for arm in ('FD','strip','PS')}
                    matches_[metric]=res
            choices[r] = dict(model=key,choices=matches_)
        out[win]=choices
    return out


def main():
    jobs,info={},{}
    failures={}
    for name in ('pilot','pilot2','train','classical','span','scale','match','match2','floor'):
        if name=='match' and '|TIMEOUT|' in Path('runs/wmatch/accounting.psv').read_text():
            failures[name]=accept.timeout('wmatch')
            continue
        proof,res=accept.verify('w'+name)
        assert proof==accept.load(Path(f'checks/accept-w{name}.json'))
        err=Path('runs')/proof['attempt']/'archive/logs'/(proof['job']+'.err')
        proof['affinity']=err.read_text().count('hwloc_set_cpubind() failed')
        jobs[name]=res
        info[name]=proof
    assert accept.sha(Path('frozen.npz'))==info['train']['gate']['hashes']['bank.npz']
    assert accept.manifest(Path('checks/FROZEN.sha256'))=={'frozen.npz':accept.sha(Path('frozen.npz'))}
    assert info['floor']['gate']['hashes']['fields.npz']==info['span']['gate']['hashes']['fields.npz']
    assert all(jobs['span']['parameters']==res['parameters'] for k,res in jobs.items() if k not in ('pilot','pilot2','train'))
    assert jobs['pilot']['parameters']==jobs['pilot2']['parameters']
    assert len({tuple(np.round(a,12)) for t in ('pilot2','span','train') for a in jobs[t]['parameters']})==C['cases']+C['train_count']+C['pilot_cases']
    import qualify
    pilots=[qualify.summarize(t) for t in ('pilot','pilot2')]
    assert pilots[1]['passed']
    R=jobs['span']['rows']
    D,gap=selfconv.calculate(jobs['span'])
    Path('checks/selfconv.json').write_text(json.dumps(dict(source=info['span']['manifest'],cases=D),sort_keys=True,allow_nan=False)+'\n')
    T,W=q34(R,D)
    attempts=[*info.values(),*failures.values()]
    seconds=sum(v['seconds'] for v in attempts)
    ledger=Path('checks/allocated-v3').read_text().splitlines()
    budgets={a:int(t) for a,t in (line.split() for line in ledger)}
    assert len(ledger)==len(attempts)==len(budgets)
    assert all(v['seconds']<=budgets[v['attempt']] for v in attempts)
    assert seconds<=sum(budgets.values())<=C['gpu_hours']*3600
    primary='match' if 'match' in jobs else 'match2'
    assert C['match_reps']==C['reps']
    A=q1(jobs['classical']['rows'])
    assert max(A[k]['worst'][0] for k in ('spaceGap','timeGap'))<C['ref_limit']
    F=dict(config=C,inventory=info,hours=seconds/3600,reserved=sum(budgets.values())/3600,physical=gap,pilots=pilots,train=jobs['train']['meta'],
           meta=jobs['span']['meta']['bank'],q1=A,q2=q2(R),q3=T,q4=W,
           q5=scale(jobs['scale']['rows']),q6=q6(R,D),quadrature=QUAD,noise_floor=NOISE_FLOOR,
           primary=primary,match=matches(jobs[primary]['rows']),incomplete=failures,
           extension=extension(jobs['floor']),
           failed={k:v.get('failed') for k,v in {**R,**jobs['floor']['rows']}.items() if not v['valid']})
    if primary=='match':
        F['alternate']=matches(jobs['match2']['rows'])
    for r in C['widths']:
        t=F['match']['dense'][r]['model']
        if F['match']['configurations'][t]['dense']['stable']:
            np.testing.assert_allclose(F['match']['configurations'][t]['dense']['median'],
                F['q2'][f'{r}/LSPG']['median'][C['meshes'].index(C['output'])],rtol=1e-6,atol=1e-11)
    Path('checks/fits.json').write_text(json.dumps(clean(F),indent=1,sort_keys=True,allow_nan=False)+'\n')
    print('verified and fitted',seconds,'GPU seconds')
if __name__=='__main__':main()
