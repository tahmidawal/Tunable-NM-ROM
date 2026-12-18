"""Paired fits for the registered 2D study. Adapted from conv-complexity/fits.py."""
import json
import math
import numpy as np
from pathlib import Path
import accept
import selfconv
from plan import C,levels,QUAD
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
    ids = list(range(C['cases']))
    specs = [('space','spectral'),('time','fom_time'),('fdSpace','fd'),('fdTime','fd_time')]
    ret = {}
    for name,grid in specs:
        levels_ = np.array(C[grid])
        Y = errors(rows,[f'{name}/{n}' for n in levels_],ids)
        a = dict(levels=levels_.tolist(),**summary(Y))
        if name=='space':
            a['cutoff'] = ((levels_-1)//3).tolist()
        else:
            use = slice(1,None) if name=='fdSpace' else slice(None)
            x = (1 if name=='fdSpace' else C['T'])/levels_[use]
            a['fit'] = fit(x,Y[:,use])
        ret[name]=a
    for name in ('timeGap','spaceGap','coarse'):
        ret[name]=summary(errors(rows,[name],ids))
    for name,gap in [('space','spaceGap'),('time','timeGap'),('fdSpace','timeGap'),('coarse','spaceGap')]:
        ret[name]['sensitive'] = [bool(ret[gap]['median'][0]>C['floor']*v) for v in ret[name]['median']]
        keys = ['coarse'] if name=='coarse' else [f'{name}/{n}' for n in ret[name]['levels']]
        ref = errors(rows,[gap],ids)
        if name=='fdSpace':
            ref = np.maximum(ref,errors(rows,['spaceGap'],ids))
        ret[name]['flags'] = (ref>np.minimum(C['ref_limit'],C['floor']*errors(rows,keys,ids))).sum(0).tolist()
    return ret


def q2(rows):
    ret = {}
    N = C['meshes']
    gaps = [f'gap/{n}' for n in N]
    ret['gap'] = summary(errors(rows,gaps,list(range(C['cases']))))
    for r in C['widths']:
        for m in C['methods']:
            keys = [f'mesh/{r}/{m}/{n}' for n in N]
            ids = valid(rows,keys)
            y = errors(rows,keys,ids)
            a = fit(1/np.array(N),y)
            a['ref_flags'] = (errors(rows,gaps,ids)>np.minimum(C['ref_limit'],C['floor']*y)).sum(0).tolist()
            a['flat'] = bool(a['ci'][0] is not None and max(abs(np.array(a['ci'])))<=C['flat'])
            ret[f'{r}/{m}']=a
    return ret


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
        x = np.array(Q[:-1])**2
        rec = d[f'quad/{r}']
        a = fit(x,np.array(rec['finest']).T[ids])
        a.update(ids=ids,consecutive=summary(np.array(rec['consecutive']).T[ids]))
        if ids:
            s = med(np.array(d[f'{r}/LSPG/tight']['contaminant'][C['steps'].index(C['quad_steps'])])[ids])
            a.update(noise=s,small=(np.array(a['median'])<=max(NOISE_FLOOR,C['qual']*s)).tolist())
        ret[r]=a
    return ret


def q1_self(rows):
    """Registered comparison. Parseval with the Hermitian half-plane weights."""
    def norm(f):
        power = abs(f)**2
        return np.sqrt(power.sum((-3,-2,-1))+power[...,1:-1].sum((-3,-2,-1)))
    out = {}
    with np.load('runs/vclassical/archive/output/fields.npz') as data:
        for name,grid in [('time',C['fom_time']),('fdTime',C['fd_time'])]:
            values = []
            for i in range(C['cases']):
                rr = [rows[f'{name}/{s}/{i}'] for s in grid]
                scale = norm(data[rr[0]['ref']][0])
                u = [data[r['field']][1:] for r in rr]
                values.append([norm(a-b).max()/scale for a,b in zip(u,u[1:])])
            out[name] = fit(C['T']/np.array(grid[:-1]),np.array(values))
    return out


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
        e = np.array([[r['scores'][1:] if r['scores'] else [np.inf]*C['train_outputs'] for r in reps] for reps in bycase])
        diff = np.ptp(e[np.isfinite(e).all((1,2))],axis=1)
        E.append(np.median(e,axis=1))
        records[name] = dict(time=summary(t[:,None]),failures=failures,missing=missing,
                             rep_gap=diff.max() if diff.size else None)
    times = np.median(np.stack(T,axis=1)[ids],axis=1)
    out = dict(configurations=records)
    for win,stride in [('dense',1),('outputs',4)]:
        err = np.stack(E,axis=1)[:,:,stride-1::stride].max(axis=2)
        md,mx = np.median(err[ids],axis=1),err[ids].max(axis=1)
        choices = {}
        for j,name in enumerate(names):
            d = records[name]
            d[win]=dict(median=md[0,j],worst=mx[0,j],outliers=int((err[:,j]>C['outlier']*md[0,j]).sum()),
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
                                        for arm in ('FD','PS')}
                    matches_[metric]=res
            choices[r] = dict(model=key,choices=matches_)
        out[win]=choices
    return out


def extended_floors(jobs):
    from plan import anchor_levels
    rows,table = selfconv.extension(jobs)
    out = {}
    for m in C['methods']:
        ids = valid(rows,[f'run/{r}/{m}/{s}/{l}' for r in C['widths'] for s,l in anchor_levels])
        anchors = []
        for r in C['widths']:
            y = errors(rows,[f'run/{r}/{m}/{s}/{l}' for s,l in anchor_levels[:2]],ids)
            if ids:
                delta = abs(np.diff(med(y))[0])
                dist,solver = med(table[f'{r}/{m}'][ids])
                floor = med(y)[1]
                anchors.append(dict(r=r,delta=delta/floor,dist=dist/floor,solver=solver/floor,
                                    converged=max(delta,dist,solver)<C['floor']*floor))
        f = fit(C['widths'],errors(rows,[f'run/{r}/{m}/{anchor_levels[1][0]}/tight' for r in C['widths']],ids))
        f.update(anchors=anchors,ids=ids)
        out[m]=f
    paired = sorted(set(out['GAL']['ids'])&set(out['LSPG']['ids']))
    shared = {}
    for m in C['methods']:
        shared[m] = summary(errors(rows,[f'run/{r}/{m}/{anchor_levels[1][0]}/tight' for r in C['widths']],paired))
    failed = {k:dict(failed=v['failed'],max_stat=v['max_stat']) for k,v in rows.items() if not v['valid']}
    return dict(shared=shared,failed=failed,steps=[s for s,l in anchor_levels[:2]],results=out,distances={k:v.tolist() for k,v in table.items()})

def rejected(a):
    d = Path('runs')/a
    root = d/'archive'
    job,name,part,status,code,secs,tres,wd = (d/'accounting.psv').read_text().strip().split('|')
    assert name=='n2_'+a and status=='FAILED' and part=='gpu' and 'gres/gpu=1' in tres
    assert (d/'deleted').read_text().strip()==job+' '+wd
    prov = accept.manifest(root/'MANIFEST.sha256')
    for p,h in accept.manifest(d/'TRANSFER.sha256').items():
        if (root/p).exists():
            assert accept.sha(root/p)==h
        else:
            assert prov[p[2:]]==h
    err = (root/'logs'/f'{job}.err').read_text()
    log = (root/'logs'/f'{job}.out').read_text()
    assert "FileNotFoundError: [Errno 2] No such file or directory: 'output/bank.npz'" in err
    assert "jax_backend=gpu" in log and 'ALL-DONE' not in log
    return dict(attempt=a,job=job,seconds=int(secs),gpu=log.splitlines()[1],
                commit=(root/'COMMIT.txt').read_text().strip(),transfer=accept.sha(d/'TRANSFER.sha256'))

def main():
    jobs,inventory = {},{}
    for a in ['vclassical','vtrain','vspan','vscale','vmatch','vflora2','vflorb2','vflorc2','vflord2']:
        proof,res = accept.verify(a)
        assert proof==accept.load(Path(f'checks/accept-{a}.json'))
        inventory[res['task']],jobs[res['task']] = proof,res
    assert all(jobs['classical']['parameters']==j['parameters'] for j in jobs.values())
    assert inventory['train']['gate']['hashes']['bank.npz']==accept.sha(Path('frozen.npz'))
    for a in ['train','span']:
        with np.load('frozen.npz') as f,np.load(f'runs/v{a}/archive/output/bank.npz') as b:
            assert set(f.files)==set(b.files)
            for k in f.files:
                assert np.array_equal(f[k],b[k])
    A,R = jobs['classical']['rows'],jobs['span']['rows']
    repeat = max(abs(np.array(A[f'timeGap/{i}']['scores'])-R[f"gap/{C['ref_grid']}/{i}"]['scores']).max()
                 for i in range(C['cases']))
    assert repeat<C['gate_atol']
    D = selfconv.calculate(jobs['span'])
    physical = selfconv.cross_check(jobs['span'],D)
    Path('checks/selfconv.json').write_text(json.dumps(dict(source=inventory['span']['manifest'],cases=D),
                                                       sort_keys=True,allow_nan=False)+'\n')
    orders,floors = q34(R,D)
    failures = [rejected("vflor"+x) for x in "abcd"]
    seconds = sum(z["seconds"] for z in failures)+sum(rec['seconds'] for rec in inventory.values())
    assert seconds<=3600*C['gpu_hours']
    smoke = json.loads(Path('checks/smoke.log').read_text().splitlines()[-1])
    for proof in inventory.values():
        proof['affinity']=(Path('runs')/proof['attempt']/'archive/logs'/f"{proof['job']}.err").read_text().count('hwloc_set_cpubind')
    training = jobs['train']['meta'].copy()
    training.pop('training')
    pilot = accept.load(Path('../checks/fits.json'))
    results = dict(config=C,target=.001,rejected=failures,inventory=inventory,smoke=smoke,hours=seconds/3600,repeat=repeat,physical=physical,
                   meta=jobs['span']['meta']['bank'],train=training,
                   newton=jobs['classical']['meta']['max_newton_residual'],
                   quadrature=QUAD,noise_floor=NOISE_FLOOR,q1_self=q1_self(A),
                   q1=q1(A),q2=q2(R),q3=orders,q4registered=floors,extension=extended_floors(jobs),q4=floors,q5=scale(jobs['scale']['rows']),q6=q6(R,D),
                   match=matches(jobs['match']['rows']),pilot=dict(config=pilot['config'],floor=pilot['q4']['GAL'],spectral=pilot['q5']['PS/mesh']['stages']['total']))
    results["q4"]=results["extension"]["results"]
    results["failed_span"]={k:v["failed"] for k,v in R.items() if not v["valid"]}
    Path('checks/fits.json').write_text(json.dumps(clean(results),indent=1,sort_keys=True,allow_nan=False)+'\n')
    print('Fitted',seconds,'GPU-seconds, source and gate hashes rechecked')

if __name__=='__main__':
    main()
