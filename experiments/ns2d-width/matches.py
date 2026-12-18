"""Paired fits for the registered 2D study. Adapted from conv-complexity/fits.py."""
import json
import math
import numpy as np
from pathlib import Path
import accept
from plan import C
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


