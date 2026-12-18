import json, numpy as np, sys
R='/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-cost-split/experiments/cost-split/runs/'
def load(a): return json.load(open(R+a+'/archive/output/result.json'))
def table(a):
    r=load(a); out={}
    for row in r['rows']:
        m,L=row['method'],row['side']
        per={}
        for run in row['runs']:
            per.setdefault((run['case'],run['part']),[]).append(run['seconds'])
        cm={}
        for (c,p),lst in per.items():
            for k in lst[0]:
                cm.setdefault((p,k),[]).append(np.median([s[k] for s in lst]))
        # io per rep: encode+decode
        io=[]
        for c in range(row['cases']):
            lst=per.get((c,'split'))
            if lst: io.append(np.median([s['encode']+s['decode'] for s in lst]))
        res={f'{p}.{k}':1e3*np.median(v) for (p,k),v in cm.items()}
        if io: res['io']=1e3*np.median(io)
        errs=[max(run['errors'][-r['plan']['panels'][r['panel'] if r['panel']!='fine' else 'hard']['outputs']:]) for run in row['runs'] if run['errors'] is not None and run['rep']==0 and run['part']=='total']
        res['err_med']=100*np.median(errs) if errs else None
        res['acc']=row.get('accepted')
        out[(m,L)]=res
    return r,out
for a in sys.argv[1:]:
    r,t=table(a)
    print('==',a,r['gpu'],r['jax_backend'])
    Lmax=max(L for _,L in t)
    for (m,L),v in sorted(t.items(),key=lambda x:(x[0][1],x[0][0])):
        if L in (Lmax,min(L for _,L in t)): print(m,L,{k:(round(x,4) if isinstance(x,float) else x) for k,x in v.items()})
