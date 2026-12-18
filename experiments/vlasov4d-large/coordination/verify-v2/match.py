import json,numpy as np
d=json.load(open('/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-vlasov4d-large/experiments/vlasov4d-large/v2/runs/v2ma/output/result.json'))
rows=d['rows'];keys=list(rows[0]['results'])
T={};E={};Eo={}
for k in keys:
    T[k]=np.array([np.median(np.array(r['results'][k]['times'])[:,0]) for r in rows])
    s=np.array([r['results'][k]['scores'][0] for r in rows])
    E[k]=s.max(1); Eo[k]=s[:,[3,7]].max(1)
bank='w16_112_128_48'; cls=[k for k in keys if not k.startswith('w')]
nonlin=[k for k in cls if not k.startswith(('linear','fourth'))]
def pick(idx,EE,menu,crit='joint'):
    bm=np.median(EE[bank][idx]); bw=EE[bank][idx].max()
    ok=[k for k in menu if (crit in('med','joint') and np.median(EE[k][idx])<=bm or crit=='worst') and (crit in('worst','joint') and EE[k][idx].max()<=bw or crit=='med')]
    if not ok: return None,np.nan
    best=min(ok,key=lambda k:(np.median(T[k][idx]),k))
    return best,np.median(T[best][idx])/np.median(T[bank][idx])
idx=np.arange(6)
for nm,EE in [('dense',E),('output',Eo)]:
    for crit in ['med','worst','joint']:
        print(nm,crit,pick(idx,EE,cls,crit))
rng=np.random.default_rng(20261211)
R=[];W=[];miss=0
for b in range(2000):
    i=rng.integers(0,6,6)
    w,r=pick(i,E,cls)
    if w is None: miss+=1
    else: R.append(r);W.append(w)
print('boot dense joint',np.percentile(R,[2.5,97.5]),'misses',miss,{w:W.count(w) for w in set(W)})
print('bank median ms',np.median(T[bank])*1e3,'real80 ms',np.median(T['real_80_128_8'])*1e3)
# robustness: hypothetical classical cost reductions
for f in [0.85,0.75,0.6]:
    print('if classical cost x',f,'ratio',f*np.median(T['real_80_128_8'])/np.median(T[bank]))
