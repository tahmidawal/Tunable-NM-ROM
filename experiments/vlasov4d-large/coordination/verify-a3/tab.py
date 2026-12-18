import json,numpy as np
R='/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-vlasov4d-large/experiments/vlasov4d-large/v2/'
r=json.load(open(R+'runs/a3time/output/result.json'))
keys=sorted(r['rows'][0]['results'])
T=np.array([[c['results'][k]['times'] for k in keys] for c in r['rows']])*1000  # case,key,rep,stage
E=np.array([[c['results'][k]['scores'][0] for k in keys] for c in r['rows']])
t=np.median(T,2) # case,key,stage
B=2000
ids=np.vstack([np.arange(6),np.random.default_rng(20261211).integers(0,6,size=(B,6))])
med=np.median(t[ids],1) # boot,key,stage
for window,s0,st in [('dense',0,1),('output',3,4)]:
  peak=E[:,:,s0::st].max(2)
  boot=peak[ids]; em=np.median(boot,1); ew=boot.max(1)
  tg=keys.index('w16_112_128_48')
  print('==',window,'target w16 ms %.2f med %.4g worst %.4g'%(med[0,tg,0],em[0,tg],ew[0,tg]))
  for menu,meth in [('nonlinear',('fft','real','fd','delta')),('inclusive',('fft','real','fd','delta','linear','fourth')),('original',('fft','real','fd','linear','fourth'))]:
    elig=np.array([k.split('_')[0] in meth for k in keys])
    ok=elig[None]&(em<=em[:,[tg]])&(ew<=ew[:,[tg]])
    best=np.argmin(np.where(ok,med[:,:,0],np.inf),1)
    ratio=med[np.arange(B+1),best,0]/med[:,tg,0]
    from collections import Counter
    c=Counter(keys[b] for b in best[1:])
    print(menu,keys[best[0]],'%.2f ms'%med[0,best[0],0],'ratio %.4f [%.3f,%.3f]'%(ratio[0],*np.percentile(ratio[1:],[2.5,97.5])),c.most_common(4))
  if window=='dense':
    print('key  total enc solve dec | median worst ok?')
    for j,k in enumerate(keys):
      if k.split('_')[0] in ('delta','fft','real'):
        ok=em[0,j]<=em[0,tg] and ew[0,j]<=ew[0,tg]
        print('%-18s %7.1f %6.1f %7.1f %7.1f | %.4g %.4g %s'%(k,*med[0,j],em[0,j],ew[0,j],'OK' if ok else ''))
