import json, numpy as np, sys
L='/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-vlasov4d-large/experiments/vlasov4d-large'
d=json.load(open(L+'/runs/match/output/result.json'))
rows=d['rows']; keys=list(rows[0]['results'].keys())
C=len(rows)
# per case: median over reps of total time; peak score over dense (all 24) and output (every 4th)
def stats(key):
    t=[];ed=[];eo=[]
    for r in rows:
        x=r['results'][key]
        times=np.array(x['times']); t.append(np.median(times[:,0]))
        s=np.array(x['scores'])  # reps x 24
        assert np.allclose(s, s[0]), key
        s=s[0]; ed.append(s.max()); 
        eo.append(s[3::4].max())
    return np.array(t),np.array(ed),np.array(eo)
S={k:stats(k) for k in keys}
print('nscores', len(rows[0]['results']['w64_80_96_1152']['scores'][0]))
def select(idx, bank, win, menu):
    tb,edb,eob=S[bank]; e_b=(edb if win=='dense' else eob)[idx]
    mb,wb=np.median(e_b),e_b.max()
    best=None
    for k in sorted(keys):
        if k.startswith('w'): continue
        if menu=='grid' and not k.startswith('fft') and not k.startswith('fd'): continue
        t,ed,eo=S[k]; e=(ed if win=='dense' else eo)[idx]
        if np.median(e)<=mb and e.max()<=wb:
            tm=np.median(t[idx])
            if best is None or tm<best[0]: best=(tm,k)
    return best, np.median(tb[idx]), mb, wb
idx=np.arange(C)
for bank in ['w32_80_96_1152','w48_80_96_1152','w64_80_96_1152']:
  for win in ['dense','output']:
    for menu in ['all','grid']:
        best,tb,mb,wb=select(idx,bank,win,menu)
        rng=np.random.Generator(np.random.PCG64(20261211))
        rat=[]
        for b in range(2000):
            ii=rng.integers(0,C,C)
            bb,tbb,_,_=select(ii,bank,win,menu)
            if bb: rat.append(bb[0]/tbb)
        print(bank,win,menu,'bank ms %.2f med %.5f%% worst %.5f%%'%(tb*1e3,mb*100,wb*100),best[1],'%.2f ms'%(best[0]*1e3),'ratio %.4f'%(best[0]/tb),'CI',np.percentile(rat,[2.5,97.5]).round(4),'n',len(rat))
for k in ['fourth_80_96_144','fft_64_88_288','linear_80_96_1152','fft_64_80_576']:
    t,ed,eo=S[k]; print(k, '%.3f ms'%(np.median(t)*1e3), '%.5f%% %.5f%%'%(np.median(ed)*100, ed.max()*100))
