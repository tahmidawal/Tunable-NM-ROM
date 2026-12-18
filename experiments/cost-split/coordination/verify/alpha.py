import json, numpy as np, sys
R='/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-cost-split/experiments/cost-split/runs/'
def go(a,base,d):
    r=json.load(open(R+a+'/archive/output/result.json'))
    rows={(x['method'],x['side']):x for x in r['rows']}
    sizes=sorted({L for _,L in rows})
    def percase(m,L,fn,part):
        x=rows[(m,L)]; out=[]
        for c in range(4):
            out.append(np.median([fn(q['seconds']) for q in x['runs'] if q['case']==c and q['part']==part]))
        return np.array(out)
    tb={L:np.median(percase(base,L,lambda s:s['total'],'total')) for L in sizes}
    speed={L:L**d/tb[L] for L in sizes}; peak=max(speed.values())
    win=[]
    for L in reversed(sizes):
        if speed[L]<0.7*peak: break
        win.insert(0,L)
    print(a,'speed frac',{L:round(speed[L]/peak,3) for L in sizes},'window',win)
    rng=np.random.default_rng(20261211); draws=rng.integers(0,4,(2000,4))
    x=np.log(np.array(win,float)**d); xc=x-x.mean()
    for name,m,fn,part in [('march','Model',lambda s:s['solve'],'split'),('I/O','Model',lambda s:s['encode']+s['decode'],'split'),
                           ('decode','Model',lambda s:s['decode'],'split'),('total','Model',lambda s:s['total'],'total'),(base,base,lambda s:s['total'],'total')]:
        Y=np.array([percase(m,L,fn,part) for L in win])  # side x case
        a0=np.log(np.median(Y,axis=1))@xc/(xc@xc)
        al=[np.log(np.median(Y[:,dr],axis=1))@xc/(xc@xc) for dr in draws]
        print(f'  {name:8s} alpha={a0:.4f} CI=[{np.percentile(al,2.5):.4f},{np.percentile(al,97.5):.4f}]')
go('b2_1','CC',2); go('landau_1','Strang',4); go('easy_1','CNAB2',2); go('shear_1','CNAB2',2)
