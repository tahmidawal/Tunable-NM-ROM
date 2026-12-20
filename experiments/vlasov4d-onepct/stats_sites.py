"""Per-query cost envelopes, restricted to development-frozen and test-qualified settings."""
import numpy as np
from pathlib import Path
import json,sys
import audit

B,SEED=2000,20261211
ROMS=['Full','Sample','POD']
MODES=('state','common','dense')
def compute(r):
    rng=np.random.default_rng(SEED)
    case=rng.integers(24,size=(B,24))
    draws={}
    for b in (1,2,8,64):
        repeats=5 if b>=8 else 3
        groups=max(1,24//b)
        picks=rng.integers(repeats,size=(B,repeats,groups))
        draws[b]=(picks,case[:,:groups]//b)
    data=r['times']
    boot={}
    all_modes={}
    for m in MODES:
        times={k:q for k,q in data.items() if q['mode']==m and q['peak']<=.01}
        for k,q in times.items():
            idx,grp=draws[q['batch']]
            t=np.asarray(q['timing'])
            inner=np.median(t[idx,grp[:,None,:]],axis=1)
            boot[k]=np.median(inner,axis=1)
        result={}
        for b in (1,2,8,64,0):
            sub={k:q for k,q in times.items() if b==0 or q['batch']==b}
            groups={}
            for meth in ('Grid',*ROMS,'Real','FFT','Delta','FFT4','Delta4'):
                choices=[k for k,q in sub.items() if (q['spec'][0] not in ROMS if meth=='Grid' else q['spec'][0]==meth)]
                if choices:groups[meth]=choices
            part={}
            for meth,choices in groups.items():
                key=min(choices,key=lambda k:sub[k]['ms'])
                q=sub[key]
                ans=dict(key=key,**{v:q[v] for v in ('spec','batch','steps','ms','med','peak')})
                if 'Grid' in groups:
                    ratio=part.get('Grid',q)['ms']/q['ms']
                    z=np.min([boot[k] for k in groups['Grid']],axis=0)/np.min([boot[k] for k in choices],axis=0)
                    ans.update(ratio=ratio,ci=np.quantile(z,[.025,.975]))
                    if meth in ROMS:
                        ans['setup']=r['cost']['pod' if meth=='POD' else 'full']+r['build'][meth]
                        if ratio>1:
                            ans['pay']=int(np.ceil(1000*ans['setup']/(part['Grid']['ms']-q['ms'])))
                part[meth]=ans
            result[str(b)]=part
        all_modes[m]=result
    return all_modes

if __name__=='__main__':
    res={}
    for f in sorted(Path('runs').glob('y*T*/output/result.json'),key=lambda f:('yRT' in str(f),str(f))):
        tag=f.parents[1].name
        if not Path('checks',tag+'.json').exists():continue
        r=json.loads(f.read_text())
        a=compute(r)
        res[tag.replace('yRT','R').replace('yT','')]=a
        print(tag,{k:round(q.get('ratio',-1),3) for k,q in a['dense']['0'].items()})
    audit.write('sites_stats',dict(B=B,seed=SEED,cells=res),'--check' in sys.argv)
