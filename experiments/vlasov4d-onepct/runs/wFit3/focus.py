"""Bracket both cold-beam minima on a shared product menu."""
import jax
import jax.numpy as j
import numpy as np
import study as s

SPLITS=(s.SIDES[:3],s.SIDES[3:6],s.SIDES[6:8],s.SIDES[8:])


def options(n,base,arms):
    cells=[(a,x,v,t) for a in arms for x in (52,56,60,64,72,76,80)
           for v in (96,104,108,112,116,120,128) for t in (4,8)]
    return list(dict.fromkeys(base+cells))


def screen(invoke,y,n,evidence):
    # Fail-fast is used solely to exclude certain misses. No reported timing.
    _,f,_,_=invoke()
    score=[]
    raw=[]
    truth=[]
    F=s.eq('N',n)
    for i in range(len(f)):
        z=f[i]
        ref=s.lift('N',y[i],n,n)
        e,b=s.scores(z,ref,F)
        score.append(jax.device_get((e,b)))
        if 'truth' not in evidence:
            truth.append(np.asarray(ref[::n//4,::n//4,::n//8,::n//8]))
        raw.append(np.asarray(z[::n//4,::n//4,::n//8,::n//8]))
        del ref,z
    if truth: evidence['truth']=np.stack(truth)
    e,b=map(np.stack,zip(*score))
    if np.max(e[:,0])<=.01: return None
    ref=evidence['truth']
    def norm(a): return np.linalg.norm(a.reshape(len(a),-1),axis=1)
    raw=np.stack(raw)
    sample=norm(raw-ref)/norm(ref-np.asarray(F)[::n//8,::n//8])
    return dict(error=e,sample_score=sample),raw,b
