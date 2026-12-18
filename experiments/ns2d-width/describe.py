"""A2, development only. No call from selection or training."""
from pathlib import Path
import numpy as np
from audit import uv,norm,reference_parts
from accept import load
from matches import summary,ci,draws,med
from analyze import Cases,R
from plan import C

def contrast(y):
    def ratio(a):
        return a[..., -1]/a[...,0]
    return dict(value=ratio(med(y)),ci=ci(ratio(np.median(y[draws(len(y))],axis=1))))

def describe(proofs):
    answer={}
    for bank,p in proofs.items():
        root=Path('runs')/p['attempt']/'archive'
        res=load(root/'output/result.json')
        assert res['task']==bank and bank in ('original','refit')
        states=Cases(res)
        rec={}
        for test in ['active','full']:
            key=test+'/{r}/GAL/640/tight'
            d=states.differences(key,'best/{r}')
            rec[test]=dict(error=contrast(states.scores(key)),drift=contrast(d[:,:,1]))
        answer[bank]=rec
        if bank=='refit':
            # The checkpoint is new but the frequency set is unchanged.
            with np.load(root/'output/bank.npz') as net,np.load(root/'frozen.npz') as original:
                k=net['k']
                assert np.array_equal(k,original['k'])
            peak=[]
            gaps=[]
            with np.load(root/'output/fields.npz') as fields:
                for i in range(states.n):
                    w=fields[f'ref/{i}']
                    _,rem,den=reference_parts(w,k,C['output'])
                    h=w.shape[1]//2
                    x=np.abs(np.arange(-h,h+1))[:,None]
                    y=np.arange(w.shape[2])[None,:]
                    keep=np.maximum(8*x,y)<C['output']//2
                    outside=(x>C['band'][0])|(y>C['band'][1])
                    vel=uv(w)*keep
                    tail=norm(vel*outside)/norm(vel)[0]
                    gaps.append(np.max(abs(tail-rem/den)))
                    peak.append(tail[1:].max())
            assert max(gaps)<C['gate_atol']
            assert np.all(states.scores('best/{r}')>=np.array(peak)[:,None]-C['gate_atol'])
            answer['omitted']=dict(**summary(np.array(peak)[:,None]),gap=max(gaps))
    return answer
