"""Brute-force check of paired re-selection including ties and absent matches."""
import numpy as np
from fits2 import choose, scale, read


def check():
    ids=["fd","fft","other"]
    t=np.array([[5,7,4],[2,4,1],[3,2,1],[8,3,3],[1,2,5]],float)
    e=np.array([[.1,.2,.4],[.5,.2,.7],[.6,.4,.5],[.1,.2,.3],[.3,.5,.6]])
    w=e+np.array([.4,.1,.3])
    t0=np.arange(1.,6.)
    e0=np.ones(len(t))*.3
    w0=np.ones(len(t))*.45
    result=choose(ids,t,e,w,t0,e0,w0)
    for name,row in result.items():
        winners=[]
        for i in range(len(t)):
            valid=[j for j in range(len(ids))
                   if (name=='worst' or e[i,j]<=e0[i]) and (name=='median' or w[i,j]<=w0[i])]
            winners.append(min(valid,key=lambda j:(t[i,j],ids[j])) if valid else None)
        z=winners[0]
        assert ids[z]==row['winner'] and t[0,z]/t0[0]==row['ratio']
        assert winners[1:].count(None)==row['unmatched']>0
        ratios=[t[i,j]/t0[i] for i,j in enumerate(winners) if i and j is not None]
        np.testing.assert_allclose(row['ci'],np.percentile(ratios,[2.5,97.5]))
    miss=choose(ids,t,e,w,t0,e0*0,w0*0)['both']
    assert miss["ratio"] is None and miss["ci"]==[None,None] and not miss["win"]
    # A low cost per point below a gap in the plateau must not join the fit.
    r=read('scaleL')[0]
    for key,v in r["rows"][0]["times"].items():
        if key.startswith("fft_"):
            n=int(key.split("_")[1])
            for pair in v:
                pair[0]=float((10 if n==80 else 1)*n**4)
    s=scale(r)
    assert list(s['paths']['fft']['fit_N'])==[96,112,128]
    assert abs(s['paths']['fft']['slope']-1)<1e-12
    print("reselection, missing matches and contiguous saturation checks passed")


if __name__=="__main__":
    check()
