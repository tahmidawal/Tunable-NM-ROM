"""Synthetic paired bootstrap and exclusion tests, without any production outcomes."""
import numpy as np
from fits import fit, C, draws, errors, valid, slope


def check():
    h = .5**np.arange(4)
    y = (np.arange(7)+1)[:,None]*h[None,:]**2
    clean = fit(h,y)
    np.testing.assert_allclose([clean['rate'],*clean['ci']],2)
    cont = np.zeros((7,5))
    cont[:,0] = .5
    cont[:3,-1] = .05
    cont[:,2] = .045
    ans = fit(h,y,cont)
    assert ans['used']==[False,True,False,True],ans
    samples = []
    for idx in draws(len(y)):
        e = np.median(y[idx],axis=0)
        c = np.median(cont[idx],axis=0)
        use = e>=C['qual']*np.maximum(c[:-1],c[1:])
        if sum(use)>=2:
            samples.append(slope(h[use],e[use]))
    assert 0<ans['short']<1 and abs(ans['short']-(1-len(samples)/C['bootstrap']))<1e-12
    np.testing.assert_allclose(ans['ci'],np.percentile(samples,[2.5,97.5]))
    assert fit(h,y,np.ones_like(cont))['rate'] is None
    assert fit(h,np.empty((0,len(h))))['rate'] is None
    rows = {f'{k}/{i}':dict(valid=i!=k,scores=[100.,k+i]) for k in [0,1] for i in range(3)}
    assert valid(rows,[0,1],3)==[2] and errors(rows,[0,1],[2]).tolist()==[[2,3]]
    print('Paired bootstrap matches scalar requalification. Insufficient draws',ans['short'])

if __name__=='__main__':
    check()

if __name__=='__main__':
    from fits import choose,saturation
    md = np.array([[.1,.3,.2],[.3,.1,.2],[.4,.3,.2]])
    t = np.array([[1,2,10]]*3)
    result = choose(list('abc'),t,[md],2,[True,True,False])
    assert result['unmatched']==1 and result['winner']=='a' and result['speedup']==.1 and result['ci']==[.2,.2]
    assert saturation([1,2,3,4],np.array([[4,4,9,16]]*3))['region']==[2,3,4]
    print('Verified paired reselection, unmatched draws and plateau boundaries')
