"""Synthetic tests only, no physical case generation."""
import numpy as np
from fits import front, common, rate

rng = np.random.default_rng(20261211)
e = rng.integers(1,15,(2001,12)).astype(float)
cost = rng.integers(1,15,e.shape).astype(float)
valid = np.arange(12)%3 != 1
stats, (_,_,_,_,mask) = front(e,cost,valid)
for i in range(len(e)):
    ids = sorted(np.where(valid)[0], key=lambda k:(cost[i,k],e[i,k],k))
    selected = []
    for k in ids:
        if not selected or e[i,k]<e[i,selected[-1]]:
            selected.append(k)
    assert set(selected) == set(np.flatnonzero(mask[i]))
    if i==0:
        assert selected==stats["indices"]
x = np.tile([.1,.05,.025],(2001,1))
s,mm = front(x,1/x**2,np.ones(3,bool))
assert np.isclose(s["factor"]["point"],4) and not s["factor"]["missing"]
s,ff = front(x,1/x,np.ones(3,bool))
over = common(mm,ff)
assert over["model"]["point"]==4 and over["full"]["point"]==2
s,_ = front(x,x,np.ones(3,bool))
assert s["indices"]==[2] and s["factor"]["point"] is None
s,_ = front(x,0*x,np.ones(3,bool))
assert not s["indices"] and s["slope"]["point"] is None
assert np.allclose(rate(np.array([1.,2.,4.]),x,np.ones_like(x,bool)),1.)
print("Pareto, paired overlap, width, tie and no-fit checks passed")
# A1. A small improvement is skipped, then the cumulative change can qualify.
near = np.tile([.1,.0991,.0985,.097,.02],(3,1))
s, (_,_,_,_,take) = front(near,1/near,np.ones(5,bool),np.array([0.,.001,.05]))
assert s["indices"]==[0,2,3,4]
assert np.flatnonzero(take[1]).tolist()==[0,3,4]
assert np.flatnonzero(take[2]).tolist()==[0]
assert s["factor"]["missing"]==1
print("A1 successive retained-point checks passed")
t = common(mm,ff,True)
assert t["start"]==.05 and t["model"]["point"]==4 and t["full"]["point"]==2
np.testing.assert_allclose(t["model"]["seconds"],[400,1600])
print("A2 discrete halving and price checks passed")
