"""Small numerical checks of the case bootstrap, independent of production output."""
import numpy as np
import fits as F

x = np.array([.01,.005,.0025,.00125])
y = np.arange(1.,9.)[:,None]*x[None,:]**2
assert abs(F.fit(x,y)["slope"]-2) < 1e-12
assert F.fit(x,[])["slope"] is None
assert F.fit(x,y[:1])["slope"] is None
s = np.zeros((8,5))
s[:4,1:4] = 1.
s[4:,0] = y[4:,0]*.09
f = F.fit(x,y,s)
assert 0<f["short"]<1 and f["slope"] is None
# Compare the vectorized qualification to an independent bootstrap loop.
steps=[]
for idx in F.sample(len(y)):
    d,c = np.median(y[idx],0),np.median(s[idx],0)
    ok = [i for i in range(len(x)) if d[i]>=10*max(c[i],c[i+1])]
    if len(ok)>=2:
        steps.append(F.slope(x[ok],d[ok]))
assert abs(f["short"] - (1-len(steps)/F.B))<1e-12
s[:] = 0
s[:,3] = 1
f = F.fit(x,y,s)
assert f["ok"]==[True,True,False,False] and np.allclose(f["ci"],[2.,2.])
print("bootstrap and both endpoint gates passed")
