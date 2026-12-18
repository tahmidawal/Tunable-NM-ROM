"""Synthetic paired draws with an arbitrary multiplicative case effect."""
import numpy as np
from analyze import fit,window
rng = np.random.default_rng(20261211)
draws = rng.integers(0,4,(2000,4))
x = np.array([16,64,256,1024])
for power in (0.,.5,1.1):
    y = x[:,None]**power*np.array([.2,4.,3.,5.])
    np.testing.assert_allclose(fit(x,y,draws),[power]*3,atol=1e-12)
assert window([1,2,3,4],{1:.2,2:.8,3:1,4:.9})==([2,3,4],True)
assert window([1,2,3,4],{1:.7,2:.6,3:1,4:.9})==([2,3,4],False)
print('paired bootstrap and suffix checks passed')
