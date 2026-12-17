"""Envelope check for a single axis of the tensor quadrature."""
import numpy as np
from plan import C
for q in (C['quadrature'][-1],96):
    x,w = np.polynomial.legendre.leggauss(q)
    v = np.exp(1j*np.pi*np.outer(np.arange(1,3*C['band']+1),x+1))@(w/2)
    print(q,'max nonconstant integral',abs(v).max(),'at',abs(v).argmax()+1)
assert abs(v).max()<1e-12
