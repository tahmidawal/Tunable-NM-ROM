"""Minimal affine moments plus a full locally solenoidal learned field.

Unlike round one, the learned part may change normal traces and replaces the
quadratic polynomial coefficients. A manifold pressure projection must couple
those traces; projecting pressure only onto the fixed part is invalid here.
This module is NumPy-only and never opens data on import.
"""
import numpy as np
from solenoidal import table

def basis(q,aspect=(2.2/16,.41/3)):
    x,w=np.polynomial.legendre.leggauss(2*q);x=(x+1)/2;w=w/2
    B=table(x,q);d=B.T@(w[:,None]*table(x,q,True));eye=np.eye(q)
    hx,hy=aspect
    divergence=np.concatenate([np.kron(d/hx,eye),np.kron(eye,d/hy)],axis=1)
    F=np.zeros((2*q*q,5));F[0,0]=1.;F[q*q,1]=1.
    F[q,2]=hx;F[q*q+1,2]=-hy;F[:,2]/=np.linalg.norm(F[:,2])
    F[1,3]=1.;F[q*q+q,4]=1.
    constraints=np.concatenate([divergence,F.T],axis=0)
    _,s,vh=np.linalg.svd(constraints,full_matrices=True)
    rank=int(np.sum(s>1e-11*s[0]));E=vh[rank:].T.copy()
    for j in range(E.shape[1]):
        if E[np.argmax(abs(E[:,j])),j]<0:E[:,j]*=-1
    assert np.max(abs(F.T@F-np.eye(5)))<1e-12
    assert np.max(abs(F.T@E))<1e-12
    assert np.max(abs(divergence@F))<1e-10
    assert np.max(abs(divergence@E))<1e-10
    return F,E,dict(q=q,fixed_moments=5,learnable_dimension=E.shape[1],
        divergence_max=float(np.max(abs(divergence@E))),orthogonality_max=float(np.max(abs(E.T@E-np.eye(E.shape[1])))),
        normal_trace_constraint=False,mean_preserving=True,pointwise_local_divergence_free=True)

if __name__=='__main__':
    for q in (6,8):print(basis(q)[2])
