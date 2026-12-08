"""Eight fixed pressure coordinates plus a full locally solenoidal learned field.

Unlike round one, the learned part replaces quadratic coefficients and may
change higher normal traces. Its complete-face degree-one flux moments vanish.
Coarse/fine faces need the counted subface extensions in r2_interfaces.py;
the solver verifies the actual projected pressure kernel on each tree.
This module is NumPy-only and never opens data on import.
"""
import numpy as np
from solenoidal import table

def basis(q,aspect=(2.2/16,.41/3),completion=True):
    x,w=np.polynomial.legendre.leggauss(2*q);x=(x+1)/2;w=w/2
    B=table(x,q);d=B.T@(w[:,None]*table(x,q,True));eye=np.eye(q)
    hx,hy=aspect
    divergence=np.concatenate([np.kron(d/hx,eye),np.kron(eye,d/hy)],axis=1)
    # Pressure tests have degree one on a complete leaf face. Preserve their
    # normal-flux moments; all higher traces and the interior remain learnable.
    trace=np.zeros((8,2*q*q));row=0
    for axis in (0,1):
        for side in (0.,1.):
            edge=table(np.array([side]),q)[0]
            for moment in (0,1):
                a=np.zeros((2,q,q))
                if axis==0:a[0,:,moment]=edge
                else:a[1,moment,:]=edge
                trace[row]=a.ravel();row+=1
    _,s,vh=np.linalg.svd(divergence,full_matrices=True)
    rank=int(np.sum(s>1e-11*s[0]));S=vh[rank:].T
    _,t,th=np.linalg.svd(trace@S,full_matrices=True)
    visible=int(np.sum(t>1e-11*t[0]));assert visible==7
    F=S@th[:visible].T;E=S@th[visible:].T
    for matrix in (F,E):
        for j in range(matrix.shape[1]):
            if matrix[np.argmax(abs(matrix[:,j])),j]<0:matrix[:,j]*=-1
    assert np.max(abs(F.T@F-np.eye(7)))<1e-12
    assert np.max(abs(F.T@E))<1e-12
    assert np.max(abs(divergence@F))<1e-10
    assert np.max(abs(divergence@E))<1e-10
    assert np.max(abs(trace@E))<1e-10
    assert np.max(abs(E[[0,q*q]]))<1e-12
    # The strictly solenoidal fixed space has spurious pressure modes for
    # central DG traces. The Riesz representative of the mean-divergence
    # functional completes it. Its divergence need not be pointwise constant.
    # It is orthogonal to the entire solenoidal space, hence to E and F.
    if completion:
        H=divergence.T[:,0].copy();H/=np.linalg.norm(H)
        assert np.max(abs(E.T@H))<1e-12 and np.max(abs(F.T@H))<1e-12
        F=np.column_stack([F,H])
    fixed=F.shape[1]
    return F,E,dict(q=q,fixed_moments=fixed,learnable_dimension=E.shape[1],
        divergence_max=float(np.max(abs(divergence@E))),orthogonality_max=float(np.max(abs(E.T@E-np.eye(E.shape[1])))),
        normal_trace_constraint="whole-face pressure moments only",low_trace_max=float(np.max(abs(trace@E))),mean_preserving=True,learned_pointwise_local_divergence_free=True,constant_divergence_completion=bool(completion))

if __name__=='__main__':
    for q in (6,8):print(basis(q)[2])
