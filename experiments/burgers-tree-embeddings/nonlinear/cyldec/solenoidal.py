"""Linear polynomial constraints for a trained divergence-free complement.

These are architectural constraints, not a learned model. A future decoder and
POD control are trained on coordinates in the same admissible coefficient space.
"""
import numpy as np
from numpy.polynomial import legendre as L

def table(x,q,derivative=False):
    eye=np.eye(q)*np.sqrt(2*np.arange(q)+1)[None]
    if derivative:eye=2*L.legder(eye,axis=0)
    return L.legvander(2*np.asarray(x)-1,len(eye)-1)@eye

def complement(q=8,base=4,aspect=(2.2/16,.41/3)):
    """Orthonormal curl bubbles orthogonal to every low tensor velocity mode.

Streamfunctions vanish on every face. Their curls therefore have zero normal
trace and zero divergence. The nullspace removes overlap with low tensor modes.
"""
    x,w=L.leggauss(2*q);x=(x+1)/2;w=w/2
    v=table(x,q);b=table(x,q-2);d=table(x,q-2,True)
    bub=x*(1-x);db=1-2*x
    f=bub[:,None]*b;df=db[:,None]*b+bub[:,None]*d
    c=v.T@(w[:,None]*f);dc=v.T@(w[:,None]*df)
    # Fixed root aspect, normalized by geometric mean. All levels have this ratio.
    hx,hy=aspect;rx=np.sqrt(hx/hy);ry=np.sqrt(hy/hx)
    fields=np.stack([rx*np.einsum('ia,jb->ijab',c,dc),-ry*np.einsum('ia,jb->ijab',dc,c)]).reshape(2*q*q,-1)
    low=np.zeros((2,q,q),bool);low[:,:base,:base]=True
    _,s,vh=np.linalg.svd(fields[low.ravel()],full_matrices=True)
    rank=int(np.sum(s>1e-11*s[0]));null=vh[rank:].T
    cand=fields@null;u,s,_=np.linalg.svd(cand,full_matrices=False)
    E=u[:,s>1e-11*s[0]]
    # Fix arbitrary SVD signs for deterministic coefficient storage.
    for i in range(E.shape[1]):
        if E[np.argmax(abs(E[:,i])),i]<0:E[:,i]*=-1
    return E,dict(output_order=q,base_order=base,bubble_count=fields.shape[1],low_constraint_rank=rank,complement_dimension=E.shape[1],
                  low_overlap=float(np.max(abs(E[low.ravel()]))),orthogonality=float(np.max(abs(E.T@E-np.eye(E.shape[1])))))

if __name__=='__main__':
    for q in (6,8,10):print(complement(q)[1])
