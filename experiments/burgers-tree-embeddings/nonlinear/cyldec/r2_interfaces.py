"""Minimal fixed trace extensions for any balanced coarse/fine interface.

The network is shared. A small analytic orthogonal projection enforces only
the pressure-visible subface moments at each leaf's actual finer faces. Every
added fixed coordinate is counted; learned modes are not mislabeled as fixed.
"""
import numpy as np
from solenoidal import table

def half_constraints(q,pattern):
    x,w=np.polynomial.legendre.leggauss(2*q);x=(x+1)/2;w=w/2;test=table(x,2);rows=[]
    for axis in (0,1):
        for side in (0,1):
            if not pattern&(1<<(2*axis+side)):continue
            edge=table(np.array([float(side)]),q)[0]
            for half in (0,1):
                cross=table((x+half)/2,q).T@((w/2)[:,None]*test)
                for moment in (0,1):
                    a=np.zeros((2,q,q))
                    if axis==0:a[0]=np.outer(edge,cross[:,moment])
                    else:a[1]=np.outer(cross[:,moment],edge)
                    rows.append(a.ravel())
    return np.stack(rows) if rows else np.zeros((0,2*q*q))

def make(q,F,E):
    D=E.shape[1];fixed=np.zeros((16,2*q*q,18));extra=np.zeros((16,D,8));null=np.zeros((16,D,D))
    counts=[];free=[];errors=[]
    for pattern in range(16):
        A=half_constraints(q,pattern)@E
        if not len(A):rank=0;vh=np.eye(D)
        else:
            _,s,vh=np.linalg.svd(A,full_matrices=True);rank=int(np.sum(s>1e-11*s[0]))
        assert rank<=8 and F.shape[1]+rank<=18
        G=vh[:rank].T.copy();V=vh[rank:].T.copy()
        for matrix in (G,V):
            for j in range(matrix.shape[1]):
                if matrix[np.argmax(abs(matrix[:,j])),j]<0:matrix[:,j]*=-1
        ff=np.concatenate([F,E@G],axis=1);n=ff.shape[1]
        assert np.max(abs(ff.T@ff-np.eye(n)))<1e-11
        assert np.max(abs(ff.T@(E@V)),initial=0.)<1e-11
        error=float(np.max(abs(A@V),initial=0.));assert error<1e-11
        fixed[pattern,:,:n]=ff;extra[pattern,:,:rank]=G;null[pattern,:,:D-rank]=V
        counts.append(n);free.append(D-rank);errors.append(error)
    return dict(F=fixed,G=extra,V=null,fixed_count=np.array(counts),free_count=np.array(free),
                base_fixed=F.shape[1],maximum_half_trace_error=max(errors),
                note='Fixed dimensions include the added subface moments. Remaining fields have zero actual pressure-visible traces on each supported face.')

def projected_pod(covariance,bank,k):
    """Optimal linear control in each identical constrained high-field space."""
    D=bank['G'].shape[1];out={}
    for level,C in covariance.items():
        modes=[]
        for pattern in range(16):
            G=bank['G'][pattern];V=bank['V'][pattern,:,:bank['free_count'][pattern]]
            # Solve inside the exact admissible space. Ambient P C P has
            # constraint-null eigenvectors that can mix with small data modes.
            a=V.T@C@V;a=(a+a.T)*.5;values,vectors=np.linalg.eigh(a);B=V@vectors[:,np.argsort(values)[::-1][:k]]
            assert k<=bank['free_count'][pattern]
            assert np.max(abs(G.T@B))<1e-7
            for j in range(k):
                if B[np.argmax(abs(B[:,j])),j]<0:B[:,j]*=-1
            modes.append(B)
        out[int(level)]=np.stack(modes)
    return out
