"""Diagnose pressure rank before selecting a minimal fixed completion."""
import common as C
import numpy as np
import scipy.sparse as sp
from atree import dg,tree as T
from bench import cylinder_case as CY
from r2_basis import basis
from solenoidal import table
import pressure as PR
from r2_linear import bases

def main():
    result=dict(meta=C.metadata(),rows=[],note='Synthetic pressure-space diagnostic, no target-flow score.')
    q=6;ref=dg.Ref(q-1,2*q);pref=dg.Ref(1,2*q);F,E,_=basis(q,completion=False)
    x,w=np.polynomial.legendre.leggauss(2*q);x=(x+1)/2;w=w/2
    der=table(x,q).T@(w[:,None]*table(x,q,True));hx,hy=np.array(CY.LENGTHS)/CY.ROOTS
    div=np.concatenate([np.kron(der/hx,np.eye(q)),np.kron(np.eye(q),der/hy)],axis=1)
    H=np.linalg.qr(div.T[:,[0,1,q,q+1]])[0]
    l,ii=T.uniform(1,2,np.array(CY.ROOTS));h=2.**-l[:,None]*(np.array(CY.LENGTHS)/CY.ROOTS)[None]
    lo=ii*h;hi=lo+h;r=(lo[:,0]>=.26)&(hi[:,0]<=1.8)&(lo[:,1]>0)&(hi[:,1]<.41)
    D,_,bc=PR.divergence(ref,pref,l,ii,np.array(CY.ROOTS),np.array(CY.LENGTHS),CY.inflow)
    mass=np.repeat(h.prod(1),18)
    for n in range(5):
        ff=np.concatenate([F,H[:,:n]],axis=1);B=bases(q,F,r);B[r]=0.;B[r,:,:7+n]=ff
        pp=sp.block_diag(list(B),format='csr');d=D@pp;a=(d@sp.diags(1/mass)@d.T).toarray();a=(a+a.T)*.5
        eig=np.linalg.eigvalsh(a);condition=float(eig[-1]/max(eig[0],1e-300))
        row=dict(fixed_moments=7+n,minimum_eigenvalue=float(eig[0]),maximum_eigenvalue=float(eig[-1]),
                 numerical_null_modes=int(np.sum(eig<1e-10*eig[-1])),condition=condition,
                 learned_orthogonality=float(np.max(abs(ff.T@E))))
        result['rows'].append(row);print(row,flush=True)
    C.save(C.HERE/'evidence/r2-pressure-rank.json',result)
if __name__=='__main__':main()
