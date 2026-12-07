"""Exact common-cell quadrature comparisons of saved polynomial tree fields."""
import numpy as np
from solenoidal import table

def render(lev,idx,coef,roots,level,nq):
    x,w=np.polynomial.legendre.leggauss(nq);x=(x+1)/2
    n=2**level;out=np.zeros((coef.shape[1],roots[0]*n*nq,roots[1]*n*nq));q=coef.shape[-1]
    for l in np.unique(lev):
        stride=2**(level-int(l));take=lev==l;xx=((np.arange(stride)[:,None]+x[None,:])/stride).ravel();B=table(xx,q)
        values=np.einsum('xa,ncab,yb->ncxy',B,coef[take],B,optimize=True)
        view=out.reshape(coef.shape[1],roots[0]*2**int(l),stride*nq,roots[1]*2**int(l),stride*nq).transpose(1,3,0,2,4)
        view[idx[take,0],idx[take,1]]=values
    return out

def gap(a,b,roots=(16,3)):
    l=max(int(a['lev'].max()),int(b['lev'].max()));q=max(a['u'].shape[-1],b['u'].shape[-1]);n=2**l
    u=render(a['lev'],a['idx'],a['u'],roots,l,q);v=render(b['lev'],b['idx'],b['u'],roots,l,q)
    _,w=np.polynomial.legendre.leggauss(q);wx=np.tile(w,roots[0]*n);wy=np.tile(w,roots[1]*n)
    return float(np.sqrt(np.sum((u-v)**2*wx[None,:,None]*wy[None,None,:])/np.sum(v*v*wx[None,:,None]*wy[None,None,:])))
