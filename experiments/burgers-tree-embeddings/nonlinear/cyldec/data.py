"""Exact parent moments and independent-flow leaf samples (no scoring data).

Pure NumPy; this module never loads any file on import. Reynolds exclusions
are explicit at the extraction boundary, not just a convention in the driver.
"""
import numpy as np
from numpy.polynomial import legendre as L
from solenoidal import table,complement
FORBIDDEN_REYNOLDS=(95.,100.)

def parents(lev,idx,coef,q=8):
    """Moments of every covered dyadic ancestor from an adaptive polynomial field.

Low leaf polynomials are embedded in the richer basis. Child-to-parent weak
restriction preserves all representable moments exactly, including across a
nonuniform covering. No interpolation grid is used.
"""
    p=coef.shape[-1];assert p<=q and coef.shape[-2]==p
    x,w=L.leggauss(2*q);x=(x+1)/2;w=w/2;B=table(x,q)
    child=[(B*w[:,None]).T@table((side+x)/2,q) for side in (0,1)]
    nc=coef.shape[1];carry_i=np.zeros((0,2),int);carry_c=np.zeros((0,nc,q,q));out=[]
    for level in range(int(np.max(lev)),-1,-1):
        take=lev==level;local=np.zeros((np.sum(take),nc,q,q));local[:,:,:p,:p]=coef[take]
        ids=np.concatenate([idx[take],carry_i]);cs=np.concatenate([local,carry_c])
        if not len(ids):continue
        # Adaptive leaves and accumulated strict descendants must not overlap.
        unique=np.unique(ids,axis=0);assert len(unique)==len(ids)
        out.append((np.full(len(ids),level,int),ids.copy(),cs.copy()))
        if level:
            parent,inv=np.unique(ids//2,axis=0,return_inverse=True);sums=np.zeros((len(parent),nc,q,q))
            for ax in (0,1):
                for ay in (0,1):
                    sel=(ids[:,0]%2==ax)&(ids[:,1]%2==ay)
                    projected=np.einsum('ai,ncab,bj->ncij',child[ax],cs[sel],child[ay],optimize=True)/4
                    np.add.at(sums,inv[sel],projected)
            carry_i,carry_c=parent,sums
    return np.concatenate([r[0] for r in out]),np.concatenate([r[1] for r in out]),np.concatenate([r[2] for r in out])

def extract(reynolds,lev,idx,coef,q=8,base=4,min_level=0,max_level=4):
    assert float(reynolds) not in FORBIDDEN_REYNOLDS,'scored Reynolds number cannot enter training extraction'
    ll,ii,cc=parents(np.asarray(lev),np.asarray(idx),np.asarray(coef),q)
    h=2.**-ll[:,None]*np.array([2.2/16,.41/3])[None];lo=ii*h;hi=lo+h
    # Interior wake only, including shear layers; no body/wall leaves.
    eligible=(ll>=min_level)&(ll<=max_level)&(lo[:,0]>=.26)&(hi[:,0]<=1.8)&(lo[:,1]>0)&(hi[:,1]<.41)
    ll,ii,cc=ll[eligible],ii[eligible],cc[eligible]
    E,meta=complement(q,base);low=cc.copy();low[:,:,base:,:]=0;low[:,:,:,base:]=0
    high=(cc-low).reshape(len(cc),-1);z=high@E
    floor=np.linalg.norm(high-z@E.T,axis=1);scale=np.linalg.norm(high,axis=1)
    return dict(level=ll,idx=ii,coefficients=cc,complement=z,floor=floor,high_norm=scale,
                reynolds=np.full(len(ll),float(reynolds)),q=np.array(q),base=np.array(base))

if __name__=='__main__':
    # Exact transfer fixture with an analytic cubic field split into children.
    q=8;x,w=L.leggauss(2*q);x=(x+1)/2;w=w/2;B=table(x,q)
    rng=np.random.default_rng(2026120701);root=np.zeros((2,q,q));root[:,:4,:4]=rng.normal(size=(2,4,4))
    ch=[(B*w[:,None]).T@table((s+x)/2,q) for s in (0,1)]
    ids=np.array([(0,0),(0,1),(1,0),(1,1)])
    values=np.stack([np.einsum('ia,cab,jb->cij',ch[a],root,ch[b])[:,:4,:4] for a,b in ids])
    levels,indices,coefs=parents(np.ones(4,int),ids,values,q)
    error=float(np.max(abs(coefs[levels==0][0]-root)))
    assert error<1e-12
    for re in FORBIDDEN_REYNOLDS:
        try:extract(re,np.ones(4,int),ids,values)
        except AssertionError:pass
        else:raise AssertionError('training exclusion failed')
    print('exact cubic split/restriction max error',error,'Re95/Re100 rejected')
