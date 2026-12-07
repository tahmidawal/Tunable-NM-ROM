"""Top-down polynomial/reduced tree selection from the solver's own weak predictor."""
import common
import numpy as np
from atree import dg,tree as T
from data import parents

class Moments:
    def __init__(self,ref,l,ii,values):
        ll,jj,cc=parents(l,ii,values,ref.P);self.ref=ref
        self.values={(int(k),int(i[0]),int(i[1])):c for k,i,c in zip(ll,jj,cc)}
    def get(self,l,idx):
        key=(int(l),int(idx[0]),int(idx[1]))
        if key not in self.values:
            c=self.get(l-1,idx//2)
            self.values[key]=dg.napply(c,[self.ref.child[idx[0]%2],self.ref.child[idx[1]%2]])
        return self.values[key]
    def batch(self,l,ii):return np.stack([self.get(int(a),b) for a,b in zip(l,ii)])

def fit_batches(space,fields,levels,batch=128):
    bases=[];zs=[];errs=[]
    for start in range(0,len(fields),batch):
        end=min(start+batch,len(fields));n=end-start
        x=np.pad(fields[start:end],((0,batch-n),(0,0),(0,0),(0,0)));l=np.pad(levels[start:end],(0,batch-n))
        b,z,e=space.fit(x,l);bases.append(np.asarray(b)[:n]);zs.append(np.asarray(z)[:n]);errs.append(np.asarray(e)[:n])
    return np.concatenate(bases),np.concatenate(zs),np.concatenate(errs)

def select(solver,l,ii,full,pred,z,reduced):
    ref=solver.fullref;space=solver.space;base=space.base;q=space.q;tol=solver.tol
    current=Moments(ref,l,ii,full);predict=Moments(ref,l,ii,pred)
    old={tuple([int(a),*map(int,b)]):(k,bool(r)) for k,(a,b,r) in enumerate(zip(l,ii,reduced))}
    old_rl,old_ri=T._ancestors(l,ii)
    old_refined=set(map(tuple,np.column_stack([old_rl,old_ri])))
    forced=set();fit_count=0
    for balance_round in range(solver.lmax+1):
        fl,fi=T.uniform(0,2,solver.roots);accepted=[]
        for level in range(solver.lmax+1):
            if not len(fl):break
            u=current.batch(fl,fi);v=predict.batch(fl,fi);b=u[:,:,:base,:base].copy();n=len(fl)
            shell=np.indices((base,base)).max(0)==base-1
            top=np.sqrt(np.sum(b*b*shell[None,None],axis=(2,3))).max(1)
            low=v.copy();low[:,:,:base,:base]=0
            current_high=u.copy();current_high[:,:,:base,:base]=0
            err=np.maximum(np.sqrt(np.sum(low*low,axis=(1,2,3))),np.sqrt(np.sum(current_high*current_high,axis=(1,2,3))))
            weight=2.**(3-fl)/1.5;poly_indicator=np.maximum(top,err)*weight
            coarsening=np.array([(int(a),int(i[0]),int(i[1])) in old_refined for a,i in zip(fl,fi)])
            local_tol=tol*np.where(coarsening,.6,1.)
            h=2.**-fl[:,None]*(solver.lengths/solver.roots)[None];lo=fi*h;hi=lo+h
            eligible=(lo[:,0]>=.26)&(hi[:,0]<=1.8)&(lo[:,1]>0)&(hi[:,1]<.41)&np.isin(fl,space.levels)&(fl<=solver.reduced_max_level)
            eligible&=space.kind!='poly'
            prior=np.array([old.get((int(a),int(i[0]),int(i[1])),(-1,False))[1] for a,i in zip(fl,fi)])
            need=eligible&((poly_indicator>local_tol)|prior)
            dz=np.zeros((n,space.k));use=np.zeros(n,bool)
            if need.any():
                ids=np.flatnonzero(need);_,zz,e0=fit_batches(space,u[ids],fl[ids]);_,_,ep=fit_batches(space,v[ids],fl[ids]);fit_count+=2*len(ids)
                for j,k in enumerate(ids):
                    previous=old.get((int(fl[k]),int(fi[k,0]),int(fi[k,1])))
                    if previous is not None and previous[1]:zz[j]=z[previous[0]];e0[j]=0.
                highshell=np.indices((q,q)).max(0)==q-1
                tail=np.sqrt(np.sum(v[ids]**2*highshell[None,None],axis=(1,2,3)))
                indicator=np.maximum(np.maximum(np.sqrt(e0),np.sqrt(ep)),tail)*weight[ids]
                gate=np.where(prior[ids],1.25,.8)*local_tol[ids]
                good=indicator<=gate;use[ids[good]]=True;dz[ids]=zz
            use&=poly_indicator>.5*local_tol
            fine=solver.keep(fl,fi)
            must=np.array([(int(a),int(i[0]),int(i[1])) in forced for a,i in zip(fl,fi)])
            split=(((poly_indicator>local_tol)&~use)|fine|must)&(fl<solver.lmax)
            use&=~fine
            for k in np.flatnonzero(~split):accepted.append((int(fl[k]),fi[k].copy(),b[k],dz[k],bool(use[k])))
            fl,fi=T._children(fl[split],fi[split])
        nl=np.array([r[0] for r in accepted]);ni=np.stack([r[1] for r in accepted])
        rl,ri=T._ancestors(nl,ni);bl,bi=T._balance(rl,ri,False,solver.roots)
        before=set(map(tuple,np.column_stack([rl,ri])));after=set(map(tuple,np.column_stack([bl,bi])))
        extra=after-before
        if not extra:break
        forced|=extra
    else:raise RuntimeError('tree balancing failed to close')
    order=np.argsort(T.key(nl,ni));nb=np.stack([r[2] for r in accepted])[order];nz=np.stack([r[3] for r in accepted])[order];nr=np.array([r[4] for r in accepted])[order]
    nl=nl[order];ni=ni[order];T.check_faces(nl,ni,T.faces(nl,ni,False,solver.roots),False)
    return nl,ni,nb,nz,nr,fit_count
