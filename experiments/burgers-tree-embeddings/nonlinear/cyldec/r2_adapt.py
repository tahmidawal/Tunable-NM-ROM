"""Broad replacement policy from the current field and a weak predictor.

Representation is tried on every eligible wake parent, including parents for
which the native polynomial already passes. No finer face neighbor may see a
reduced leaf's partial normal trace. That algebraic guard is closed by further
refinement, alongside ordinary quadtree balance.
"""
import common as C
import numpy as np
from atree import tree as T
from adapt import Moments
from r2_linear import finer_neighbor_guard

def eligible(solver,l,ii):
    h=2.**-l[:,None]*(solver.lengths/solver.roots)[None];lo=ii*h;hi=lo+h
    return ((lo[:,0]>=.26)&(hi[:,0]<=1.8)&(lo[:,1]>0)&(hi[:,1]<.41)
            &np.isin(l,solver.space.levels)&(l<=solver.reduced_max_level))

def fits(space,fields,levels,batch=128):
    aa=[];zz=[];ee=[]
    for start in range(0,len(fields),batch):
        end=min(start+batch,len(fields));n=end-start
        u=np.pad(fields[start:end],((0,batch-n),(0,0),(0,0),(0,0)));ll=np.pad(levels[start:end],(0,batch-n))
        a,z,e=space.fit(u,ll);aa.append(np.asarray(a)[:n]);zz.append(np.asarray(z)[:n]);ee.append(np.asarray(e)[:n])
    return np.concatenate(aa),np.concatenate(zz),np.concatenate(ee)

def select(solver,l,ii,full,pred,old_a,old_z,reduced):
    ref=solver.fullref;space=solver.space;q=space.q;tol=solver.tol
    current=Moments(ref,l,ii,full);predict=Moments(ref,l,ii,pred)
    old={(int(a),int(i[0]),int(i[1])):(k,bool(r)) for k,(a,i,r) in enumerate(zip(l,ii,reduced))}
    ol,oi=T._ancestors(l,ii);old_refined=set(map(tuple,np.column_stack([ol,oi])))
    forced=set();fit_count=0;guard_refinements=0
    for closure in range(2*(solver.lmax+1)):
        fl,fi=T.uniform(0,2,solver.roots);accepted=[]
        for level in range(solver.lmax+1):
            if not len(fl):break
            u=current.batch(fl,fi);v=predict.batch(fl,fi);n=len(fl)
            poly=u[:,:,:3,:3].copy();shell=np.indices((3,3)).max(0)==2
            top=np.sqrt(np.sum(poly*poly*shell[None,None],axis=(2,3))).max(1)
            uh=u.copy();vh=v.copy();uh[:,:,:3,:3]=0.;vh[:,:,:3,:3]=0.
            err=np.maximum(np.linalg.norm(uh.reshape(n,-1),axis=1),np.linalg.norm(vh.reshape(n,-1),axis=1))
            weight=2.**(3-fl)/1.5;indicator=np.maximum(top,err)*weight
            coarsening=np.array([(int(a),int(i[0]),int(i[1])) in old_refined for a,i in zip(fl,fi)])
            local_tol=tol*np.where(coarsening,.8,1.)
            use=np.zeros(n,bool);a=np.zeros((n,8));z=np.zeros((n,space.k))
            prior=np.array([old.get((int(ll),int(i[0]),int(i[1])),(-1,False))[1] for ll,i in zip(fl,fi)])
            need=eligible(solver,fl,fi)&(space.kind!='poly')
            if need.any():
                ids=np.flatnonzero(need);aa,zz,e0=fits(space,u[ids],fl[ids]);_,_,ep=fits(space,v[ids],fl[ids]);fit_count+=2*len(ids)
                for j,k in enumerate(ids):
                    previous=old.get((int(fl[k]),int(fi[k,0]),int(fi[k,1])))
                    if previous is not None and previous[1]:
                        aa[j]=old_a[previous[0]];zz[j]=old_z[previous[0]];e0[j]=0.
                shell=np.indices((q,q)).max(0)==q-1
                tail=np.linalg.norm((v[ids]*shell[None,None]).reshape(len(ids),-1),axis=1)
                gate=np.maximum(np.maximum(np.sqrt(np.maximum(e0,0.)),np.sqrt(np.maximum(ep,0.))),tail)*weight[ids]
                good=gate<=np.where(prior[ids],1.25,.8)*local_tol[ids]
                # The identity control receives the cheaper native option.
                if space.kind=='bubble':good&=indicator[ids]>local_tol[ids]
                use[ids[good]]=True;a[ids]=aa;z[ids]=zz
            fine=solver.keep(fl,fi)
            must=np.array([(int(ll),int(i[0]),int(i[1])) in forced for ll,i in zip(fl,fi)])
            split=(((indicator>local_tol)&~use)|fine|must)&(fl<solver.lmax)
            use&=~fine
            for k in np.flatnonzero(~split):
                accepted.append((int(fl[k]),fi[k].copy(),poly[k] if not use[k] else np.zeros((2,3,3)),
                                 a[k] if use[k] else np.zeros(8),z[k] if use[k] else np.zeros(space.k),bool(use[k])))
            fl,fi=T._children(fl[split],fi[split])
        nl=np.array([r[0] for r in accepted]);ni=np.stack([r[1] for r in accepted]);nr=np.array([r[5] for r in accepted])
        rl,ri=T._ancestors(nl,ni);bl,bi=T._balance(rl,ri,False,solver.roots)
        before=set(map(tuple,np.column_stack([rl,ri])));after=set(map(tuple,np.column_stack([bl,bi])))
        extra=after-before;bad=finer_neighbor_guard(nl,ni,nr,solver.roots)
        guard_keys={(int(ll),int(i[0]),int(i[1])) for ll,i in zip(nl[bad],ni[bad])}
        guard_refinements+=len(guard_keys);extra|=guard_keys
        if not extra:break
        assert all(key[0]<solver.lmax for key in extra),'Cannot close pressure trace guard'
        forced|=extra
    else:raise RuntimeError('Replacement tree/pressure guard failed to close')
    order=np.argsort(T.key(nl,ni));nl=nl[order];ni=ni[order];nr=nr[order]
    T.check_faces(nl,ni,T.faces(nl,ni,False,solver.roots),False)
    assert not finer_neighbor_guard(nl,ni,nr,solver.roots).any()
    return nl,ni,np.stack([r[2] for r in accepted])[order],np.stack([r[3] for r in accepted])[order],np.stack([r[4] for r in accepted])[order],nr,dict(fit_count=fit_count,pressure_guard_refinements=guard_refinements)
