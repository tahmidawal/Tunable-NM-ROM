"""Broad replacement selection with counted, pressure-compatible face frames."""
import common as C
import numpy as np
from atree import tree as T
from adapt import Moments
from r2_linear import face_patterns

def eligible(solver,l,ii):
    h=2.**-l[:,None]*(solver.lengths/solver.roots)[None];lo=ii*h;hi=lo+h
    return ((lo[:,0]>=.26)&(hi[:,0]<=1.8)&(lo[:,1]>0)&(hi[:,1]<.41)
            &np.isin(l,solver.space.levels)&(l<=solver.reduced_max_level))

def fits(space,fields,levels,patterns,batch=128):
    aa=[];zz=[];ee=[]
    for start in range(0,len(fields),batch):
        end=min(start+batch,len(fields));n=end-start
        u=np.pad(fields[start:end],((0,batch-n),(0,0),(0,0),(0,0)));ll=np.pad(levels[start:end],(0,batch-n));pp=np.pad(patterns[start:end],(0,batch-n))
        a,z,e=space.fit(u,ll,pp);aa.append(np.asarray(a)[:n]);zz.append(np.asarray(z)[:n]);ee.append(np.asarray(e)[:n])
    return np.concatenate(aa),np.concatenate(zz),np.concatenate(ee)

def select(solver,l,ii,full,pred,old_a,old_z,reduced,old_patterns=None):
    ref=solver.fullref;space=solver.space;q=space.q;tol=solver.tol
    current=Moments(ref,l,ii,full);predict=Moments(ref,l,ii,pred)
    old_patterns=np.zeros(len(l),int) if old_patterns is None else np.asarray(old_patterns)
    old={(int(a),int(i[0]),int(i[1])):(k,bool(r)) for k,(a,i,r) in enumerate(zip(l,ii,reduced))}
    ol,oi=T._ancestors(l,ii);old_refined=set(map(tuple,np.column_stack([ol,oi])))
    forced=set();fit_count=0;interface_refinements=0;cache={}
    def cached_fit(ll,jj,u,v,pp):
        nonlocal fit_count
        keys=[(int(a),int(i[0]),int(i[1]),int(p)) for a,i,p in zip(ll,jj,pp)]
        missing=[i for i,key in enumerate(keys) if key not in cache]
        if missing:
            ids=np.asarray(missing);aa,zz,e0=fits(space,u[ids],ll[ids],pp[ids]);_,_,ep=fits(space,v[ids],ll[ids],pp[ids]);fit_count+=2*len(ids)
            for j,i in enumerate(ids):cache[keys[i]]=(aa[j].copy(),zz[j].copy(),e0[j],ep[j])
        values=[cache[key] for key in keys]
        return np.stack([r[0] for r in values]),np.stack([r[1] for r in values]),np.array([r[2] for r in values]),np.array([r[3] for r in values])
    def force(keys):
        before=len(forced)
        for lev,x,y in keys:
            for a in range(lev+1):forced.add((a,x//2**(lev-a),y//2**(lev-a)))
        assert len(forced)>before,'Nonmonotone replacement refinement closure'
    # Every rejection strictly adds a refined cell (and its ancestors). The
    # finite-tree bound permits lateral constraint propagation across the wake;
    # tree depth alone does not bound the number of such propagation rounds.
    maximum_closures=1+int(np.prod(solver.roots))*sum(4**l for l in range(solver.lmax))
    for closure in range(maximum_closures):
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
            use=np.zeros(n,bool);a=np.zeros((n,18));z=np.zeros((n,space.k));guess=np.zeros(n,int)
            prior=np.array([old.get((int(ll),int(i[0]),int(i[1])),(-1,False))[1] for ll,i in zip(fl,fi)])
            for k in np.flatnonzero(prior):guess[k]=old_patterns[old[(int(fl[k]),int(fi[k,0]),int(fi[k,1]))][0]]
            need=eligible(solver,fl,fi)&(space.kind!='poly')
            if need.any():
                ids=np.flatnonzero(need);aa,zz,e0,ep=cached_fit(fl[ids],fi[ids],u[ids],v[ids],guess[ids])
                for j,k in enumerate(ids):
                    previous=old.get((int(fl[k]),int(fi[k,0]),int(fi[k,1])))
                    if previous is not None and previous[1]:aa[j]=old_a[previous[0]];zz[j]=old_z[previous[0]];e0[j]=0.
                shell=np.indices((q,q)).max(0)==q-1
                tail=np.linalg.norm((v[ids]*shell[None,None]).reshape(len(ids),-1),axis=1)
                error=np.maximum(np.maximum(np.sqrt(np.maximum(e0,0.)),np.sqrt(np.maximum(ep,0.))),tail)*weight[ids]
                good=error<=np.where(prior[ids],1.25,.8)*local_tol[ids]
                if space.kind=='bubble':good&=indicator[ids]>local_tol[ids]
                elif space.kind in ('trained','pod'):good&=space.k>space.bank_np['fixed_count'][guess[ids]]
                use[ids[good]]=True;a[ids]=aa;z[ids]=zz
            fine=solver.keep(fl,fi)
            must=np.array([(int(ll),int(i[0]),int(i[1])) in forced for ll,i in zip(fl,fi)])
            split=(((indicator>local_tol)&~use)|fine|must)&(fl<solver.lmax);use&=~fine
            for k in np.flatnonzero(~split):
                accepted.append(dict(level=int(fl[k]),idx=fi[k].copy(),poly=poly[k],a=a[k] if use[k] else np.zeros(18),
                    z=z[k] if use[k] else np.zeros(space.k),reduced=bool(use[k]),indicator=indicator[k],local_tol=local_tol[k],prior=prior[k],pattern=guess[k]))
            fl,fi=T._children(fl[split],fi[split])
        nl=np.array([r['level'] for r in accepted]);ni=np.stack([r['idx'] for r in accepted]);nr=np.array([r['reduced'] for r in accepted])
        rl,ri=T._ancestors(nl,ni);bl,bi=T._balance(rl,ri,False,solver.roots)
        before=set(map(tuple,np.column_stack([rl,ri])));after=set(map(tuple,np.column_stack([bl,bi])))
        extra=after-before
        if extra:force(extra);continue
        patterns=face_patterns(nl,ni,solver.roots);ids=np.flatnonzero(nr);reject=set()
        if len(ids):
            u=current.batch(nl[ids],ni[ids]);v=predict.batch(nl[ids],ni[ids]);pp=patterns[ids]
            aa,zz,e0,ep=cached_fit(nl[ids],ni[ids],u,v,pp)
            shell=np.indices((q,q)).max(0)==q-1;tail=np.linalg.norm((v*shell[None,None]).reshape(len(ids),-1),axis=1)
            for j,k in enumerate(ids):
                row=accepted[k];key=(row['level'],int(row['idx'][0]),int(row['idx'][1]));previous=old.get(key)
                if previous is not None and previous[1] and old_patterns[previous[0]]==pp[j]:
                    aa[j]=old_a[previous[0]];zz[j]=old_z[previous[0]];e0[j]=0.
                error=max(np.sqrt(max(e0[j],0.)),np.sqrt(max(ep[j],0.)),tail[j])*2.**(3-row['level'])/1.5
                good=error<=(1.25 if row['prior'] else .8)*row['local_tol']
                if space.kind in ('trained','pod'):good&=space.k>space.bank_np['fixed_count'][pp[j]]
                if good:row.update(a=aa[j],z=zz[j],pattern=int(pp[j]))
                elif row['indicator']<=row['local_tol']:
                    row.update(reduced=False,a=np.zeros(18),z=np.zeros(space.k));nr[k]=False
                else:reject.add(key)
        if reject:
            interface_refinements+=len(reject);force(reject);continue
        break
    else:raise RuntimeError('Replacement interface/balance closure failed')
    order=np.argsort(T.key(nl,ni));nl=nl[order];ni=ni[order];nr=nr[order]
    T.check_faces(nl,ni,T.faces(nl,ni,False,solver.roots),False)
    nb=np.stack([r['poly'] if not r['reduced'] else np.zeros((2,3,3)) for r in accepted])[order]
    na=np.stack([r['a'] for r in accepted])[order];nz=np.stack([r['z'] for r in accepted])[order]
    return nl,ni,nb,na,nz,nr,dict(fit_count=fit_count,pressure_guard_refinements=interface_refinements,closure_passes=closure+1)
