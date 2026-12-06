"""Higher-order learned vorticity leaves with tree-local elliptic coupling.

Polynomial leaves remain cubic; learned/POD leaves have order-eight output
and can replace several polynomial leaves. Both use the same configurable-order
tree streamfunction solve and overintegrated local action.
"""
import time
import numpy as np
import common as C
import model as M
from treeops import geometry,make_poisson,make_action
from atree import dg,tree as T
import jax
import jax.numpy as jnp


class HighTreeField:
    """Piecewise-polynomial evaluation and exact dyadic moment transfer."""
    def __init__(self,solver,lev,idx,coef):
        self.solver=solver;self.lev=lev;self.idx=idx;self.coef=coef
        alllev=[lev];allidx=[idx];allcoef=[coef]
        # Assemble every missing ancestor from its four child moments.
        current={int(l):(idx[lev==l].copy(),coef[lev==l].copy()) for l in np.unique(lev)}
        for l in range(int(lev.max()),0,-1):
            if l not in current:continue
            ii,cc=current[l];par=ii//2;unique,inverse=np.unique(par,axis=0,return_inverse=True)
            accum=np.zeros((len(unique),solver.q,solver.q))
            for dx in (0,1):
                for dy in (0,1):
                    take=(ii[:,0]%2==dx)&(ii[:,1]%2==dy)
                    restricted=dg.napply(cc[take],[solver.ref.child[dx].T,solver.ref.child[dy].T])/4
                    np.add.at(accum,inverse[take],restricted)
            if l-1 in current:
                oi,oc=current[l-1];unique=np.concatenate([oi,unique]);accum=np.concatenate([oc,accum])
            current[l-1]=(unique,accum)
        self.levels=[];self.indices=[];self.values=[]
        for l,(ii,cc) in current.items():
            self.levels.extend([l]*len(ii));self.indices.extend(ii);self.values.extend(cc)
        self.levels=np.asarray(self.levels);self.indices=np.asarray(self.indices);self.values=np.asarray(self.values)
        self.look=T.Index(self.levels,self.indices)
    def __call__(self,pts):return self.solver.evaluate(self.lev,self.idx,self.coef,pts)
    def project(self,lev,idx):
        out=np.zeros((len(lev),self.solver.q,self.solver.q));done=np.zeros(len(lev),bool)
        for depth in range(int(lev.max())+1):
            take=np.flatnonzero((~done)&(lev>=depth))
            if not len(take):continue
            ll=lev[take]-depth;ii=idx[take]//2**depth;rows=self.look.find(ll,ii);ok=rows>=0
            selected=take[ok];v=self.values[rows[ok]].copy()
            for step in range(depth-1,-1,-1):
                bits=(idx[selected]//2**step)%2
                for dx in (0,1):
                    for dy in (0,1):
                        sub=(bits[:,0]==dx)&(bits[:,1]==dy)
                        v[sub]=dg.napply(v[sub],[self.solver.ref.child[dx],self.solver.ref.child[dy]])
            out[selected]=v;done[selected]=True
        assert done.all()
        return out


class HighTreeSolver:
    def __init__(self,nu,model=None,leaf='poly',tol=.001,lmin=2,lmax=5,check_dt=.05,
                 fit_iters=5,predictor=.025,dt_factor=1.,poisson_tol=1e-8,poisson_max=500,hysteresis=.6,psi_q=4,poly_q=4,hp=False,leaf_policy='economical'):
        self.nu,self.model,self.leaf,self.tol=nu,model,leaf,tol
        self.lmin,self.lmax,self.check_dt=lmin,lmax,check_dt
        self.predictor,self.dt_factor,self.hysteresis=predictor,dt_factor,hysteresis
        assert psi_q in (4,6,8)
        self.psi_q=psi_q;self.psi_D=psi_q**2
        self.q=8;self.ref=dg.Ref(7,16);self.psiref=dg.Ref(psi_q-1,16)
        self.psi_ids=np.array([i*8+j for i in range(psi_q) for j in range(psi_q)])
        assert poly_q in (4,8)
        self.poly_q=poly_q;self.PDOF=poly_q**2;self.hp=hp;self.leaf_policy=leaf_policy
        assert leaf_policy in ('economical','enrich')
        self.polyids=np.array([i*8+j for i in range(poly_q) for j in range(poly_q)])
        self.k=model['k'] if model else 0;self.NT=self.k+1
        if model:assert model['q']==8 and model['architecture']=='homogeneous' and self.NT<=self.PDOF
        self.fit,self.render=M.fitting_functions(model['params'],self.k,fit_iters,homogeneous=True) if model else (None,None)
        self.params=jax.tree_util.tree_map(jnp.asarray,model['params']) if model else None
        self.poisson,_=make_poisson(poisson_tol,poisson_max);self.action=make_action(self.ref,nu,hp=hp)
        self.poisson_tol=poisson_tol;self.kernels={};self.last={}

    def coefficients(self,lev,kind,theta):
        c=np.zeros((len(theta),64));c[:,self.polyids]=theta
        for mode in (1,2):
            s=np.flatnonzero(kind==mode)
            if not len(s):continue
            if mode==1:
                c[s]=np.asarray(self.render(jnp.asarray(theta[s,:self.NT]),jnp.asarray(C.condition(lev[s],self.nu))))
            else:
                for l in np.unique(lev[s]):
                    rows=s[lev[s]==l];basis=self.pod(l)
                    c[rows]=theta[rows,:self.NT]@basis.T
        return c.reshape(-1,8,8)

    def pod(self,l):
        return np.concatenate([np.eye(64)[:,:1],self.model['pod'].get(int(l),self.model['pod_pooled'])[:,:self.k]],axis=1)

    def evaluate(self,lev,idx,c,pts):
        shape=pts.shape[:-1];x=pts.reshape(-1,2)%1;result=np.zeros(len(x));done=np.zeros(len(x),bool)
        look=T.Index(lev,idx)
        for l in range(int(lev.max()),-1,-1):
            left=np.flatnonzero(~done)
            if not len(left):break
            scaled=x[left]*2**l;ii=np.floor(scaled).astype(np.int64);row=look.find(np.full(len(left),l),ii)
            ok=row>=0;at=left[ok];s=scaled[ok]-ii[ok]
            if len(at):result[at]=np.einsum('na,nab,nb->n',self.ref.phi(s[:,0]),c[row[ok]],self.ref.phi(s[:,1]))
            done[at]=True
        assert done.all()
        return result.reshape(shape)

    def fit_cells(self,lev,idx,fn,sensor,previous=None):
        pts=dg.points(self.ref,2,lev,idx);v=fn(pts);s=v if sensor is None else sensor(pts)
        coeff=(fn.project(lev,idx) if hasattr(fn,'project') else dg.napply(v,[self.ref.Bt]*2)).reshape(-1,64)
        sc=(sensor.project(lev,idx) if hasattr(sensor,'project') else dg.napply(s,[self.ref.Bt]*2)).reshape(-1,64)
        recon=dg.napply(sc.reshape(-1,8,8),[self.ref.B]*2)
        pc=np.zeros_like(sc);pc[:,self.polyids]=sc[:,self.polyids]
        precon=dg.napply(pc.reshape(-1,8,8),[self.ref.B]*2)
        weights=self.ref.w[:,None]*self.ref.w[None,:]
        trunc=np.sum((s-recon)**2*weights,axis=(1,2))
        shell=np.indices((self.poly_q,self.poly_q)).max(0)==self.poly_q-1
        tail=np.sum(sc[:,self.polyids].reshape(-1,self.poly_q,self.poly_q)**2*shell,axis=(1,2))
        ptrunc=np.sum((s-precon)**2*weights,axis=(1,2))
        highshell=np.indices((8,8)).max(0)==7
        htail=np.sum(sc.reshape(-1,8,8)**2*highshell,axis=(1,2))
        err=np.sqrt(ptrunc+tail)*4.**-lev
        theta=coeff[:,self.polyids].copy();kind=np.zeros(len(lev),np.int32);fits=0
        threshold=self.tol*np.array([1. if previous is None or (int(l),int(i[0]),int(i[1])) in previous else self.hysteresis for l,i in zip(lev,idx)])
        if self.leaf!='poly':
            for l in np.unique(lev):
                rows=np.flatnonzero(lev==l)
                if self.leaf_policy=='enrich':rows=rows[err[rows]>threshold[rows]]
                if not len(rows):continue
                if int(l) not in self.model['pod']:continue
                target=coeff[rows];starget=sc[rows]
                if self.leaf=='dec':
                    ts=[];rs=[];ss=[]
                    for start in range(0,len(rows),64):
                        take=min(64,len(rows)-start);z=np.pad(target[start:start+take],((0,64-take),(0,0)))
                        zz=np.zeros((64,self.NT));cf=jnp.full(64,float(C.condition(l,self.nu)))
                        th,re,_=self.fit(jnp.asarray(z),cf,jnp.asarray(zz),jnp.zeros(64,bool))
                        ts.append(np.asarray(th)[:take]);rs.append(np.asarray(re)[:take]);fits+=take
                        sz=np.pad(starget[start:start+take],((0,64-take),(0,0)))
                        _,sr,_=self.fit(jnp.asarray(sz),cf,th,jnp.ones(64,bool))
                        ss.append(np.asarray(sr)[:take]);fits+=take
                    th=np.concatenate(ts);re=np.concatenate(rs);sr=np.concatenate(ss)
                else:
                    basis=self.pod(l);th=target@basis;re=th@basis.T;sr=starget@basis@basis.T
                residual=np.sum((starget-sr)**2,axis=1)
                ne=np.sqrt(trunc[rows]+htail[rows]+residual)*4.**-lev[rows]
                accept=ne<=threshold[rows]
                take=rows[accept];kind[take]=1 if self.leaf=='dec' else 2
                theta[take]=0;theta[take,:self.NT]=th[accept]
        return theta,kind,err,threshold,fits

    def adapt(self,fn,sensor=None,previous=None):
        ll,ii=T.uniform(self.lmin,2);levs=[];idxs=[];fits=0
        for l in range(self.lmin,self.lmax+1):
            if not len(ll):break
            _,candidate_kind,err,threshold,n=self.fit_cells(ll,ii,fn,sensor,previous);fits+=n
            good=(err<=threshold)|(candidate_kind>0)|(ll==self.lmax)
            levs.append(ll[good]);idxs.append(ii[good]);ll,ii=T._children(ll[~good],ii[~good])
        lev=np.concatenate(levs);idx=np.concatenate(idxs)
        rl,ri=T._ancestors(lev,idx);rl,ri=T._balance(rl,ri,True);lev,idx=T.leaves_from_refined(rl,ri,2)
        order=np.argsort(T.key(lev,idx));lev,idx=lev[order],idx[order]
        th,kind,error,threshold,n=self.fit_cells(lev,idx,fn,sensor,previous);fits+=n
        for _ in range(self.lmax-self.lmin+1):
            bad=(error>threshold)&(kind==0)&(lev<self.lmax)
            if not bad.any():break
            lev,idx,_,_=T.regrid(lev,idx,bad,np.zeros(len(lev),bool),True)
            th,kind,error,threshold,n=self.fit_cells(lev,idx,fn,sensor,previous);fits+=n
        return lev,idx,kind,th,fits

    def kernel(self,mesh,kind):
        ids=[np.flatnonzero(kind==mode) for mode in (0,1,2)]
        caps=[dg.bucket(len(i),16) if len(i) else 0 for i in ids]
        key=(mesh.shape_key,tuple(caps));P=8
        ix=[np.pad(i,(0,cap-len(i)),constant_values=mesh.Lp-1) for i,cap in zip(ids,caps)]
        mask=[np.arange(cap)<len(i) for i,cap in zip(ids,caps)]
        if key in self.kernels:return self.kernels[key],tuple(map(jnp.asarray,ix)),tuple(map(jnp.asarray,mask))
        def prepare(theta,ix,mask,condition,pods):
            coeff=jnp.zeros((mesh.Lp,64));tangents=[]
            for mode,rows,ok in zip((0,1,2),ix,mask):
                if not len(rows):tangents.append(None);continue
                if mode==0:c=jnp.zeros((len(rows),64)).at[:,self.polyids].set(theta[rows]);J=None
                elif mode==2:
                    J=pods[rows];c=jnp.einsum('nij,nj->ni',J,theta[rows,:self.NT])
                else:
                    def one(t,cf):
                        val,J=M.homogeneous_value_jacobian(self.params,t[:self.k],cf)
                        J=jnp.concatenate([J,jnp.eye(64)[:,:1]],1)
                        return val.at[0].set(t[self.k]),J
                    c,J=jax.vmap(one)(theta[rows],condition[rows])
                coeff=coeff.at[rows].add(c*ok[:,None]);tangents.append(J)
            return coeff,tangents
        def rhs(theta,psi,ix,mask,condition,pods,invh,geo,g):
            coeff,js=prepare(theta,ix,mask,condition,pods)
            psi,it,res=self.poisson(coeff[:,self.psi_ids],psi,g)
            padded=jnp.zeros_like(coeff).at[:,self.psi_ids].set(psi)
            if self.hp:
                active=jnp.ones((mesh.Lp,64));pm=jnp.zeros(64).at[self.polyids].set(1.)
                active=active.at[ix[0]].set(pm)
                rate=self.action(coeff.reshape(-1,P,P),padded.reshape(-1,P,P),invh,geo,active.reshape(-1,P,P)).reshape(-1,64)
            else:rate=self.action(coeff.reshape(-1,P,P),padded.reshape(-1,P,P),invh,geo).reshape(-1,64)
            out=jnp.zeros_like(theta)
            for mode,rows,ok,J in zip((0,1,2),ix,mask,js):
                if not len(rows):continue
                rr=rate[rows]
                if mode==0:rr=rr[:,self.polyids]
                if mode==2:
                    val=jnp.einsum('nqi,nq->ni',J,rr)/(1+2e-10)
                    rr=jnp.pad(val,((0,0),(0,self.PDOF-self.NT)))
                elif mode==1:
                    mass=jnp.einsum('nqi,nqj->nij',J,J);load=jnp.einsum('nqi,nq->ni',J,rr)
                    diagonal=jnp.diagonal(mass,axis1=1,axis2=2)
                    mass+=jax.vmap(jnp.diag)(1e-10*(diagonal+diagonal.mean(1,keepdims=True)))
                    val=M.small_spd_solve(mass,load)
                    rr=jnp.pad(val,((0,0),(0,self.PDOF-self.NT)))
                out=out.at[rows].add(rr*ok[:,None])
            return out,psi,it,res
        @jax.jit
        def advance(theta,psi,ix,mask,condition,pods,invh,geo,g,dt,n):
            def step(_,carry):
                t,ps,iterations,worst=carry
                a,ps,ia,ra=rhs(t,ps,ix,mask,condition,pods,invh,geo,g)
                b,ps,ib,rb=rhs(t+.5*dt*a,ps,ix,mask,condition,pods,invh,geo,g)
                c,ps,ic,rc=rhs(t+.5*dt*b,ps,ix,mask,condition,pods,invh,geo,g)
                d,ps,id_,rd=rhs(t+dt*c,ps,ix,mask,condition,pods,invh,geo,g)
                return t+dt/6*(a+2*b+2*c+d),ps,iterations+ia+ib+ic+id_,jnp.maximum(worst,jnp.maximum(jnp.maximum(ra,rb),jnp.maximum(rc,rd)))
            return jax.lax.fori_loop(0,n,step,(theta,psi,jnp.array(0),jnp.array(0.)))
        self.kernels[key]=advance
        return advance,tuple(map(jnp.asarray,ix)),tuple(map(jnp.asarray,mask))

    def run(self,initial,outputs):
        started=time.perf_counter();projection=0.;fit_count=0;changes=0;iters=0;worstres=0.;steps=0
        t0=time.perf_counter();lev,idx,kind,th,nfit=self.adapt(initial);projection+=time.perf_counter()-t0;fit_count+=nfit
        saved=[];hist=[];t=0.;psi_old=None;last_geometry=[None,None];setup_seconds=[0.]
        def save(lev,idx,kind,th,psi):
            saved.append(dict(lev=lev.copy(),idx=idx.copy(),kind=kind.copy(),theta=th.copy(),psi=psi[:len(lev)].reshape(-1,self.psi_q,self.psi_q).copy()))
        def setup(lev,idx,kind,th,guess):
            setup_start=time.perf_counter();signature=(lev.tobytes(),idx.tobytes())
            if signature!=last_geometry[0]:last_geometry[:]=[signature,geometry(self.psiref,lev,idx)]
            mesh,g=last_geometry[1]
            theta=np.zeros((mesh.Lp,self.PDOF));theta[:mesh.L]=th
            conditions=np.zeros(mesh.Lp);conditions[:mesh.L]=C.condition(lev,self.nu)
            pods=np.zeros((mesh.Lp,64,max(self.NT,1)))
            if self.model:
                for l in np.unique(lev):pods[np.flatnonzero(lev==l)]=self.pod(l)
            advance,ix,mask=self.kernel(mesh,kind)
            psi=jnp.zeros((mesh.Lp,self.psi_D)) if guess is None else jnp.asarray(np.pad(guess,((0,mesh.Lp-len(guess)),(0,0))))
            coeff=np.zeros((mesh.Lp,self.psi_D));coeff[:mesh.L]=self.coefficients(lev,kind,th).reshape(-1,64)[:,self.psi_ids]
            psi,it,res=self.poisson(jnp.asarray(coeff),psi,g)
            setup_seconds[0]+=time.perf_counter()-setup_start
            return mesh,g,jnp.asarray(theta),psi,ix,mask,jnp.asarray(conditions),jnp.asarray(pods),int(it),float(res)
        for output in [0.]+list(outputs):
            while t<output-1e-12:
                interval=min(self.check_dt,output-t)
                mesh,g,theta,psi,ix,mask,cf,pods,it,res=setup(lev,idx,kind,th,psi_old)
                iters+=it;worstres=max(worstres,res)
                if self.hp:
                    order=np.where(kind==0,self.poly_q,8);h=2.**-lev
                    lam=1.2*order**2*1.5/h+4.2*self.nu*order**4/h**2
                    bound=self.dt_factor*.7*2.78/float(lam.max())
                else:bound=self.dt_factor*min(.3*mesh.hmin/(1.5*15),.08*mesh.hmin**2/(self.nu*8**4))
                n=int(np.ceil(interval/bound));dt=interval/n
                theta,psi,it,res=self.kernels[(mesh.shape_key,tuple(len(x) for x in ix))](theta,psi,ix,mask,cf,pods,mesh.invh,mesh.geo,g,dt,n)
                th=np.asarray(theta)[:mesh.L];psi_old=np.asarray(psi)[:mesh.L];steps+=n;iters+=int(it);worstres=max(worstres,float(res))
                assert np.isfinite(th).all() and worstres<max(20*self.poisson_tol,1e-7),(t,worstres)
                count=int(np.sum(np.where(kind==0,self.PDOF,self.NT)))
                hist.append(dict(t=t,interval=interval,unknowns=count,leaves=mesh.L,decoder_leaves=int(np.sum(kind==1)),steps=n))
                t+=interval
                if t<outputs[-1]-1e-12:
                    t0=time.perf_counter();coef=self.coefficients(lev,kind,th)
                    # A local DG rate predictor; no uniform sampling or FFT.
                    raw=np.zeros((mesh.Lp,8,8));raw[:mesh.L]=coef
                    psi,it,res=self.poisson(jnp.asarray(raw.reshape(-1,64)[:,self.psi_ids]),jnp.asarray(np.pad(psi_old,((0,mesh.Lp-len(lev)),(0,0)))),g)
                    iters+=int(it);worstres=max(worstres,float(res))
                    assert worstres<max(20*self.poisson_tol,1e-7),(t,worstres)
                    padded=jnp.zeros((mesh.Lp,64)).at[:,self.psi_ids].set(psi)
                    if self.hp:
                        active=np.ones((mesh.Lp,64));polyrows=np.flatnonzero(kind==0)
                        active[polyrows]=0.;active[np.ix_(polyrows,self.polyids)]=1.
                        dr=np.asarray(self.action(jnp.asarray(raw),padded.reshape(-1,8,8),mesh.invh,mesh.geo,jnp.asarray(active.reshape(-1,8,8))))[:mesh.L]
                    else:dr=np.asarray(self.action(jnp.asarray(raw),padded.reshape(-1,8,8),mesh.invh,mesh.geo))[:mesh.L]
                    oldlev,oldidx=lev.copy(),idx.copy();oldkind=kind.copy()
                    fn=HighTreeField(self,oldlev,oldidx,coef)
                    sensor=HighTreeField(self,oldlev,oldidx,coef+self.predictor*dr)
                    old={(int(l),int(i[0]),int(i[1])) for l,i in zip(lev,idx)}
                    lev,idx,kind,th,nfit=self.adapt(fn,sensor,old);fit_count+=nfit
                    psicoef=np.zeros((len(oldlev),64));psicoef[:,self.psi_ids]=np.asarray(psi)[:len(oldlev)]
                    guessfn=HighTreeField(self,oldlev,oldidx,psicoef.reshape(-1,8,8))
                    psi_old=guessfn.project(lev,idx).reshape(-1,64)[:,self.psi_ids]
                    changes+=int(not(np.array_equal(oldlev,lev) and np.array_equal(oldidx,idx) and np.array_equal(oldkind,kind)))
                    projection+=time.perf_counter()-t0
            mesh,g,theta,psi,ix,mask,cf,pods,it,res=setup(lev,idx,kind,th,psi_old)
            iters+=it;worstres=max(worstres,res);psi_old=np.asarray(psi)[:mesh.L]
            save(lev,idx,kind,th,np.asarray(psi))
        wall=time.perf_counter()-started
        return saved,dict(wall_seconds=wall,projection_seconds=projection,setup_seconds=setup_seconds[0],mean_unknowns=sum(r['interval']*r['unknowns'] for r in hist)/t,
                          mean_leaves=sum(r['interval']*r['leaves'] for r in hist)/t,
                          mean_decoder_leaves=sum(r['interval']*r['decoder_leaves'] for r in hist)/t,
                          history=hist,steps=steps,cg_iterations=iters,max_poisson_residual=worstres,fits=fit_count,
                          tree_changes=changes,new_kernel_shapes=len(self.kernels),auxiliary='tree SIP streamfunction coefficients; no FFT/grid',reduced_leaf_dimension=self.NT,vorticity_order=8,polynomial_order=self.poly_q,streamfunction_order=self.psi_q,preconditioner='symmetric two-level DG V-cycle',poisson_diagnostics_scope='all RK, setup, predictor solves',degree_adaptive_lifting=self.hp,time_step_rule='cell degree and width; released eigenvalue estimate' if self.hp else 'global order-eight conservative bound')

    def fields(self,st,N=1024):
        # Analytic differentiation of the tree streamfunction for the scorer.
        x=(np.arange(N)+.5)/N;X,Y=np.meshgrid(x,x,indexing='ij');pts=np.stack([X,Y],-1)
        coeff=st['psi'];lev=st['lev'];idx=st['idx'];look=T.Index(lev,idx);xx=pts.reshape(-1,2);uv=np.zeros((2,len(xx)));done=np.zeros(len(xx),bool)
        for l in range(int(lev.max()),-1,-1):
            left=np.flatnonzero(~done);scaled=xx[left]*2**l;ii=np.floor(scaled).astype(int);row=look.find(np.full(len(left),l),ii);ok=row>=0;at=left[ok];s=scaled[ok]-ii[ok]
            if len(at):
                uv[0,at]=2**l*np.einsum('na,nab,nb->n',self.psiref.phi(s[:,0]),coeff[row[ok]],self.psiref.dphi(s[:,1]))
                uv[1,at]=-2**l*np.einsum('na,nab,nb->n',self.psiref.dphi(s[:,0]),coeff[row[ok]],self.psiref.phi(s[:,1]))
            done[at]=True
        assert done.all()
        return tuple(v.reshape(N,N) for v in uv)
