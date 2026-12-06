"""Incompressible scalar leaf Galerkin solver with an auxiliary FFT quadrature.

At every RK stage the ONLY evolved variables are leaf coefficients/latents.
The FFT grid is reconstructed afresh, supplies global velocity and the weak
spatial action, and is discarded. A nonlinear leaf mass matrix is the exact
discrete quadrature Gram of its tangent. Polynomial and POD controls share the
same FFT action, mass rule, RK4 and adaptive projection criteria.
"""
import time
from functools import lru_cache
import numpy as np
import common as C
import model as M
import spectral
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64',True)


def blocks(field,level):
    n=2**level;m=field.shape[0]//n
    return field.reshape(n,m,n,m).transpose(0,2,1,3).reshape(n*n,m,m)


def assemble(values,ids,level,N):
    n=2**level;m=N//n
    allv=jnp.zeros((n*n,m,m)).at[ids].add(values)
    return allv.reshape(n,n,m,m).transpose(0,2,1,3).reshape(N,N)


class Solver:
    def __init__(self,nu,N=256,p=3,model=None,leaf='poly',tol=1e-4,lmin=2,lmax=5,
                 dt=None,check_dt=.025,fit_iters=8,damp=1e-10,dealias=True,
                 predictor=.025,hysteresis=.6,adapt=True,sensor_mode='euler',leaf_policy='enrich',base_p=0):
        self.nu,self.N,self.p,self.tol,self.lmin,self.lmax=nu,N,p,tol,lmin,lmax
        self.leaf,self.model,self.fit_iters,self.damp=leaf,model,fit_iters,damp
        self.check_dt,self.predictor,self.hysteresis,self.adaptive=check_dt,predictor,hysteresis,adapt
        self.sensor_mode=sensor_mode
        self.leaf_policy=leaf_policy
        self.dt=dt or min(.4/(1.5*N),.4/(nu*(2*np.pi*N/2)**2))
        self.rhs_grid,self.velocity=spectral.operators(N,nu,dealias)
        self.q=model['q'] if model else p+1
        self.k=model['k'] if model else 0
        self.base_p=base_p
        self.homogeneous=bool(model and model.get('architecture')=='homogeneous')
        self.split_pod=bool(model and model.get('trained_base_p',0)>0)
        if self.split_pod:assert model['trained_base_p']==base_p,'match the trained polynomial complement'
        self.base_ids=np.array([i*self.q+j for i in range(base_p+1) for j in range(base_p+1)])
        self.NT=self.k+len(self.base_ids)+(0 if self.homogeneous else 1)
        self.params=jax.tree_util.tree_map(jnp.asarray,model['params']) if model else None
        self.fit,self.redrender=M.fitting_functions(model['params'],self.k,fit_iters,base_p,self.homogeneous,self.split_pod) if model else (None,None)
        self.decode=lambda z,c:M.decode(self.params,z,c,self.homogeneous).at[...,self.base_ids].set(0.)
        if model:
            def project_increment(th,c,dc,G):
                q=self.q;k=self.k
                val=self.decode(th[:k],c)
                Jz=jax.jacfwd(lambda z:self.decode(z,c))(th[:k])
                parts=[Jz,jnp.eye(q*q)[:,self.base_ids]]
                if not self.homogeneous:parts.append(val[:,None])
                J=jnp.concatenate(parts,axis=1)
                GJ=jnp.einsum('ab,bcj,cd->adj',G,J.reshape(q,q,self.NT),G).reshape(J.shape)
                mass=J.T@GJ;load=GJ.T@dc
                diag=jnp.diag(mass)
                v=jnp.linalg.solve(mass+jnp.diag(damp*(diag+diag.mean())),load)
                return J@v
            self._project_increment=jax.jit(jax.vmap(project_increment,in_axes=(0,0,0,None)))
        self.kernels={};self.tables={};self.pod_fit_tables={};self.fit_reuses=0

    def pod_basis(self,l):
        base=self.base_ids if self.split_pod else np.array([0])
        return np.concatenate([np.eye(self.q**2)[:,base],self.model['pod'][l][:,:self.NT-len(base)]],axis=1)

    def table(self,l,q):
        key=l,q
        if key not in self.tables:
            m=self.N//2**l; B=C.phi((np.arange(m)+.5)/m,q)
            self.tables[key]=(B,np.linalg.pinv(B),B.T@B/m)
        return self.tables[key]

    def fit_batch(self,coef,level,previous=None):
        n=len(coef);out=np.zeros((n,self.NT));cc=np.zeros_like(coef);done=np.zeros(n,bool)
        cf=jnp.full(64,float(C.condition(level,self.nu)))
        # A current leaf already lies on its trained manifold. Reuse its
        # exact coordinates when the local coefficient transfer reproduces
        # that field to roundoff, rather than solving the same fit again.
        if previous is not None:
            for start in range(0,n,64):
                take=min(64,n-start);pr=np.pad(previous[start:start+take],((0,64-take),(0,0)))
                valid=np.isfinite(pr[:take]).all(1);pr=np.nan_to_num(pr)
                rendered=np.asarray(self.redrender(jnp.asarray(pr),cf))[:take]
                error=np.linalg.norm(rendered-coef[start:start+take],axis=1)
                exact=valid&(error<=1e-12*np.maximum(1.,np.linalg.norm(coef[start:start+take],axis=1)))
                ids=start+np.flatnonzero(exact);out[ids]=previous[ids];cc[ids]=rendered[exact];done[ids]=True
            self.fit_reuses+=int(done.sum())
        remaining=np.flatnonzero(~done)
        for start in range(0,len(remaining),64):
            ids=remaining[start:start+64];take=len(ids)
            x=np.pad(coef[ids],((0,64-take),(0,0)))
            pr=np.zeros((64,self.NT));use=np.zeros(64,bool)
            if previous is not None:
                pr[:take]=previous[ids];use[:take]=np.isfinite(pr[:take]).all(1);pr=np.nan_to_num(pr)
            t,y,e=self.fit(jnp.asarray(x),cf,jnp.asarray(pr),jnp.asarray(use))
            out[ids]=np.asarray(t)[:take];cc[ids]=np.asarray(y)[:take]
        return out,cc

    def increment_batch(self,theta,delta,level):
        G=jnp.asarray(self.table(level,self.q)[2]);out=[]
        for start in range(0,len(theta),64):
            t=theta[start:start+64];d=delta[start:start+64];take=len(t)
            t=np.pad(t,((0,64-take),(0,0)))
            if not self.homogeneous:t[take:,-1]=1.
            d=np.pad(d,((0,64-take),(0,0)))
            out.append(np.asarray(self._project_increment(jnp.asarray(t),jnp.full(64,float(C.condition(level,self.nu))),jnp.asarray(d),G))[:take])
        return np.concatenate(out)

    def project_tree(self,field,previous=None,sensor=None):
        """Greedy top-down tree from the solver state, optionally a rate predictor.

        All leaves are fitted using current field, never the reference. The
        indicator is h^2 times local vorticity RMS error, a velocity-error scale.
        Coarsening requires the lower hysteresis threshold. No face mesh balance
        is needed by this Fourier coupling; the quadtree is a nonoverlapping cover.
        """
        field=np.asarray(field)
        sensed=field if sensor is None else np.asarray(sensor)
        prev=set() if previous is None else {(g['level'],int(i)) for g in previous for i in g['ids']}
        prev_th={} if previous is None else {(g['level'],int(i)):t for g in previous if g['kind']=='dec' for i,t in zip(g['ids'],g['theta'])}
        ids=np.arange(4**self.lmin);groups=[];reduced=0;fits=0
        for l in range(self.lmin,self.lmax+1):
            if not len(ids):break
            P=blocks(field,l)[ids];PS=blocks(sensed,l)[ids]
            B,Bi,G=self.table(l,self.p+1)
            pc=np.einsum('ax,nxy,by->nab',Bi,P,Bi,optimize=True)
            sc=np.einsum('ax,nxy,by->nab',Bi,PS,Bi,optimize=True)
            pre=np.einsum('xa,nab,yb->nxy',B,pc,B,optimize=True)
            sre=np.einsum('xa,nab,yb->nxy',B,sc,B,optimize=True)
            error=np.sqrt(np.mean((PS-sre)**2,axis=(1,2)))*4.**-l
            threshold=self.tol*np.array([1. if not prev or (l,int(i)) in prev else self.hysteresis for i in ids])
            good=error<=threshold
            red=np.zeros(len(ids),bool);theta=None;rf=None
            canred=self.leaf!='poly' and l in self.model['pod'] and P.shape[1]>=2*self.q
            economical=self.leaf_policy=='economical' and self.NT<(self.p+1)**2
            cand=np.arange(len(ids)) if economical else np.flatnonzero(~good)
            if canred and len(cand):
                Br,Bri,Gr=self.table(l,self.q)
                target=np.einsum('ax,nxy,by->nab',Bri,P[cand],Bri,optimize=True).reshape(len(cand),-1)
                sensor_target=np.einsum('ax,nxy,by->nab',Bri,PS[cand],Bri,optimize=True).reshape(len(cand),-1)
                if self.leaf=='dec':
                    warm=np.array([prev_th.get((l,int(ids[i])),np.full(self.NT,np.nan)) for i in cand])
                    theta,rf=self.fit_batch(target,l,warm);fits+=len(cand)
                    if sensor is not None:
                        if self.sensor_mode=='tangent':
                            sensor_rf=rf+self.increment_batch(theta,sensor_target-target,l)
                        else:
                            _,sensor_rf=self.fit_batch(sensor_target,l,theta);fits+=len(cand)
                else:
                    basis=self.pod_basis(l)
                    if l not in self.pod_fit_tables:
                        Phi=np.einsum('xa,abj,yb->xyj',Br,basis.reshape(self.q,self.q,-1),Br,optimize=True).reshape(-1,self.NT)
                        self.pod_fit_tables[l]=np.linalg.pinv(Phi).T
                    inverse=self.pod_fit_tables[l]
                    theta=P[cand].reshape(len(cand),-1)@inverse
                    rf=theta@basis.T
                    if sensor is not None:
                        sensor_rf=(PS[cand].reshape(len(cand),-1)@inverse)@basis.T
                render=np.einsum('xa,nab,yb->nxy',Br,rf.reshape(-1,self.q,self.q),Br,optimize=True)
                # Keep the quadrature integral exactly, including finite-grid mean of high modes.
                if self.leaf=='dec' and self.base_p:
                    Bl,Bli,_=self.table(l,self.base_p+1)
                    delta=np.einsum('ax,nxy,by->nab',Bli,P[cand]-render,Bli,optimize=True)
                    theta[:,self.k:self.k+len(self.base_ids)]+=delta.reshape(len(cand),-1)
                    rf[:,self.base_ids]+=delta.reshape(len(cand),-1)
                    render+=np.einsum('xa,nab,yb->nxy',Bl,delta,Bl,optimize=True)
                else:
                    delta=P[cand].mean((1,2))-render.mean((1,2))
                    theta[:,self.k if self.leaf=='dec' else 0]+=delta
                    rf[:,0]+=delta
                    render+=delta[:,None,None]
                if sensor is None:
                    re=np.sqrt(np.mean((P[cand]-render)**2,axis=(1,2)))*4.**-l
                else:
                    sr=np.einsum('xa,nab,yb->nxy',Br,sensor_rf.reshape(-1,self.q,self.q),Br,optimize=True)
                    if self.leaf=='dec' and self.base_p:
                        ds=np.einsum('ax,nxy,by->nab',Bli,PS[cand]-sr,Bli,optimize=True)
                        sr+=np.einsum('xa,nab,yb->nxy',Bl,ds,Bl,optimize=True)
                    else:
                        sr+= (PS[cand].mean((1,2))-sr.mean((1,2)))[:,None,None]
                    re=np.sqrt(np.mean((PS[cand]-sr)**2,axis=(1,2)))*4.**-l
                accept=(re<=threshold[cand]) | ((l==self.lmax)&(re<error[cand]))
                red[cand[accept]]=True
                if accept.any():
                    groups.append(dict(level=l,kind=self.leaf,ids=ids[cand[accept]].copy(),theta=theta[accept].copy()))
                    reduced+=int(accept.sum())
            poly=(good&~red) | ((l==self.lmax)&~red)
            if poly.any():groups.append(dict(level=l,kind='poly',ids=ids[poly].copy(),theta=pc[poly].reshape(poly.sum(),-1)))
            split=~(poly|red)
            n=2**l; xx=ids[split]//n;yy=ids[split]%n
            ids=np.stack([(2*xx+dx)*(2*n)+2*yy+dy for dx in (0,1) for dy in (0,1)],axis=1).ravel()
        return groups,dict(fits=fits,reduced=reduced)

    def render_numpy(self,groups,N=None):
        N=N or self.N;out=np.zeros((N,N));neural={}
        selected=[(i,g) for i,g in enumerate(groups) if g['kind']=='dec']
        if selected:
            theta=np.concatenate([g['theta'] for _,g in selected])
            conditions=np.concatenate([np.full(len(g['ids']),float(C.condition(g['level'],self.nu))) for _,g in selected])
            coeff=M.render_batches(self.redrender,theta,conditions);offset=0
            for i,g in selected:
                count=len(g['ids']);neural[i]=coeff[offset:offset+count].reshape(-1,self.q,self.q);offset+=count
        for i,g in enumerate(groups):
            l=g['level'];m=N//2**l;t=g['theta'];kind=g['kind']
            if kind=='poly':q=self.p+1;coef=t.reshape(-1,q,q)
            elif kind=='pod':
                q=self.q
                if self.split_pod:coef=(t@self.pod_basis(l).T).reshape(-1,q,q)
                else:
                    coef=(t[:,1:]@self.model['pod'][l][:,:self.NT-1].T).reshape(-1,q,q)
                    coef[:,0,0]+=t[:,0]
            else:
                q=self.q
                coef=neural[i]
            B=C.phi((np.arange(m)+.5)/m,q)
            vals=np.einsum('xa,nab,yb->nxy',B,coef,B,optimize=True)
            view=out.reshape(2**l,m,2**l,m).transpose(0,2,1,3)
            view[g['ids']//2**l,g['ids']%2**l]=vals
        return out

    def kernel(self,groups):
        key=tuple((g['level'],g['kind'],int(np.ceil(len(g['ids'])/16))*16) for g in groups)
        if key in self.kernels:return self.kernels[key]
        specs=[];pod_inverse={}
        for l,kind,L in key:
            q=self.p+1 if kind=='poly' else self.q
            B,Bi,G=self.table(l,q);B,G,Bi=map(jnp.asarray,(B,G,Bi))
            cf=jnp.asarray(float(C.condition(l,self.nu)))
            if kind=='pod':
                basis=self.pod_basis(l)
                gram=np.kron(self.table(l,q)[2],self.table(l,q)[2])
                mass=basis.T@gram@basis;diagonal=np.diag(mass)
                pod_inverse[l]=jnp.asarray(np.linalg.inv(mass+np.diag(self.damp*(diagonal+diagonal.mean()))))
                basis=jnp.asarray(basis)
            else:basis=None
            specs.append((l,kind,q,B,G,Bi,cf,basis))
        def coefficient(t,spec):
            l,kind,q,B,G,Bi,cf,basis=spec
            if kind=='poly':return t.reshape(-1,q,q),None
            if kind=='pod':
                return (t@basis.T).reshape(-1,q,q),jnp.broadcast_to(basis,(len(t),)+basis.shape)
            def one(th):
                z=th[:self.k]
                if self.homogeneous:
                    val,J=M.homogeneous_value_jacobian(self.params,z,cf)
                    val=val.at[self.base_ids].set(0.);J=J.at[self.base_ids,:].set(0.)
                else:
                    val=self.decode(z,cf);J=jax.jacfwd(lambda zz:self.decode(zz,cf))(z)
                low=jnp.eye(q*q)[:,self.base_ids]
                tangent=jnp.concatenate([J,low] if self.homogeneous else [J,low,val[:,None]],axis=1)
                coef=val if self.homogeneous else th[-1]*val
                return coef.at[self.base_ids].set(th[self.k:self.k+len(self.base_ids)]).reshape(q,q),tangent
            return jax.vmap(one)(t)
        def evaluate(state,ids,masks):
            grid=jnp.zeros((self.N,self.N));prepared=[];neural={}
            # One fused neural batch across every trained level in this tree.
            if self.homogeneous:
                positions=[i for i,s in enumerate(specs) if s[1]=='dec']
                if positions:
                    tt=jnp.concatenate([state[i] for i in positions])
                    cc=jnp.concatenate([jnp.full(len(state[i]),specs[i][6]) for i in positions])
                    vv,jj=M.homogeneous_value_jacobian(self.params,tt[:,:self.k],cc)
                    vv=vv.at[:,self.base_ids].set(tt[:,self.k:self.k+len(self.base_ids)])
                    jj=jj.at[:,self.base_ids,:].set(0.)
                    low=jnp.broadcast_to(jnp.eye(self.q**2)[:,self.base_ids],(len(tt),self.q**2,len(self.base_ids)))
                    jj=jnp.concatenate([jj,low],axis=2);offset=0
                    for i in positions:
                        n=len(state[i]);neural[i]=(vv[offset:offset+n].reshape(n,self.q,self.q),jj[offset:offset+n]);offset+=n
            for i,(t,ix,mask,spec) in enumerate(zip(state,ids,masks,specs)):
                l,kind,q,B,G,Bi,cf,basis=spec
                coef,J=neural[i] if i in neural else coefficient(t,spec)
                val=jnp.einsum('xa,nab,yb->nxy',B,coef,B)*mask[:,None,None]
                grid=grid+assemble(val,ix,l,self.N)
                prepared.append((coef,J))
            return grid,prepared
        def rhs(state,ids,masks):
            grid,prepared=evaluate(state,ids,masks)
            rate=self.rhs_grid(grid);out=[]
            for t,ix,mask,spec,(coef,J) in zip(state,ids,masks,specs,prepared):
                l,kind,q,B,G,Bi,cf,basis=spec
                rb=blocks(rate,l)[ix];m=self.N//2**l
                if kind=='poly':
                    val=jnp.einsum('ax,nxy,by->nab',Bi,rb,Bi).reshape(t.shape)
                else:
                    b=jnp.einsum('xa,nxy,yb->nab',B,rb,B).reshape(len(t),-1)/(m*m)
                    if kind=='pod':
                        val=(b@basis)@pod_inverse[l].T
                    else:
                        GJ=jnp.einsum('ab,nbcj,cd->nadj',G,J.reshape(len(t),q,q,self.NT),G).reshape(J.shape)
                        mass=jnp.einsum('nqi,nqj->nij',J,GJ)
                        load=jnp.einsum('nqi,nq->ni',J,b)
                        diag=jnp.diagonal(mass,axis1=1,axis2=2)
                        mass=mass+jax.vmap(jnp.diag)(self.damp*(diag+diag.mean(1,keepdims=True)))
                        val=M.small_spd_solve(mass,load) if self.homogeneous else jnp.linalg.solve(mass,load[...,None])[...,0]
                    if kind=='dec' and not self.homogeneous:
                        scale=jnp.where(jnp.abs(t[:,-1])>1e-8,t[:,-1],1e-8)
                        val=val.at[:,:self.k].divide(scale[:,None])
                out.append(val*mask[:,None])
            return tuple(out)
        @jax.jit
        def advance(state,ids,masks,dt,nsteps):
            add=lambda a,b,f:tuple(x+f*y for x,y in zip(a,b))
            def step(_,st):
                k1=rhs(st,ids,masks);k2=rhs(add(st,k1,.5*dt),ids,masks)
                k3=rhs(add(st,k2,.5*dt),ids,masks);k4=rhs(add(st,k3,dt),ids,masks)
                return tuple(x+dt/6*(a+2*b+2*c+d) for x,a,b,c,d in zip(st,k1,k2,k3,k4))
            return jax.lax.fori_loop(0,nsteps,step,state)
        self.kernels[key]=(advance,jax.jit(rhs),jax.jit(lambda s,i,m:evaluate(s,i,m)[0]))
        return self.kernels[key]

    def pack(self,groups):
        state=[];ids=[];masks=[]
        for g in groups:
            L=len(g['ids']);cap=int(np.ceil(L/16))*16
            t=np.pad(g['theta'],((0,cap-L),(0,0)))
            if g['kind']=='dec' and not self.homogeneous:t[L:,-1]=1.
            ix=np.pad(g['ids'],(0,cap-L));mask=np.arange(cap)<L
            state.append(jnp.asarray(t));ids.append(jnp.asarray(ix));masks.append(jnp.asarray(mask))
        return tuple(state),tuple(ids),tuple(masks)

    def run(self,initial,outputs):
        started=time.perf_counter();self.fit_reuses=0
        if callable(initial):initial=initial()
        groups,stats=self.project_tree(initial)
        init_time=time.perf_counter()-started
        saved=[groups];t=0.;hist=[];changes=0;fit_time=init_time;steps=0
        for target in outputs:
            while t<target-1e-12:
                interval=min(self.check_dt,target-t)
                n=int(np.ceil(interval/self.dt));dt=interval/n
                state,ids,masks=self.pack(groups)
                advance,_,_=self.kernel(groups)
                new=advance(state,ids,masks,dt,n)
                new=tuple(np.asarray(x) for x in new)
                assert all(np.isfinite(x).all() for x in new),f'nonfinite at {t}'
                evolved=[dict(g,theta=x[:len(g['ids'])].copy()) for g,x in zip(groups,new)]
                count=sum(len(g['ids'])*g['theta'].shape[1] for g in groups)
                hist.append(dict(t=t,interval=interval,unknowns=count,leaves=sum(len(g['ids']) for g in groups),
                                 decoder_leaves=sum(len(g['ids']) for g in groups if g['kind']=='dec'),steps=n))
                t+=interval;steps+=n;groups=evolved
                if self.adaptive and t<outputs[-1]-1e-12:
                    tf=time.perf_counter();field=self.render_numpy(groups)
                    sensor=field+self.predictor*np.asarray(self.rhs_grid(jnp.asarray(field))) if self.predictor else None
                    updated,st=self.project_tree(field,groups,sensor)
                    changes+=int([(g['level'],g['kind'],g['ids'].tolist()) for g in groups]!=[(g['level'],g['kind'],g['ids'].tolist()) for g in updated])
                    stats['fits']+=st['fits'];groups=updated;fit_time+=time.perf_counter()-tf
            saved.append(groups)
        wall=time.perf_counter()-started
        return saved,dict(wall_seconds=wall,init_seconds=init_time,projection_seconds=fit_time,
                          steps=steps,tree_changes=changes,mean_unknowns=sum(r['unknowns']*r['interval'] for r in hist)/t,
                          mean_leaves=sum(r['leaves']*r['interval'] for r in hist)/t,
                          mean_decoder_leaves=sum(r['decoder_leaves']*r['interval'] for r in hist)/t,
                          history=hist,fits=stats['fits'],exact_fit_reuses=self.fit_reuses,fft_grid=self.N,auxiliary_grid_values=self.N**2,
                          new_kernel_shapes=len(self.kernels),dt_bound=self.dt,
                          reduced_leaf_dimension=self.NT,decoder_polynomial_degree=self.base_p,
                          decoder_architecture='homogeneous' if self.homogeneous else 'standard')
