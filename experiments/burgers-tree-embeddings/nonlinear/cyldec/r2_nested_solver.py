"""Incompressible replacement leaves: eight fixed moments plus trained state.

The fixed/native velocity subspace has the verified implicit weak LDG/Brinkman
operator. Learned coordinates replace polynomial coefficients and evolve via
their weak tangent projection. Their checked pressure kernel permits the exact
linear compatible tree projection, with no hidden evolved quadratic block.
"""
import common as C
import time
import numpy as np
import jax,jax.numpy as jnp
from atree import dg
from bench import cylinder_case as CY
from solver import Solver as Base
from r2_nested_space import Space
from r2_nested_adapt import select,eligible
from adapt import Moments
import r2_linear as L
import direct_pressure as DP
import pressure as PR
import hp_flux

class Solver(Base):
    def __init__(self,artifact,kind='trained',reduced_max_level=3,pressure_backend='direct',allow_synthetic=False,native_step_factor=1.6,**kw):
        assert allow_synthetic or set(artifact['training_reynolds'])=={90.,110.}
        self.space=Space(artifact,kind);self.fullref=dg.Ref(self.space.q-1,2*self.space.q)
        super().__init__(p=2,**kw);self.ref=dg.Ref(2,self.fullref.G)
        self.reduced_max_level=reduced_max_level;self.pressure_backend=pressure_backend;self.native_step_factor=native_step_factor
        self.psolve=DP.make_solver() if pressure_backend=='direct' else PR.make_solver(kw.get('poisson_tol',1e-8))
        self.vsolve=L.make_velocity_solver();Bt=jnp.asarray(self.fullref.Bt)
        def source(U,u,chi):
            target=jnp.stack([chi[:,2],jnp.zeros_like(chi[:,2])],axis=1)
            return dg.apply(-chi[:,:1]/self.eta*u-chi[:,1:2]*(u-target),[Bt,Bt])
        flux=lambda u:jnp.stack([u[:,0:1]*u,u[:,1:2]*u]);speed=lambda u,k:2*jnp.abs(u[:,k])
        self.fullrhs=hp_flux.make_rhs(self.fullref,2,2,flux,speed,self.nu,1.,source,self.bc)
        self.decode=jax.jit(self._decode);self.advance_r2=self.make_advance_r2()

    def _decode(self,c,z,level,reduced,sparse):
        return self.space._decode(c,z,level,reduced,sparse['patterns'],sparse)

    def fixed_image(self,c,reduced,patterns):
        return self.space.fixed_image(c,reduced,patterns)

    def setup_r2(self,l,ii,b,a,z,reduced,ranks,pstart=None):
        mesh=dg.Mesh(self.fullref,l,ii,2,False,self.roots,self.lengths,self.bc,self.mask,2)
        pref,g,info,B=L.geometry(self.fullref,l,ii,reduced,np.asarray(self.space.F),np.asarray(self.space.E),
                               self.roots,self.lengths,CY.inflow,self.pressure_backend,self.space.bank_np)
        K,f,vol=L.diffusion(self.fullref,l,ii,reduced,B,self.roots,self.lengths,self.bc,self.mask,self.nu,self.eta)
        n=len(l);patterns=np.asarray(g['patterns'])[:n];fixed_counts=np.asarray(g['fixed_count'])[:n]
        vg=L.device(K,f,vol,reduced,fixed_counts);
        if self.space.kind in ('trained','pod'):assert np.all(np.asarray(ranks)[reduced]>fixed_counts[reduced]),'Learned coordinates are not the majority'
        rr=jnp.asarray(np.r_[reduced,np.zeros(mesh.Lp-n,bool)],dtype=jnp.float64)
        c=np.zeros((n,18));c[~reduced]=b[~reduced].reshape(-1,18);c[reduced]=a[reduced]
        c=jnp.asarray(np.pad(c,((0,mesh.Lp-n),(0,0))));z=jnp.asarray(np.pad(z,((0,mesh.Lp-n),(0,0))))
        level=jnp.asarray(np.pad(l,(0,mesh.Lp-n)));ids=np.flatnonzero(reduced)
        size=1 if not len(ids) else 32*int(np.ceil(len(ids)/32))
        sparse=dict(rank=jnp.asarray(np.pad(ranks,(0,mesh.Lp-n))),patterns=g['patterns'],ids=jnp.asarray(np.pad(ids,(0,size-len(ids)),constant_values=mesh.Lp-1),dtype=jnp.int32),
                    valid=jnp.asarray(np.arange(size)<len(ids),dtype=jnp.float64))
        load=g['D']@c.ravel()+g['bc'];phi,_,_=self.psolve(load,jnp.zeros_like(load),g)
        c=c-(g['imass']*(g['DT']@phi)).reshape(c.shape);p=jnp.zeros_like(load)
        active=self.space.active(rr)
        if pstart is not None:p=p.at[:pstart.size].set(pstart.ravel())
        else:
            full=self.decode(c,z,level,rr,sparse);R=self.fullrhs(full,mesh.invh,mesh.geo,mesh.chi,active)
            frame=self.space._frame(z,level,sparse['patterns'],sparse);dc,_=self.space._rate(R,frame,rr,sparse['patterns'],sparse)
            p,_,_=self.psolve(-(g['D']@dc.ravel()),p,g)
        c.block_until_ready()
        return mesh,pref,g,vg,info,c,z,rr,level,p,active,sparse

    def make_advance_r2(self):
        rhs=self.fullrhs;space=self.space;vsolve=self.vsolve;psolve=self.psolve
        @jax.jit
        def advance(c,z,old,forcing_old,dz_old,p,phi,dtold,level,reduced,active,sparse,invh,geo,chi,g,vg,dt,n):
            def step(i,state):
                c,z,old,forcing_old,dz_old,p,phi,dtold,pcg,vcg,ep,ev=state
                r=jnp.where(dtold>0,dt/jnp.maximum(dtold,1e-30),0.);alpha=(1+2*r)/(1+r)
                full=self._decode(c,z,level,reduced,sparse);R=rhs(full,invh,geo,chi,active)
                frame=space._frame(z,level,sparse['patterns'],sparse);dc,dz=space._rate(R,frame,reduced,sparse['patterns'],sparse)
                dc=dc.ravel()
                forcing=dc+(vg['K']@c.ravel())/vg['mass']
                ext=(1+r)*forcing-r*forcing_old;hist=(1+r)*c-r*r/(1+r)*old
                load=vg['mass']*(hist.ravel()+dt*ext)+dt*(g['DT']@p)
                tent,iv,ve=vsolve(load,c.ravel(),dt,alpha,vg)
                pressure_load=-alpha/dt*(g['D']@tent+g['bc']);phi,ip,pe=psolve(pressure_load,phi,g)
                new=(tent+dt/alpha*g['imass']*(g['DT']@phi)).reshape(c.shape)*vg['active']
                zn=z+dt*((1+.5*r)*dz-.5*r*dz_old)
                return new,zn,c,forcing,dz,p+phi,phi,dt,pcg+ip,vcg+iv,jnp.maximum(ep,pe),jnp.maximum(ev,ve)
            initial=(c,z,old,forcing_old,dz_old,p,phi,dtold,jnp.array(0),jnp.array(0),jnp.array(0.),jnp.array(0.))
            return jax.lax.fori_loop(0,n,step,initial)
        return advance

    def timestep_r2(self,mesh,full,reduced):
        values=dg.napply(full,[self.fullref.B]*2);umax=max(2.,float(np.max(np.sum(abs(values),axis=1))))
        h=mesh.h.min(1);order=np.where(reduced,self.space.q,3)
        lam=2.4*order**2*umax/h+np.where(reduced,4.2*self.nu*order**4/h**2,0.)
        native=~np.asarray(reduced);native_bound=float(np.max(2.4*9*umax/h[native])) if native.any() else 0.
        return min(.001,self.dt_factor/float(lam.max()),self.native_step_factor/max(native_bound,1e-30))

    def diagnostics_r2(self,t,l,ii,full,c,p,pref,mesh,g):
        v=dg.napply(full,[self.fullref.B]*2);w=np.outer(self.fullref.w,self.fullref.w)
        force=(v*mesh.chi_np[:,:1]*w[None,None]*mesh.h.prod(1)[:,None,None,None]).sum((0,2,3))/self.eta*20
        pp=np.asarray(p)[:len(l)*4].reshape(len(l),1,2,2)
        probes=dg.evaluate(pref,2,l,ii,pp,[CY.FRONT,CY.BACK],self.roots,self.lengths)[0]
        div=float(jnp.linalg.norm(g['D']@c.ravel()+g['bc']))
        return [t,float(force[0]),float(force[1]),float(probes[0]-probes[1]),len(l),div]

    def run(self,end=8.,sample=.002,log=None,state=None,snapshot=None,adapt=True):
        start=time.perf_counter();l,ii,b=self.initial() if state is None else state
        a=np.zeros((len(l),18));z=np.zeros((len(l),self.space.k));reduced=np.zeros(len(l),bool);ranks=np.zeros(len(l),int)
        mesh,pref,g,vg,info,c,z,rr,level,p,active,sparse=self.setup_r2(l,ii,b,a,z,reduced,ranks)
        old=c;fo=jnp.zeros(c.size);dzo=jnp.zeros_like(z);phi=jnp.zeros_like(p);dto=jnp.array(0.)
        initial=time.perf_counter()-start;t=0.;next_adapt=self.regrid_time
        history=[];intervals=[];changes=[];activity=[];steps=pcg=vcg=regrids=fits=guards=rank_switches=0;epmax=evmax=kernel=0.
        weighted=weight_r=weighted_fixed=weighted_native=weighted_latent=weight_wake=weight_wake_r=area_wake=area_r=0.
        initial_leaves=len(l)
        ih=2.**-l[:,None]*(self.lengths/self.roots)[None];ilo=ii*ih;ihi=ilo+ih
        iw=(ilo[:,0]>=.26)&(ihi[:,0]<=1.8)&(ilo[:,1]>0)&(ihi[:,1]<.41)
        initial_wake_leaves=int(np.sum(iw));initial_wake_area=float(np.sum(ih.prod(1)[iw]))
        while t<end-1e-12:
            full=np.asarray(self.decode(c,z,level,rr,sparse))[:len(l)]
            target=min(end,t+sample,next_adapt);dtmax=self.timestep_r2(mesh,full,reduced)
            n=max(1,int(np.ceil((target-t)/dtmax)));dt=(target-t)/n;before=t;st=time.perf_counter()
            c,z,old,fo,dzo,p,phi,dto,ip,iv,ep,ev=self.advance_r2(c,z,old,fo,dzo,p,phi,dto,level,rr,active,sparse,mesh.invh,mesh.geo,mesh.chi,g,vg,dt,n)
            c.block_until_ready();elapsed=time.perf_counter()-st;t=target;steps+=n;pcg+=int(ip);vcg+=int(iv)
            epmax=max(epmax,float(ep));evmax=max(evmax,float(ev));kernel=max(kernel,info['learned_pressure_kernel_max'])
            duration=t-before;nr=int(np.sum(reduced));weighted+=duration*len(l);weight_r+=duration*nr
            pattern=np.asarray(g['patterns'])[:len(l)];counts=self.space.counts(reduced,pattern,ranks)
            weighted_native+=duration*counts['native_unknowns'];weighted_fixed+=duration*counts['fixed_reduced_unknowns'];weighted_latent+=duration*counts['reduced_coordinates']
            h=2.**-l[:,None]*(self.lengths/self.roots)[None];lo=ii*h;hi=lo+h
            wake=(lo[:,0]>=.26)&(hi[:,0]<=1.8)&(lo[:,1]>0)&(hi[:,1]<.41)
            weight_wake+=duration*int(np.sum(wake));weight_wake_r+=duration*nr
            area_wake+=duration*float(np.sum(h.prod(1)[wake]));area_r+=duration*float(np.sum(h.prod(1)[reduced]))
            full=np.asarray(self.decode(c,z,level,rr,sparse))[:len(l)]
            if not np.isfinite(full).all() or abs(full).max()>100:raise FloatingPointError(f'replacement instability at {t}')
            if not np.isfinite(float(ep)+float(ev)) or float(ep)>1e-5 or float(ev)>1e-7:raise FloatingPointError(f'linear residuals at {t}: {float(ep)}, {float(ev)}')
            history.append(self.diagnostics_r2(t,l,ii,full,c,p,pref,mesh,g));intervals.append([before,t,elapsed,n,int(ip),int(iv)])
            if len(history)%50==0 or t>=end-1e-12:
                ca=np.asarray(c)[:len(l)][reduced];ff=full[reduced].reshape(nr,2*self.space.q**2);volume=h.prod(1)[reduced]
                fixed=np.sum(ca*ca,axis=1);fb=self.space.bank_np['F'][pattern[reduced]]
                means=np.einsum('nvd,nd->nv',fb[:,[0,self.space.q**2],:],ca)
                high=np.maximum(np.sum(ff*ff,axis=1)-fixed,0.)
                fluct=np.maximum(fixed-np.sum(means*means,axis=1),0.)
                activity.append([t,float(np.linalg.norm(np.asarray(z)[:len(l)][reduced])),
                    float(np.linalg.norm(np.asarray(dzo)[:len(l)][reduced])),
                    float(np.sum(volume*high)),float(np.sum(volume*fluct)),nr])
            if snapshot is not None:snapshot(t,l,ii,full,np.asarray(p)[:len(l)*4].reshape(len(l),2,2))
            if t>=next_adapt-1e-12:
                if adapt:
                    ta=time.perf_counter();fp=self.decode(c,z,level,rr,sparse);rate=self.fullrhs(fp,mesh.invh,mesh.geo,mesh.chi,active)
                    grad=(g['imass']*(g['DT']@p)).reshape(c.shape)
                    rate=rate+self.fixed_image(grad,rr,g['patterns']);tau=.05*mesh.h.min(1)/2.
                    pred=full+tau[:,None,None,None]*np.asarray(rate)[:len(l)]
                    ca=np.asarray(c)[:len(l)]*reduced[:,None]
                    nl,ni,nb,na,nz,nr,new_ranks,selection=select(self,l,ii,full,pred,ca,np.asarray(z)[:len(l)],reduced,np.asarray(g['patterns'])[:len(l)],ranks)
                    fits+=selection['fit_count'];guards+=selection['pressure_guard_refinements']
                    changed=len(nl)!=len(l) or not np.array_equal(nl,l) or not np.array_equal(ni,ii) or not np.array_equal(nr,reduced)
                    if changed:
                        pp=np.asarray(p)[:len(l)*4].reshape(len(l),1,2,2);pm=Moments(pref,l,ii,pp);newp=pm.batch(nl,ni)
                        l,ii,reduced,ranks=nl,ni,nr,new_ranks
                        mesh,pref,g,vg,info,c,z,rr,level,p,active,sparse=self.setup_r2(l,ii,nb,na,nz,nr,ranks,newp)
                        old=c;fo=jnp.zeros(c.size);dzo=jnp.zeros_like(z);phi=jnp.zeros_like(p);dto=jnp.array(0.);regrids+=1
                    elif not np.array_equal(new_ranks,ranks):
                        rank_switches+=int(np.sum(new_ranks!=ranks));ranks=new_ranks
                        z=jnp.asarray(np.pad(nz,((0,mesh.Lp-len(l)),(0,0))))
                        sparse=dict(sparse,rank=jnp.asarray(np.pad(ranks,(0,mesh.Lp-len(l)))))
                        old=c;fo=jnp.zeros(c.size);dzo=jnp.zeros_like(z);phi=jnp.zeros_like(p);dto=jnp.array(0.)
                    eh=2.**-l[:,None]*(self.lengths/self.roots)[None];elo=ii*eh;ehi=elo+eh
                    ew=(elo[:,0]>=.26)&(ehi[:,0]<=1.8)&(elo[:,1]>0)&(ehi[:,1]<.41)
                    changes.append([t,len(l),int(np.sum(reduced)),time.perf_counter()-ta,
                        int(np.sum(ew)),float(np.sum(eh.prod(1)[ew])),float(np.sum(eh.prod(1)[reduced])),
                        self.space.counts(reduced,np.asarray(g['patterns'])[:len(l)],ranks)['fixed_reduced_unknowns'],
                        self.space.counts(reduced,np.asarray(g['patterns'])[:len(l)],ranks)['reduced_coordinates']])
                next_adapt+=self.regrid_time
            if log and (len(history)%50==0 or t>=end-1e-12):
                print(log,'t',round(t,4),'leaves',len(l),'reduced',int(np.sum(reduced)),'steps',steps,'sec',round(time.perf_counter()-start,1),flush=True)
        full=np.asarray(self.decode(c,z,level,rr,sparse))[:len(l)]
        self.last_coordinates=dict(rank=ranks.copy(),pattern=np.asarray(g['patterns'])[:len(l)].copy(),fixed_count=np.asarray(g['fixed_count'])[:len(l)].copy(),backbone=np.asarray(c)[:len(l)].copy(),latent=np.asarray(z)[:len(l)].copy(),reduced=reduced.copy(),lev=l.copy(),idx=ii.copy())
        total=weighted_native+weighted_fixed+weighted_latent
        wake_total=18*(weight_wake-weight_wake_r)+weighted_fixed+weighted_latent
        return (l,ii,full,np.asarray(p)[:len(l)*4].reshape(len(l),2,2)),dict(
            wall_seconds=time.perf_counter()-start,initial_seconds=initial,initial_leaves=initial_leaves,
            initial_wake_leaves=initial_wake_leaves,initial_wake_area=initial_wake_area,
            steps=steps,cg_iterations=pcg,velocity_iterations=vcg,poisson_residual_max=epmax,velocity_residual_max=evmax,
            mean_leaves=weighted/end,mean_reduced_leaves=weight_r/end,mean_unknowns=total/end,
            mean_native_unknowns=weighted_native/end,mean_fixed_reduced_unknowns=weighted_fixed/end,mean_reduced_coordinates=weighted_latent/end,
            reduced_coordinate_fraction=weighted_latent/max(total,1e-30),wake_reduced_leaf_fraction=weight_wake_r/max(weight_wake,1e-30),
            wake_reduced_area_fraction=area_r/max(area_wake,1e-30),wake_reduced_coordinate_fraction=weighted_latent/max(wake_total,1e-30),
            learned_coordinate_fraction=weighted_latent/max(total,1e-30) if self.space.kind=='trained' else 0.,
            learned_pressure_kernel_max=kernel,regrids=regrids,fit_count=fits,pressure_guard_refinements=guards,
            rank_switches=rank_switches,final_rank_histogram={str(k):int(np.sum(ranks[reduced]==k)) for k in np.unique(ranks[reduced])},
            history=history,intervals=intervals,changes=changes,coordinate_activity=activity,
            activity_columns=['time','latent_norm','latent_rate_norm','learned_field_energy','fixed_nonmean_field_energy','reduced_leaves'],
            change_columns=['time','leaves','reduced_leaves','adapt_seconds','wake_leaves','wake_area','reduced_area','fixed_reduced_coordinates','reduced_coordinates'],
            **{k:v for k,v in info.items() if k!='learned_pressure_kernel_max'})
