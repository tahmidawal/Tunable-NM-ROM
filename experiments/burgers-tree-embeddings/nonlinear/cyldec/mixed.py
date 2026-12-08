"""Mixed trained/POD leaves with implicit low velocity and explicit slow complement.

The pressure constraint acts only on the independent low polynomial velocity.
The solenoidal complement is advanced by variable-step AB2; low velocity uses
BDF2 with implicit viscosity/body damping and extrapolated high/transport terms.
The full degree-aware weak action is shared by all leaf types.
"""
import common as C
import time
import numpy as np
import jax,jax.numpy as jnp
from atree import dg,tree as T
from bench import cylinder_case as CY
from solver import Solver as Base
from solenoidal import complement
from space import Space
from adapt import select,Moments
import pressure as PR
import viscous as V
import mixed_viscous as MV
import hp_flux

class Solver(Base):
    def __init__(self,artifact=None,kind='poly',q=8,base=4,reduced_max_level=None,allow_synthetic=False,**kw):
        if artifact is None:
            assert kind in ('poly','bubble');E,_=complement(q,base);k=min(8,E.shape[1]);basis=np.eye(E.shape[1],k)
            artifact=dict(q=q,base=base,k=k,params={'basis':basis},pod={l:basis for l in range(8)})
        else:
            assert allow_synthetic or ('training_reynolds' in artifact and not set(artifact['training_reynolds'])&{95.,100.})
        self.pressure_geometry=PR.geometry
        self.space=Space(artifact,kind);self.fullref=dg.Ref(self.space.q-1,2*self.space.q)
        super().__init__(p=self.space.base-1,**kw)
        self.ref=dg.Ref(self.space.base-1,self.fullref.G)
        self.reduced_max_level=self.lmax-2 if reduced_max_level is None else reduced_max_level
        Bt=jnp.asarray(self.fullref.Bt)
        def source(U,u,chi):
            target=jnp.stack([chi[:,2],jnp.zeros_like(chi[:,2])],1)
            return dg.apply(-chi[:,:1]/self.eta*u-chi[:,1:2]*(u-target),[Bt,Bt])
        flux=lambda u:jnp.stack([u[:,0:1]*u,u[:,1:2]*u]);speed=lambda u,k:2*jnp.abs(u[:,k])
        self.fullrhs=hp_flux.make_rhs(self.fullref,2,2,flux,speed,self.nu,1.,source,self.bc)
        self.vsolve=V.make_solve(1e-10);self.advance_mixed=self.make_advance_mixed()
    def setup_mixed(self,l,ii,base,z,reduced,pstart=None):
        mesh=dg.Mesh(self.fullref,l,ii,2,False,self.roots,self.lengths,self.bc,self.mask,2)
        pref,g,info=self.pressure_geometry(self.ref,l,ii,self.roots,self.lengths,CY.inflow,self.pressure_degree)
        if np.any(reduced):K,f,m=MV.assemble(self.ref,self.fullref,l,ii,reduced,self.roots,self.lengths,self.bc,self.mask,self.nu,self.eta)
        else:K,f,m=V.assemble(self.ref,l,ii,self.roots,self.lengths,self.bc,self.mask,self.nu,self.eta)
        vg=V.device(K,f,m,self.ref.P**2);n=len(l)
        b=jnp.zeros((mesh.Lp,2,self.ref.P,self.ref.P)).at[:n].set(base)
        zz=jnp.zeros((mesh.Lp,self.space.k)).at[:n].set(z);rr=jnp.zeros(mesh.Lp).at[:n].set(reduced)
        level=jnp.asarray(np.pad(l,(0,mesh.Lp-n)));rhs=g['D']@b.ravel()+g['bc']
        x,it,res=self.psolve(rhs,jnp.zeros_like(rhs),g);b=b-(g['imass']*(g['DT']@x)).reshape(b.shape)
        p=jnp.zeros_like(rhs)
        active=self.space.active(rr)
        ids=np.flatnonzero(reduced);size=1 if not len(ids) else 32*int(np.ceil(len(ids)/32))
        sparse=dict(ids=jnp.asarray(np.pad(ids,(0,size-len(ids)),constant_values=mesh.Lp-1),dtype=jnp.int32),valid=jnp.asarray(np.arange(size)<len(ids),dtype=jnp.float64))
        if pstart is not None:p=p.at[:pstart.size].set(pstart.ravel())
        else:
            # Consistent initial pressure preserves steady channel equilibria;
            # zero pressure otherwise creates a small projection startup layer.
            field=self.space.decode_sparse(b,zz,level,sparse)
            rate=self.fullrhs(field,mesh.invh,mesh.geo,mesh.chi,active)[:,:,:self.ref.P,:self.ref.P]
            p,_,_=self.psolve(-(g['D']@rate.ravel()),p,g)
        b.block_until_ready()
        return mesh,pref,g,vg,info,b,zz,rr,level,p,active,sparse
    def make_advance_mixed(self):
        space=self.space;rhs=self.fullrhs;vsolve=self.vsolve;psolve=self.psolve;P=self.ref.P
        def pack(u):return u.transpose(0,2,3,1).reshape(-1,2)
        def unpack(u):return u.reshape(-1,P,P,2).transpose(0,3,1,2)
        @jax.jit
        def advance(base,z,old,forcing_old,dz_old,p,phi,dtold,level,reduced,active,sparse,invh,geo,chi,g,vg,dt,n):
            def step(i,state):
                base,z,old,forcing_old,dz_old,p,phi,dtold,pcg,vcg,ep,ev=state
                r=jnp.where(dtold>0,dt/jnp.maximum(dtold,1e-30),0.);alpha=(1+2*r)/(1+r)
                full=space._decode_sparse(base,z,level,sparse);R=rhs(full,invh,geo,chi,active)
                low,dz=space._rate_sparse(R,z,level,sparse)
                forcing=pack(low)+(vg['K']@pack(base))/vg['mass'][:,None]
                ext=(1+r)*forcing-r*forcing_old
                hist=(1+r)*base-r*r/(1+r)*old
                b=vg['mass'][:,None]*(pack(hist)+dt*ext)+dt*pack((g['DT']@p).reshape(base.shape))
                v,iv,ve=vsolve(b,pack(base),dt,alpha,vg);tent=unpack(v)
                load=-alpha/dt*(g['D']@tent.ravel()+g['bc']);phi,ip,pe=psolve(load,phi,g)
                new=tent+(dt/alpha*g['imass']*(g['DT']@phi)).reshape(base.shape)
                zn=z+dt*((1+.5*r)*dz-.5*r*dz_old)
                return new,zn,base,forcing,dz,p+phi,phi,dt,pcg+ip,vcg+iv,jnp.maximum(ep,pe),jnp.maximum(ev,ve)
            init=(base,z,old,forcing_old,dz_old,p,phi,dtold,jnp.array(0),jnp.array(0),jnp.array(0.),jnp.array(0.))
            return jax.lax.fori_loop(0,n,step,init)
        return advance
    def timestep_mixed(self,mesh,full,reduced):
        vals=dg.napply(full,[self.fullref.B]*2);umax=max(2.,float(np.max(np.sum(abs(vals),axis=1))))
        h=mesh.h.min(1);order=np.where(reduced,self.fullref.P,self.ref.P)
        # Body damping and all low-polynomial diffusion are implicit. The
        # explicit complement keeps its own high-order diffusive step limit.
        lam=2.4*order**2*umax/h+np.where(reduced,4.2*self.nu*order**4/h**2,0.)
        return min(.001,self.dt_factor/float(lam.max()))
    def diagnostics_mixed(self,t,l,ii,full,base,p,pref,mesh,g):
        v=dg.napply(full,[self.fullref.B]*2);w=np.outer(self.fullref.w,self.fullref.w)
        force=(v*mesh.chi_np[:,:1]*w[None,None]*mesh.h.prod(1)[:,None,None,None]).sum((0,2,3))/self.eta*20
        pp=np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),1,pref.P,pref.P)
        pr=dg.evaluate(pref,2,l,ii,pp,[CY.FRONT,CY.BACK],self.roots,self.lengths)[0]
        div=float(jnp.linalg.norm(g['D']@base.ravel()+g['bc']))
        return [t,float(force[0]),float(force[1]),float(pr[0]-pr[1]),len(l),div]
    def run(self,end=8.,sample=.002,log=None,state=None,snapshot=None,adapt=True):
        start=time.perf_counter();l,ii,b=self.initial() if state is None else state
        z=np.zeros((len(l),self.space.k));reduced=np.zeros(len(l),bool)
        setup=self.setup_mixed(l,ii,b,z,reduced)
        mesh,pref,g,vg,info,b,z,rr,level,p,active,sparse=setup
        old=b;fo=jnp.zeros((mesh.Lp*self.ref.P**2,2));dzo=jnp.zeros_like(z);phi=jnp.zeros_like(p);dto=jnp.array(0.)
        initial=time.perf_counter()-start;t=0.;next_adapt=self.regrid_time
        history=[];intervals=[];changes=[];steps=pcg=vcg=regrids=fits=0;epmax=evmax=0.;weighted=weight_r=0.
        while t<end-1e-12:
            full=np.asarray(self.space.decode_sparse(b,z,level,sparse))[:len(l)]
            target=min(end,t+sample,next_adapt);dtmax=self.timestep_mixed(mesh,full,reduced)
            n=max(1,int(np.ceil((target-t)/dtmax)));dt=(target-t)/n;before=t;st=time.perf_counter()
            b,z,old,fo,dzo,p,phi,dto,ip,iv,ep,ev=self.advance_mixed(b,z,old,fo,dzo,p,phi,dto,level,rr,active,sparse,mesh.invh,mesh.geo,mesh.chi,g,vg,dt,n)
            b.block_until_ready();elapsed=time.perf_counter()-st;t=target;steps+=n;pcg+=int(ip);vcg+=int(iv)
            epmax=max(epmax,float(ep));evmax=max(evmax,float(ev));weighted+=(t-before)*len(l);weight_r+=(t-before)*int(np.sum(reduced))
            full=np.asarray(self.space.decode_sparse(b,z,level,sparse))[:len(l)]
            if not np.isfinite(full).all() or abs(full).max()>100:raise FloatingPointError(f'mixed instability at {t}')
            if not np.isfinite(float(ep)+float(ev)) or float(ep)>1e-5 or float(ev)>1e-7:raise FloatingPointError(f'linear residuals at {t}: {float(ep)}, {float(ev)}')
            history.append(self.diagnostics_mixed(t,l,ii,full,b,p,pref,mesh,g));intervals.append([before,t,elapsed,n,int(ip),int(iv)])
            if snapshot is not None:snapshot(t,l,ii,full,np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),pref.P,pref.P))
            if t>=next_adapt-1e-12:
                if adapt:
                    ta=time.perf_counter();fp=self.space.decode_sparse(b,z,level,sparse);rate=self.fullrhs(fp,mesh.invh,mesh.geo,mesh.chi,active)
                    correction=(g['imass']*(g['DT']@p)).reshape(b.shape)
                    rate=rate.at[:,:,:self.ref.P,:self.ref.P].add(correction)
                    tau=.05*mesh.h.min(1)/2.
                    pred=full+tau[:,None,None,None]*np.asarray(rate)[:len(l)]
                    nl,ni,nb,nz,nr,nfit=select(self,l,ii,full,pred,np.asarray(z)[:len(l)],reduced);fits+=nfit
                    changed=len(nl)!=len(l) or not np.array_equal(nl,l) or not np.array_equal(ni,ii) or not np.array_equal(nr,reduced)
                    if changed:
                        pp=np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),1,pref.P,pref.P);pm=Moments(pref,l,ii,pp);newp=pm.batch(nl,ni)
                        l,ii,reduced=nl,ni,nr
                        mesh,pref,g,vg,info,b,z,rr,level,p,active,sparse=self.setup_mixed(l,ii,nb,nz,nr,newp)
                        old=b;fo=jnp.zeros((mesh.Lp*self.ref.P**2,2));dzo=jnp.zeros_like(z);phi=jnp.zeros_like(p);dto=jnp.array(0.);regrids+=1
                    changes.append([t,len(l),int(np.sum(reduced)),time.perf_counter()-ta])
                next_adapt+=self.regrid_time
            if log and (len(history)%50==0 or t>=end-1e-12):
                print(log,'t',round(t,4),'leaves',len(l),'reduced',int(np.sum(reduced)),'steps',steps,'sec',round(time.perf_counter()-start,1),flush=True)
        full=np.asarray(self.space.decode_sparse(b,z,level,sparse))[:len(l)]
        self.last_coordinates=dict(base=np.asarray(b)[:len(l)].copy(),latent=np.asarray(z)[:len(l)].copy(),reduced=reduced.copy(),lev=l.copy(),idx=ii.copy())
        return (l,ii,full,np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),pref.P,pref.P)),dict(
            wall_seconds=time.perf_counter()-start,initial_seconds=initial,steps=steps,cg_iterations=pcg,velocity_iterations=vcg,
            poisson_residual_max=epmax,velocity_residual_max=evmax,mean_leaves=weighted/end,mean_reduced_leaves=weight_r/end,
            mean_unknowns=(2*self.ref.P**2*weighted+self.space.k*weight_r)/end,regrids=regrids,fit_count=fits,
            history=history,intervals=intervals,changes=changes,**info)
