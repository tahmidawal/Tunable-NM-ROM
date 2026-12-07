"""Adaptive incompressible velocity DG cylinder solver, polynomial pilot.

Projected SSPRK2 evolves velocity coefficients. Each rate includes weak
transport, LDG viscosity and explicit Brinkman force, followed by a compatible
pressure correction. This pilot pays explicit viscosity/penalty step limits.
"""
import common as C
import time
import numpy as np
from atree import dg,tree as T
from bench import cylinder_case as CY
import pressure as PR
import jax,jax.numpy as jnp

class Solver:
    def __init__(self,p=3,lmax=4,tol=.01,re=100.,eta=5e-5,smooth=.15,inset=2.,dt_factor=.8,
                 poisson_tol=1e-8,regrid_time=.025,sponge=2.,body=True,pressure_degree=None):
        self.p=p;self.ref=dg.Ref(p,2*(p+1));self.lmax=lmax;self.tol=tol;self.nu=.1/re
        self.eta=eta;self.smooth=smooth;self.inset=inset;self.dt_factor=dt_factor
        self.regrid_time=regrid_time;self.sponge=sponge;self.body=body;self.pressure_degree=pressure_degree
        self.roots=np.array(CY.ROOTS);self.lengths=np.array(CY.LENGTHS);self.hf=(self.lengths/self.roots).min()/2**lmax
        zero=lambda pts:np.zeros((2,len(pts)))
        self.bc={(0,0):(np.ones(2,int),lambda pts:np.stack([CY.inflow(pts[:,1]),0*pts[:,1]])),
                 (0,1):(np.zeros(2,int),zero),(1,0):(np.ones(2,int),zero),(1,1):(np.ones(2,int),zero)}
        Bt=jnp.asarray(self.ref.Bt)
        def source(U,u,chi):
            target=jnp.stack([chi[:,2],jnp.zeros_like(chi[:,2])],1)
            return dg.apply(-chi[:,:1]/eta*u-chi[:,1:2]*(u-target),[Bt,Bt])
        flux=lambda u:jnp.stack([u[:,0:1]*u,u[:,1:2]*u])
        speed=lambda u,k:2*jnp.abs(u[:,k])
        self.rhs,_=dg.make_rhs(self.ref,2,2,flux,speed,self.nu,1.,source,self.bc)
        self.psolve=PR.make_solver(poisson_tol)
        self.advance=self.make_advance()
    def solid(self,pts):
        delta=self.smooth*self.hf
        return .5*(1-np.tanh((CY.distance(pts)+self.inset*delta)/delta)) if self.body else np.zeros(pts.shape[:-1])
    def mask(self,pts):
        sp=np.clip((pts[:,0]-1.8)/.4,0.,1.)**2*self.sponge
        return np.stack([self.solid(pts),sp,CY.inflow(pts[:,1])])
    def q0(self,pts):
        x,y=pts.T;f=1-self.solid(pts)
        kick=.2*np.exp(-((x-.35)**2+(y-.2)**2)/.05**2)*np.sin(np.pi*y/.41) if self.body else 0*y
        return np.stack([f*CY.inflow(y),f*kick])
    def keep(self,lev,idx):
        h=2.**-lev[:,None]*(self.lengths/self.roots)[None];lo=idx*h;hi=lo+h;c=np.asarray(CY.CENTER)[None]
        near=np.linalg.norm(np.maximum(np.maximum(lo-c,c-hi),0),axis=1)
        far=np.linalg.norm(np.maximum(abs(lo-c),abs(hi-c)),axis=1)
        return (near<CY.RADIUS+1.5*self.hf)&(far>CY.RADIUS-1.5*self.hf) if self.body else np.zeros(len(lev),bool)
    def adapt(self,l,ii,u):
        top,umax=dg.sensor(self.ref,2,u,len(l));ind=(top/1.5).max(1)*2.**(3-l)
        fine=self.keep(l,ii);mark=((ind>self.tol)|fine)&(l<self.lmax)
        mark=T.neighbours(l,ii,mark,1,self.lmax,False,self.roots)
        merge=(ind<self.tol*.8*2**-(self.p+1))&~fine&(l>0)
        nl,ni,kind,src=T.regrid(l,ii,mark,merge,False,self.roots)
        changed=len(nl)!=len(l) or not (kind==0).all()
        return (nl,ni,dg.transfer(self.ref,2,u,kind,src,ni),True) if changed else (l,ii,u,False)
    def initial(self):
        l,ii=T.uniform(0,2,self.roots)
        for _ in range(self.lmax+2):
            u=dg.project(self.ref,2,l,ii,self.q0,2,self.roots,self.lengths)
            nl,ni,_,changed=self.adapt(l,ii,u)
            if not changed:break
            l,ii=nl,ni
        return l,ii,dg.project(self.ref,2,l,ii,self.q0,2,self.roots,self.lengths)
    def setup(self,l,ii,u):
        mesh=dg.Mesh(self.ref,l,ii,2,False,self.roots,self.lengths,self.bc,self.mask,2)
        pref,g,info=PR.geometry(self.ref,l,ii,self.roots,self.lengths,CY.inflow,self.pressure_degree)
        v=jnp.zeros((mesh.Lp,2,self.ref.P,self.ref.P)).at[:len(l)].set(u)
        b=g['D']@v.ravel()+g['bc'];z,it,res=self.psolve(b,jnp.zeros_like(b),g)
        v=v-(g['imass']*(g['DT']@z)).reshape(v.shape)
        v.block_until_ready()
        return mesh,pref,g,info,v,jnp.zeros_like(b)
    def make_advance(self):
        rhs=self.rhs;solve=self.psolve
        def rate(u,p,invh,geo,chi,g):
            r=rhs(u,invh,geo,chi);b=-(g['D']@r.ravel())
            p,it,res=solve(b,p,g)
            r=r+(g['imass']*(g['DT']@p)).reshape(r.shape)
            return r,p,it,res
        @jax.jit
        def advance(u,p,invh,geo,chi,g,dt,n):
            def step(i,state):
                u,p,its,err=state
                r,p,k,e=rate(u,p,invh,geo,chi,g)
                v=u+dt*r
                s,p,k2,e2=rate(v,p,invh,geo,chi,g)
                return .5*u+.5*(v+dt*s),p,its+k+k2,jnp.maximum(err,jnp.maximum(e,e2))
            return jax.lax.fori_loop(0,n,step,(u,p,jnp.array(0),jnp.array(0.)))
        return advance
    def timestep(self,mesh,u):
        vals=dg.napply(np.asarray(u)[:mesh.L],[self.ref.B]*2)
        umax=max(2.,float(np.max(np.sum(abs(vals),axis=1))))
        h=mesh.hmin;q=self.ref.P
        lam=2.4*q*q*umax/h+4.2*self.nu*q**4/h**2+(1/self.eta if self.body else 0)+self.sponge
        return self.dt_factor*1.8/lam
    def diagnostics(self,t,l,ii,u,p,pref,mesh,g):
        v=dg.napply(np.asarray(u)[:len(l)],[self.ref.B]*2)
        w=np.outer(self.ref.w,self.ref.w)
        f=(v*mesh.chi_np[:,:1]*w[None,None]).sum((2,3))*mesh.h.prod(1)[:,None]/self.eta
        force=f.sum(0)*20
        pp=np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),1,pref.P,pref.P)
        probes=dg.evaluate(pref,2,l,ii,pp,np.array([CY.FRONT,CY.BACK]),self.roots,self.lengths)[0]
        div=float(jnp.linalg.norm(g['D']@u.ravel()+g['bc']))
        return [float(t),*map(float,force),float(probes[0]-probes[1]),int(len(l)),div]
    def run(self,end=8.,sample=.002,log=None,state=None,snapshot=None):
        start=time.perf_counter();l,ii,u=self.initial() if state is None else state
        mesh,pref,g,info,u,p=self.setup(l,ii,u);initial=time.perf_counter()-start
        t=0.;nstep=0;cg=0;maxres=0.;regrids=0;weighted=0.;history=[];intervals=[];changes=[]
        next_adapt=self.regrid_time
        while t<end-1e-12:
            target=min(end,t+sample,next_adapt);dtmax=self.timestep(mesh,u)
            n=max(1,int(np.ceil((target-t)/dtmax)));dt=(target-t)/n;old=t;nl=len(l)
            st=time.perf_counter();u,p,it,res=self.advance(u,p,mesh.invh,mesh.geo,mesh.chi,g,dt,n);u.block_until_ready()
            elapsed=time.perf_counter()-st;t=target;nstep+=n;cg+=int(it);maxres=max(maxres,float(res));weighted+=(t-old)*nl
            if not np.isfinite(np.asarray(u)).all() or float(jnp.max(jnp.abs(u)))>100:raise FloatingPointError(f'unstable at {t}')
            if not np.isfinite(float(res)) or float(res)>1e-5:raise FloatingPointError(f'Poisson residual {float(res)} at {t}')
            history.append(self.diagnostics(t,l,ii,u,p,pref,mesh,g));intervals.append([old,t,elapsed,n,int(it)])
            if snapshot is not None:snapshot(t,l,ii,np.asarray(u)[:len(l)],np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),pref.P,pref.P))
            if t>=next_adapt-1e-12:
                l2,i2,u2,changed=self.adapt(l,ii,np.asarray(u)[:len(l)])
                if changed:
                    l,ii=l2,i2;ts=time.perf_counter();mesh,pref,g,info,u,p=self.setup(l,ii,u2);regrids+=1
                    changes.append([t,len(l),time.perf_counter()-ts])
                next_adapt+=self.regrid_time
            if log and (len(history)%50==0 or t>=end-1e-12):
                print(log,'t',round(t,4),'leaves',len(l),'steps',nstep,'cg',round(cg/max(1,2*nstep),1),'sec',round(time.perf_counter()-start,1),flush=True)
        return (l,ii,np.asarray(u)[:len(l)],np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),pref.P,pref.P)),dict(
            wall_seconds=time.perf_counter()-start,initial_seconds=initial,steps=nstep,cg_iterations=cg,poisson_residual_max=maxres,
            mean_leaves=weighted/end,mean_unknowns=weighted/end*2*self.ref.P**2,regrids=regrids,history=history,intervals=intervals,changes=changes,**info)
