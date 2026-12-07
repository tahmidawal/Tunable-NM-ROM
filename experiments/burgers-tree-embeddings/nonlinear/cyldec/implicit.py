"""Incremental BDF2 pressure projection with implicit LDG viscosity and body drag.

The polynomial spatial equations match the explicit pilot. Variable-step BDF2
with extrapolated transport uses one velocity solve and one pressure correction.
"""
import common as C
import time
import numpy as np
from atree import dg,tree as T
from solver import Solver as Explicit
import viscous as V
import jax,jax.numpy as jnp

def between(ref,l,ii,value,nl,ni):
    old=T.Index(l,ii);same=old.find(nl,ni);par=old.find(np.maximum(nl-1,0),ni//2)
    kind=np.where(same>=0,0,np.where((nl>0)&(par>=0),1,2));src=np.zeros((len(nl),4),int)
    src[kind==0,0]=same[kind==0];src[kind==1,0]=par[kind==1]
    s=kind==2
    if s.any():
        cl,ci=T._children(nl[s],ni[s]);src[s]=old.find(cl,ci).reshape(-1,4);assert (src[s]>=0).all()
    return dg.transfer(ref,2,value,kind,src,ni)

class Solver(Explicit):
    def __init__(self,*args,velocity_tol=1e-10,**kw):
        super().__init__(*args,**kw)
        flux=lambda u:jnp.stack([u[:,0:1]*u,u[:,1:2]*u]);speed=lambda u,k:2*jnp.abs(u[:,k])
        self.advection,_=dg.make_rhs(self.ref,2,2,flux,speed,0.,bc=self.bc)
        self.vsolve=V.make_solve(velocity_tol);self.advance_im=self.make_implicit()
    def viscous(self,l,ii):
        K,f,m=V.assemble(self.ref,l,ii,self.roots,self.lengths,self.bc,self.mask,self.nu,self.eta)
        return V.device(K,f,m,self.ref.P**2)
    def make_implicit(self):
        adv=self.advection;vsolve=self.vsolve;psolve=self.psolve;P=self.ref.P
        def pack(u):return u.transpose(0,2,3,1).reshape(-1,2)
        def unpack(v):return v.reshape(-1,P,P,2).transpose(0,3,1,2)
        @jax.jit
        def advance(u,old,p,phi,dtold,invh,geo,g,vg,dt,n):
            def step(i,state):
                u,old,p,phi,dtold,ip,iv,ep,ev,tent=state
                ratio=dt/jnp.maximum(dtold,1e-30);fresh=dtold<=0
                r=jnp.where(fresh,0.,ratio);alpha=(1+2*r)/(1+r)
                transport=(1+r)*adv(u,invh,geo,jnp.zeros(1))-r*adv(old,invh,geo,jnp.zeros(1))
                hist=(1+r)*u-r*r/(1+r)*old
                press=pack((g['DT']@p).reshape(u.shape))
                b=vg['mass'][:,None]*pack(hist+dt*transport)+dt*(vg['force']+press)
                v,ki,ei=vsolve(b,pack(u),dt,alpha,vg);tent=unpack(v)
                rhs=-alpha/dt*(g['D']@tent.ravel()+g['bc'])
                phi,kp,ee=psolve(rhs,phi,g)
                new=tent+(dt/alpha*g['imass']*(g['DT']@phi)).reshape(u.shape)
                return new,u,p+phi,phi,dt,ip+kp,iv+ki,jnp.maximum(ep,ee),jnp.maximum(ev,ei),tent
            return jax.lax.fori_loop(0,n,step,(u,old,p,phi,dtold,jnp.array(0),jnp.array(0),jnp.array(0.),jnp.array(0.),u))
        return advance
    def timestep(self,mesh,u):
        vals=dg.napply(np.asarray(u)[:mesh.L],[self.ref.B]*2)
        umax=max(2.,float(np.max(np.sum(abs(vals),axis=1))))
        return min(.001,self.dt_factor*1.0*mesh.hmin/(2.4*self.ref.P**2*umax))
    def run(self,end=8.,sample=.002,log=None,state=None,snapshot=None):
        start=time.perf_counter();l,ii,u=self.initial() if state is None else state
        mesh,pref,g,info,u,p=self.setup(l,ii,u);vg=self.viscous(l,ii);initial=time.perf_counter()-start
        old=u;phi=jnp.zeros_like(p);dtold=jnp.array(0.);t=0.;nstep=0;cg=0;vcg=0;maxres=0.;vmax=0.;regrids=0;weighted=0.
        history=[];intervals=[];changes=[];force_gaps=[];next_adapt=self.regrid_time
        while t<end-1e-12:
            target=min(end,t+sample,next_adapt);dtmax=self.timestep(mesh,u)
            n=max(1,int(np.ceil((target-t)/dtmax)));dt=(target-t)/n;previous=t;nl=len(l)
            st=time.perf_counter()
            u,old,p,phi,dtold,ip,iv,ep,ev,tent=self.advance_im(u,old,p,phi,dtold,mesh.invh,mesh.geo,g,vg,dt,n);u.block_until_ready()
            elapsed=time.perf_counter()-st;t=target;nstep+=n;cg+=int(ip);vcg+=int(iv);maxres=max(maxres,float(ep));vmax=max(vmax,float(ev));weighted+=(t-previous)*nl
            if not np.isfinite(np.asarray(u)).all() or float(jnp.max(jnp.abs(u)))>100:raise FloatingPointError(f'unstable at {t}')
            if not np.isfinite(float(ep)+float(ev)) or float(ep)>1e-5 or float(ev)>1e-7:raise FloatingPointError(f'linear residuals {float(ep)}, {float(ev)} at {t}')
            hist=self.diagnostics(t,l,ii,u,p,pref,mesh,g)
            thist=self.diagnostics(t,l,ii,tent,p,pref,mesh,g)
            force_gaps.append([t,hist[1]-thist[1],hist[2]-thist[2]])
            # Report force from final physical velocity. The implicit-stage gap is retained.
            history.append(hist);intervals.append([previous,t,elapsed,n,int(ip),int(iv)])
            if snapshot is not None:snapshot(t,l,ii,np.asarray(u)[:len(l)],np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),pref.P,pref.P))
            if t>=next_adapt-1e-12:
                l2,i2,u2,changed=self.adapt(l,ii,np.asarray(u)[:len(l)])
                if changed:
                    ts=time.perf_counter();pp=np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),1,pref.P,pref.P)
                    pp=between(pref,l,ii,pp,l2,i2);l,ii=l2,i2
                    mesh,pref,g,info,u,p=self.setup(l,ii,u2);p=p.at[:pp.size].set(pp.ravel());vg=self.viscous(l,ii)
                    old=u;phi=jnp.zeros_like(p);dtold=jnp.array(0.);regrids+=1;changes.append([t,len(l),time.perf_counter()-ts])
                next_adapt+=self.regrid_time
            if log and (len(history)%50==0 or t>=end-1e-12):
                print(log,'t',round(t,4),'leaves',len(l),'steps',nstep,'pcg',round(cg/max(1,nstep),1),'vcg',round(vcg/max(1,nstep),1),'sec',round(time.perf_counter()-start,1),flush=True)
        return (l,ii,np.asarray(u)[:len(l)],np.asarray(p)[:len(l)*pref.P**2].reshape(len(l),pref.P,pref.P)),dict(
            wall_seconds=time.perf_counter()-start,initial_seconds=initial,steps=nstep,cg_iterations=cg,velocity_iterations=vcg,
            poisson_residual_max=maxres,velocity_residual_max=vmax,mean_leaves=weighted/end,mean_unknowns=weighted/end*2*self.ref.P**2,
            regrids=regrids,history=history,intervals=intervals,changes=changes,implicit_force_gaps=force_gaps,**info)
