"""Verify mixed low implicit block against its actual richer weak action."""
import common as C
import numpy as np
import jax.numpy as jnp
from atree import dg,tree as T
from solver import Solver
from solenoidal import complement
import hp_flux,mixed_viscous as V
sv=Solver(p=3,lmax=2);P=4;Q=8;ref=dg.Ref(P-1,2*Q);gr=dg.Ref(Q-1,2*Q)
l,ii=T.uniform(0,2,sv.roots);mark=np.zeros(len(l),bool);mark[4]=True;l,ii,*_=T.regrid(l,ii,mark,np.zeros(len(l),bool),False,sv.roots)
mesh=dg.Mesh(gr,l,ii,2,False,sv.roots,sv.lengths,sv.bc,sv.mask,2);rng=np.random.default_rng(2026120701)
Bt=jnp.asarray(gr.Bt)
def source(U,u,chi):
    target=jnp.stack([chi[:,2],jnp.zeros_like(chi[:,2])],1)
    return dg.apply(-chi[:,:1]/sv.eta*u-chi[:,1:2]*(u-target),[Bt,Bt])
rhs=hp_flux.make_rhs(gr,2,2,lambda u:jnp.zeros((2,)+u.shape),lambda u,k:jnp.zeros(u.shape[:1]+u.shape[2:]),sv.nu,1.,source,sv.bc)
rows=[]
for mode in ('polynomial','mixed','rich'):
    reduced=np.zeros(len(l),bool) if mode=='polynomial' else (rng.random(len(l))>.5 if mode=='mixed' else np.ones(len(l),bool))
    K,f,m=V.assemble(ref,gr,l,ii,reduced,sv.roots,sv.lengths,sv.bc,sv.mask,sv.nu,sv.eta)
    u=rng.normal(size=(len(l),2,P,P));full=np.zeros((mesh.Lp,2,Q,Q));full[:len(l),:,:P,:P]=u
    active=np.zeros((mesh.Lp,1,Q,Q));active[:len(l)]=reduced[:,None,None,None];active[:,:,:P,:P]=1
    expected=np.asarray(rhs(jnp.asarray(full),mesh.invh,mesh.geo,mesh.chi,jnp.asarray(active)))[:len(l),:,:P,:P]
    x=u.transpose(0,2,3,1).reshape(-1,2);actual=((-K@x+f)/m[:,None]).reshape(len(l),P,P,2).transpose(0,3,1,2)
    err=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected));assert err<1e-12
    rows.append(dict(mode=mode,relative_action_gap=err));print(rows[-1],flush=True)
C.save(C.HERE/'evidence/mixed_viscous.json',dict(meta=C.metadata(),checks=rows))
