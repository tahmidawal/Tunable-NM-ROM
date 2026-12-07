"""Matched polynomial action and representation pressure compatibility fixtures."""
import common as C
import numpy as np
import jax,jax.numpy as jnp
from atree import dg,tree as T
from bench import cylinder_case as CY
import model as M
from solenoidal import complement
from space import Space
import pressure as PR
import hp_flux
from solver import Solver
rng=np.random.default_rng(2026120701);q=8;base=4;k=8
E,_=complement(q,base);basis=np.linalg.qr(rng.normal(size=(E.shape[1],k)))[0];params=M.init(jax.random.PRNGKey(2026120701),basis,32)
artifact=dict(q=q,base=base,k=k,params=params,pod={l:basis for l in range(6)})
sv=Solver(p=3,lmax=2);l,ii=T.uniform(0,2,sv.roots);mark=np.zeros(len(l),bool);mark[4]=True;l,ii,*_=T.regrid(l,ii,mark,np.zeros(len(l),bool),False,sv.roots)
ref=dg.Ref(q-1,2*q);lowref=dg.Ref(base-1,2*q);pref=dg.Ref(base-2,2*q)
mesh=dg.Mesh(ref,l,ii,2,False,sv.roots,sv.lengths,sv.bc,sv.mask,2);lm=dg.Mesh(lowref,l,ii,2,False,sv.roots,sv.lengths,sv.bc,sv.mask,2)
u=np.zeros((mesh.Lp,2,base,base));u[:len(l)]=rng.normal(size=(len(l),2,base,base))
full=np.zeros((mesh.Lp,2,q,q));full[:,:,:base,:base]=u
flux=lambda u:jnp.stack([u[:,0:1]*u,u[:,1:2]*u]);speed=lambda u,k:2*jnp.abs(u[:,k])
rhs,_=dg.make_rhs(lowref,2,2,flux,speed,.001,bc=sv.bc);hrhs=hp_flux.make_rhs(ref,2,2,flux,speed,.001,bc=sv.bc)
space=Space(artifact);active=space.active(jnp.zeros(mesh.Lp))
expected=np.asarray(rhs(jnp.asarray(u),lm.invh,lm.geo,lm.chi));actual=np.asarray(hrhs(jnp.asarray(full),mesh.invh,mesh.geo,mesh.chi,active))[:,:,:base,:base]
action=float(np.linalg.norm(expected-actual)/np.linalg.norm(expected));assert action<1e-12
D,_,_=PR.divergence(ref,pref,l,ii,sv.roots,sv.lengths,CY.inflow);d,_,_=PR.divergence(lowref,pref,l,ii,sv.roots,sv.lengths,CY.inflow)
z=jnp.asarray(rng.normal(size=(mesh.Lp,k)));level=jnp.asarray(np.pad(l,(0,mesh.Lp-len(l))))
rows=[]
for kind in ('trained','pod'):
    sp=Space(artifact,kind);fields=np.asarray(sp.decode(jnp.asarray(u),z,level,jnp.ones(mesh.Lp)))[:len(l)]
    gap=float(np.max(abs(D@fields.ravel()-d@u[:len(l)].ravel())))
    assert gap<1e-11
    low,dz=sp.rate(jnp.asarray(full),z,level,jnp.ones(mesh.Lp));assert np.isfinite(np.asarray(dz)).all()
    rows.append(dict(kind=kind,pressure_constraint_gap=gap))
record=dict(meta=C.metadata(),polynomial_action_relative_gap=action,space_checks=rows,trained_flow_model=False)
C.save(C.HERE/'evidence/space.json',record);print({k:v for k,v in record.items() if k!='meta'})
