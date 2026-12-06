"""Independent hp-LDG limit identities on uniform and mixed periodic trees."""
import numpy as np
import common as C
import jax.numpy as jnp
from atree import dg,tree as T
from treeops import geometry,make_action
rows=[];rng=np.random.default_rng(2026120611)
low=dg.Ref(3,16);high=dg.Ref(7,16);psi=dg.Ref(5,16)
for mixed in (False,True):
 lev,idx=T.uniform(2,2)
 if mixed:
  pick=(idx[:,0]==0)&(idx[:,1]==0);lev,idx,_,_=T.regrid(lev,idx,pick,np.zeros(len(lev),bool),True)
 mesh,g=geometry(psi,lev,idx);n=mesh.Lp
 w=np.zeros((n,4,4));w[:mesh.L]=rng.normal(size=(mesh.L,4,4));p=np.zeros((n,6,6));p[:mesh.L]=rng.normal(size=(mesh.L,6,6))*.01
 wh=np.zeros((n,8,8));wh[:,:4,:4]=w;ph=np.zeros_like(wh);ph[:,:6,:6]=p
 active=np.zeros_like(wh);active[:,:4,:4]=1.
 natural=np.asarray(make_action(low,.001,psi)(jnp.asarray(w),jnp.asarray(p),mesh.invh,mesh.geo))
 hp=np.asarray(make_action(high,.001,hp=True)(jnp.asarray(wh),jnp.asarray(ph),mesh.invh,mesh.geo,jnp.asarray(active)))
 error=float(np.linalg.norm(hp[:,:4,:4]-natural)/np.linalg.norm(natural));assert error<1e-12,error
 low8=dg.Ref(3,8);psi8=dg.Ref(5,8);mesh8=dg.Mesh(psi8,lev,idx,2,True)
 natural8=np.asarray(make_action(low8,.001,psi8)(jnp.asarray(w),jnp.asarray(p),mesh8.invh,mesh8.geo))
 quadrature_difference=float(np.linalg.norm(hp[:,:4,:4]-natural8)/np.linalg.norm(natural8))
 # LF's pointwise max/absolute velocity is not polynomial for arbitrary psi.
 # At constant velocity the lower-quadrature natural limit is exact too.
 constant=np.zeros_like(p);h=2.**-lev
 constant[:mesh.L,1,0]=-h/(2*np.sqrt(3));constant[:mesh.L,0,1]=h/(2*np.sqrt(3))
 constant_high=np.zeros_like(ph);constant_high[:,:6,:6]=constant
 nat_constant=np.asarray(make_action(low8,.001,psi8)(jnp.asarray(w),jnp.asarray(constant),mesh8.invh,mesh8.geo))
 hp_constant=np.asarray(make_action(high,.001,hp=True)(jnp.asarray(wh),jnp.asarray(constant_high),mesh.invh,mesh.geo,jnp.asarray(active)))
 actual_cubic_error=float(np.linalg.norm(hp_constant[:,:4,:4]-nat_constant)/np.linalg.norm(nat_constant));assert actual_cubic_error<1e-12
 # With all degree-seven cells the hp action is the original released LDG.
 full=np.zeros_like(wh);full[:mesh.L]=rng.normal(size=(mesh.L,8,8))
 old=np.asarray(make_action(high,.001)(jnp.asarray(full),jnp.asarray(ph),mesh.invh,mesh.geo))
 new=np.asarray(make_action(high,.001,hp=True)(jnp.asarray(full),jnp.asarray(ph),mesh.invh,mesh.geo,jnp.ones_like(jnp.asarray(full))))
 difference=float(np.linalg.norm(new-old)/np.linalg.norm(old));assert difference<1e-12,difference
 # Actual mixed p3/p7 cells conserve circulation under periodic fluxes.
 active[:mesh.L:2]=1.;full[1:mesh.L:2,4:]=0.;full[1:mesh.L:2,:,4:]=0.
 rate=np.asarray(make_action(high,.001,hp=True)(jnp.asarray(full),jnp.asarray(ph),mesh.invh,mesh.geo,jnp.asarray(active)))
 circulation=float(abs(np.sum(rate[:mesh.L,0,0]*4.**-lev)));assert circulation<1e-10
 heat=np.asarray(make_action(high,.001,hp=True)(jnp.asarray(full),jnp.zeros_like(jnp.asarray(ph)),mesh.invh,mesh.geo,jnp.asarray(active)))
 dissipation=float(np.sum(full[:mesh.L]*heat[:mesh.L]*4.**-lev[:,None,None]));assert dissipation<0
 rows.append(dict(mixed_tree=mixed,cubic_limit_relative_difference=error,natural_cubic_G8_constant_velocity_difference=actual_cubic_error,random_velocity_G8_G16_quadrature_difference=quadrature_difference,degree_seven_limit_relative_difference=difference,mixed_degree_circulation=circulation,viscous_enstrophy_rate=dissipation))
print(rows);C.save(C.HERE/'out/r2_hp_identities.json',dict(rows=rows))
