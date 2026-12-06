"""Short wrapped fixtures for the local tree operator; no benchmark timings."""
import common as C
import numpy as np
from atree import dg,tree as T
from treeops import geometry,make_poisson,make_action
import jax.numpy as jnp
from pathlib import Path

ref=dg.Ref(3,8);out=[]
for level,mixed in ((2,False),(3,False),(2,True)):
    lev,idx=T.uniform(level,2)
    if mixed:
        mark=idx[:,0]<2
        lev,idx,_,_=T.regrid(lev,idx,mark,np.zeros(len(lev),bool),True)
    mesh,g=geometry(ref,lev,idx)
    pts=dg.points(ref,2,lev,idx)
    exact=lambda x:np.sin(2*np.pi*x[...,0])*np.sin(2*np.pi*x[...,1])
    pp=dg.napply(exact(pts),[ref.Bt]*2)
    omega=np.zeros((mesh.Lp,16));omega[:mesh.L]=8*np.pi**2*pp.reshape(mesh.L,-1)
    solve,mat=make_poisson();psi,it,res=solve(jnp.asarray(omega),jnp.zeros_like(jnp.asarray(omega)),g)
    psi=np.asarray(psi);rng=np.random.default_rng(2)
    x=jnp.asarray(rng.normal(size=psi.shape));y=jnp.asarray(rng.normal(size=psi.shape))
    sym=float(abs(jnp.sum(x*mat(y,g))-jnp.sum(y*mat(x,g)))/abs(jnp.sum(x*mat(y,g))))
    error=float(np.linalg.norm((psi[:mesh.L].reshape(-1,4,4)-pp)*2.**-lev[:,None,None])/np.linalg.norm(pp*2.**-lev[:,None,None]))
    action=make_action(ref,1e-3)
    const=jnp.zeros((mesh.Lp,4,4)).at[:mesh.L,0,0].set(1.)
    drift=float(jnp.max(jnp.abs(action(const,jnp.zeros_like(const),mesh.invh,mesh.geo))))
    rate=np.asarray(action(jnp.asarray(omega.reshape(-1,4,4)),jnp.asarray(psi.reshape(-1,4,4)),mesh.invh,mesh.geo))
    circ=float(np.sum(rate[:mesh.L,0,0]*2.**(-2*lev)))
    row=dict(level=level,mixed=mixed,leaves=mesh.L,residual=float(res),iterations=int(it),symmetry=sym,poisson_l2=error,constant_drift=drift,circulation_rate=circ)
    print(row,flush=True);out.append(row)
    assert res<2e-9 and sym<1e-12 and drift<1e-10 and abs(circ)<1e-8
assert out[1]['poisson_l2']<out[0]['poisson_l2']/8
C.save(C.HERE/'out/r2_tree_smoke.json',dict(rows=out))
