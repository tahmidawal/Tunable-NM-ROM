"""Compare lazy and original preconditioning, including zero-iteration solves."""
import numpy as np
import common as C
import jax.numpy as jnp
from atree import dg,tree as T
from treeops import geometry,make_poisson
ref=dg.Ref(5,12);lev,idx=T.uniform(3,2);mesh,g=geometry(ref,lev,idx)
p=dg.points(ref,2,lev,idx);v=np.sin(2*np.pi*p[...,0])*np.cos(2*np.pi*p[...,1])
b=np.zeros((mesh.Lp,36));b[:mesh.L]=dg.napply(v,[ref.Bt,ref.Bt]).reshape(-1,36);b=jnp.asarray(b)
rows=[];guess=jnp.zeros_like(b)
for warm in (False,True):
 new,_=make_poisson(1e-8,500,True);old,_=make_poisson(1e-8,500,False)
 a,ia,ra=new(b,guess,g);c,ic,rc=old(b,guess,g)
 error=float(jnp.linalg.norm(a-c)/jnp.maximum(jnp.linalg.norm(c),1e-30));assert error<1e-11
 assert float(ra)<2e-8 and float(rc)<2e-8
 if warm:assert int(ia)==int(ic)==0
 rows.append(dict(warm_guess=warm,new_iterations=int(ia),old_iterations=int(ic),relative_solution_difference=error,new_residual=float(ra),old_residual=float(rc)))
 strict,_=make_poisson(1e-10,500,True);guess,_,_=strict(b,a,g)
print(rows);C.save(C.HERE/'out/r2_cg_lazy_check.json',dict(rows=rows))
