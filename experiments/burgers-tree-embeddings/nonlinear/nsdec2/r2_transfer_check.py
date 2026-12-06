import common as C
from treesolver import TreeSolver,TreeField
from atree import dg,tree as T
import numpy as np
sv=TreeSolver(1e-3,lmax=4);lev,idx=T.uniform(3,2)
rng=np.random.default_rng(31);coef=rng.normal(size=(len(lev),4,4));field=TreeField(sv,lev,idx,coef)
cl,ci=T.uniform(2,2);cc=field.project(cl,ci)
fl,fi=T.uniform(4,2);ff=field.project(fl,fi)
m=lambda c,l:float(np.sum(c[:,0,0]*4.**-l))
a,b,c=m(coef,lev),m(cc,cl),m(ff,fl)
assert max(abs(a-b),abs(a-c))<1e-13
# A single exact global cubic must survive refine/coarsen completely.
fn=lambda pts:np.sin(0.*pts[...,0])+pts[...,0]**3+pts[...,1]**2
orig=dg.napply(fn(dg.points(sv.ref,2,cl,ci)),[sv.ref.Bt]*2)
fine=TreeField(sv,cl,ci,orig).project(fl,fi)
back=TreeField(sv,fl,fi,fine).project(cl,ci)
error=float(np.max(abs(back-orig)));assert error<1e-12
row=dict(original_integral=a,coarsened_integral=b,refined_integral=c,cubic_roundtrip_error=error)
print(row);C.save(C.HERE/'out/r2_transfer.json',row)
