"""CPU-only independent quadrature check of the fine-level data transform."""
import numpy as np
import common as C
rng=np.random.default_rng(72);parent=rng.normal(size=(3,16,16));children=[];difference=0.
for degree in (16,40):
 g,w=np.polynomial.legendre.leggauss(degree);x=(g+1)/2;w=w/2;B=C.phi(x,8);out=[]
 for dx in (0,1):
  for dy in (0,1):
   vals=np.einsum('xi,nij,yj->nxy',C.phi((dx+x)/2,16),parent,C.phi((dy+x)/2,16),optimize=True)
   out.append(np.einsum('xa,nxy,yb,x,y->nab',B,vals,B,w,w,optimize=True))
 children.append(np.stack(out,axis=1))
difference=float(np.max(abs(children[0]-children[1])))
mean_error=float(np.max(abs(children[0][:,:,0,0].mean(1)-parent[:,0,0])))
assert difference<1e-11 and mean_error<1e-12
row=dict(max_projection_difference=difference,max_parent_mean_error=mean_error)
print(row);C.save(C.HERE/'out/r2_fine_projection.json',row)
