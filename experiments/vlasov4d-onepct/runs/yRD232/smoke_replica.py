import numpy as np
import oblique as o
bank=dict(np.load('runs/obfit/output/bank1.npz'))
params=o.cases(1,'dev',True)
assert len(params)==64
p=o.projections(1,params[:2],[12])
z,C=o.sweep(1,bank,params[:2],p)
print(z['choice'],C.shape)
