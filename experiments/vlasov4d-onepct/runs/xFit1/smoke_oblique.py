import oblique as o
import numpy as np
d=2
w,meta,training=o.train(d,True)
params=o.cases(d,'dev')[:1]
proj=o.projections(d,params,[12])
r,C=o.sweep(d,w,params,proj,True)
print('choice',r['choice'])
print([(k,np.max(list(v.values()))) for k,v in r['trials'].items() if v][-5:])
