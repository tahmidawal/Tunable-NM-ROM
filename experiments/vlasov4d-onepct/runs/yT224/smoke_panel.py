import oblique as o
import numpy as np
for d in (1,2,3):
    n=12
    param=o.cases(d,'dev')[0]
    _,y=o.reference(d,4,12,32,param)
    f=o.dm.project(y,*o.dm.transfer(d,4,12,n,n,'ref'))
    for arm in ('FFT','Real','Lin2','Lin4','Delta','Marg'):
        sym=arm=='Marg'
        args=(.001,.5) if sym else param
        q=o.query(d,n,(arm,4,12,16),args,None,sym)
        times,z,C=q()
        assert z.shape==f.shape and np.isfinite(z).all()
        print(d,arm,np.asarray(o.dm.evidence(z,f,o.dm.background(d,n))[0])[:,0])
