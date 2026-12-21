import revision as r
import focus
import numpy as np
n=16
z=r.s.ref('N',n,n,16,.032,.5,8)
for spec in [('Delta',16,16,4),('Real',16,16,8),('FFT',16,16,16)]:
    inv=r.query(spec,'N',n,r.s.plan('N'),.032,.5)
    evidence={}
    reject=focus.screen(inv,z,n,evidence)
    if reject is None: print('accepted',spec)
    else:
        record,raw,b=reject
        assert record['error'][:,0].max()>.01
        print('rejected',spec,raw.shape,b.shape)
print(len(focus.options(32,r.menu('N',32),r.ARMS)))
