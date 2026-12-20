import velocity_bank as b
import numpy as np
import wider as w
for d in (1,2):
    z=w.cases(d,1)[0]
    x,v=12,24
    y=w.solution(z,w.harmonic(d,x),v,16)
    ids,a=b.learn(y[None],d)
    for r in b.RANKS[d][-3:]:
        o=b.operators(ids[:r],x,'Tensor',20)
        c=b.train_evolve(z,o)
        g=b.train_decode(c,np.eye(x),b.basis(ids[:r],v))
        print(d,r,w.score({},'m',g,y),np.max(abs(np.asarray(c))))
