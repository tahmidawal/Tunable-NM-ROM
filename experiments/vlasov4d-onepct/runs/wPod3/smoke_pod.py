import pod_velocity as p
from wide_train import *
for d in (1,2):
    train=w.cases(d,0)[:6]
    dev=w.cases(d,1)[1:3]
    Q,_=p.learn(make_data(d,train))
    for z in dev:
        ref,obs,row=reference(d,z,{})
        for m in (12,20):
            x=12
            ops=p.factors(d,Q,x,m,'Tensor',len(Q))
            a=p.advance(z,ops)
            P=cold.cardinal(x,N)[0]
            y=p.expand(a,P,p.decoder(Q,N,m))
            print(d,m,w.score({},'p',y,ref),metric(p.moments(a,w.params(z)[0],P),obs))
