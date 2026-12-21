from three_clock import *
p=1
xs=a.dev(p)[:4]
refs=[t.reference(p,z,{})[:2] for z in xs]
y=t.make_data(p,a.training(p)[:6])
X,V=a.factors(p,y)
ops=a.operators(p,X,V)
Q,_=a.pod.learn(y)
C=a.global_basis(a.compress(y,X,V),32)
for method,args in [('Product',a.product(p,Q)),('Factor',a.truncate(ops,14,20)),('Global',a.truncate(ops,24,40,C))]:
    spec=(method,14,20,32)
    args=a.cast(args,32)
    for mode in e.SERVICES:
        q,g=bt.benchmark(xs,refs,args,spec,mode,21 if mode=='state' else 6,2)
        print(method,mode,max(q['errors']),probe(xs[0].astype('f'),args,q['count'],method,mode).shape)
