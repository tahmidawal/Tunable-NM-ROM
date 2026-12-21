from three import *
p=1
y=[t.make_data(p,training(p)[i:i+4]) for i in (0,4)]
X,V=factors(p,y)
Q,_=pod.learn([a for block in y for a in block])
refs=[t.reference(p,dev(p)[0],{})[:2]]
G,T=exact_span(y,refs,p)
print(X.shape,V.shape,Q.shape,G.shape,T.shape)
assert G.shape==(32,32)
