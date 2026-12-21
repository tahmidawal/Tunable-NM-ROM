import numpy as np
import jax
import sites as s
import three as a
import wider as w
import wide_train as t
import broad_bench as e
import site_time as tm
s.configure(1,16)
z=a.dev(1)[:2]
h=t.make_data(1,a.training(1,3))
X,V=a.factors(1,h)
ops=a.operators(1,X,V)
r={'params':z,'times':{},'omitted':{}}
buf=[]
for zi in z:
    y=w.solution(zi,w.harmonic(1,24),40,16)
    buf.append((w.lift(y,16,16),t.measure(y,zi,w.cold.cardinal(24,16)[0])))
archive={'reference':{}}
for i,(h,c) in enumerate(buf):
    archive['reference']['sub'+str(i)]=np.asarray(s.sub(h))
    archive['reference']['rho'+str(i)]=np.asarray(c[0])[:,:10]
import empirical_time as et
import json
m=et.m
m.install()
H=a.compress(t.make_data(1,a.training(1,3)),X,V).reshape(12,X.shape[1],V.shape[1])
A=a.truncate(ops,16,16)[0]
F,d=m.position(A,H)
for method in ('EQ','DEIM'):
    rule,T=next(m.process(method,X[:,:16],F,False,[20]))
    vs=[]
    for i in range(2):
        W=m.velocity(A,d,rule['ids'][i::2])
        rec,_=next(m.process(method,A[1],W,True,[24]))
        vs.append(rec)
    record=json.loads(json.dumps(dict(rule=dict(x=rule,v=vs)),default=lambda a:a.tolist()))
    spec=('Joint'+method,16,16,200024,32)
    args=et.compile_rule(ops,None,H,None,spec,record)
    for mode in ('state','dense'):
        tm.timing(r,spec,args,14,mode,2,buf,archive)
assert len(r['times'])==4
print('frozen rule and clocks passed')
