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
for spec in [('Full',16,20,24,32),('FFT',12,24,32)]:
    args=a.cast(s.model(ops,16,20,24),32) if spec[0]=='Full' else jax.device_put(e.bundle(1,spec))
    for mode in ('state','common','dense'):
        tm.timing(r,spec,args,14,mode,2,buf,archive)
