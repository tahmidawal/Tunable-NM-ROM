import jax
import numpy as np
import revision as r
import study as s
import beams
rng=np.random.default_rng(18)
for a in ('Real','FD8'):
    err=[]
    for n in (16,32,64):
        z=np.arange(n)*2*np.pi/n
        y=r.advect(r.wave(z,.25),.4,a)
        b=2*np.pi*.4
        exact=np.cos(2*z[:,None]-z+3*b+.25)+.35*np.sin(z[:,None]+3*z-2*b-.25)
        err.append(np.linalg.norm(y-exact)/np.linalg.norm(exact))
    print(a,err,np.log2(np.array(err[:-1])/err[1:]))
for kind in 'NL':
    plan=s.plan(kind)
    a,k=.002,.5
    for label in ('Real','Delta','FFT'):
        for n in (16,32):
            f=r.query((label,16,16,4),kind,n,plan,a,k)()[1]
            assert len(f)==plan['frames'] and np.all(np.isfinite(f))
            print(kind,label,n,float(f.mean()))
    y=s.ref(kind,16,16,8,a,k,plan['frames'])
    r.measure(r.query(('Real',16,16,4),kind,16,plan,a,k),kind,y,16,k,{},{})
print(jax.default_backend())
