"""Post-data A2 large-output planar extension. No original timing is pooled."""
from functools import partial
import numpy as np


def config(tag,plan):
    core=tag.removesuffix('x')
    c=dict(plan['panels'][core],count=plan['dev']+plan['cases'])
    if tag=="b3x":
        return dict(c,name=c["name"]+" · fresh cases",count=8,dev=5,hours=5,replication=True)
    if core!=tag:
        assert core in ('easy','shear')
        c.update(name=c['name']+' · tiled',tiled=True,hours=4,
                 sizes=[4096,8192,16384,32768,65536],
                 cap={k:32768 if k not in ('CG','MGPCG') else v for k,v in c['cap'].items()})
    return c


def make(n,k,shear,compact=False):
    import jax
    import jax.numpy as j
    freq,idx=np.unique(k[:,0],return_inverse=True)
    angle=2*np.pi*np.outer(np.arange(n)/n,freq)
    X=j.asarray(2*np.c_[np.cos(angle),-np.sin(angle)])
    idx=j.asarray(idx)
    strips=1 if compact and n<=1024 else 64

    @jax.jit
    def vertical(w,c,k,G,index):
        a=w@G.T
        z=-1j*a if shear else a[:,::2]-1j*a[:,1::2]
        z*=j.max(abs(k),axis=1)<n//2
        z*=j.exp(-2j*j.pi*(c@k.T))/np.sqrt(2.)
        direction=k[:,::-1]*j.array([1.,-1.])/j.linalg.norm(k.astype(j.float64),axis=1)[:,None]
        out=j.zeros((len(w),2,len(freq),n),dtype=j.complex128)
        out=out.at[:,:,index,k[:,1]%n].add(z[:,None,:]*direction.T)
        f=j.fft.ifft(out,norm='forward')
        return j.concatenate([f.real,f.imag],axis=2)

    @jax.jit
    def horizontal(mat,u,start):
        return jax.lax.dynamic_slice_in_dim(mat,start,n//strips)@u

    def decode(w,c,k,G):
        u=vertical(w,c,k,G,idx)
        return (tuple(horizontal(X,u,i) for i in range(0,n,n//strips)) if strips>1 else horizontal(X,u,0))
    return decode
