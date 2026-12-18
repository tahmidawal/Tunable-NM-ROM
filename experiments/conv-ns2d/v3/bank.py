"""Centered sine velocities on a streamwise strip of the square."""
from functools import lru_cache
from flow import jax,j,fft,ifft,tau
import numpy as np

def geom(k):
    v=k.astype(j.float64)
    return v[:,::-1]*j.array([1.,-1.])/j.linalg.norm(v,axis=1)[:,None]

@jax.jit
def project(u,k,G):
    # The first positive harmonic fixes each phase, including a possible sign.
    n=u.shape[-1]
    f=fft(u[:,:n//8])
    c=-j.angle(1j*j.stack([f[1,1,0],f[0,0,1]]))/(tau*j.array([8.,1.]))
    v=j.sum(f[:,k[:,0]//8,k[:,1]].T*geom(k),axis=1)*j.exp(1j*tau*(k@c))
    a=-np.sqrt(2.)*v.imag
    return a@G,c

@lru_cache(None)
def decoder(n,full=True):
    @jax.jit
    def decode(a,c,k,G):
        valid=j.max(abs(k),axis=1)<n//2
        z=(-1j/np.sqrt(2))*j.exp(-1j*tau*(k@c))*valid
        v=(a@G.T*z)[:,None,:]*geom(k).T
        f=j.zeros((len(a),2,n//8,n),j.complex128)
        f=f.at[:,:,k[:,0]//8,k[:,1]].add(v)
        f=f.at[:,:,-k[:,0]//8,-k[:,1]].add(v.conj())
        u=ifft(f)
        return j.tile(u,(1,1,8,1)) if full else u
    return decode
