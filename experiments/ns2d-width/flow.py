"""Velocity I/O. The spectral state is the Fourier transform of scalar vorticity."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as j
import fd

cfg = json.loads(Path(__file__).with_name('study.json').read_text())
tau = 2*np.pi


def fft(x):
    return j.fft.fft2(x, norm='forward')


def ifft(x):
    return j.fft.ifft2(x, norm='forward').real


def freq(n):
    k = j.rint(j.fft.fftfreq(n)*n)
    return k[:,None], k[None,:]


def scatter_copy(f, target):
    """Restrict or pad normalized coefficients. Inputs have no relevant Nyquist mode."""
    source = f.shape[-1]
    if source == target:
        return f
    half = min(source,target)//2
    k = j.arange(1-half,half)
    block = f[..., k[:,None], k[None,:]]
    return j.zeros((*f.shape[:-2],target,target), f.dtype).at[..., k[:,None], k[None,:]].set(block)


def geometry(n):
    x,y = freq(n)
    mask = (3*j.maximum(abs(x),abs(y)) < n) & (abs(x)+abs(y)>0)
    return 1j*tau*x, 1j*tau*y, tau**2*(x*x+y*y), mask


def vel(w, geom):
    dx,dy,lam,mask = geom
    psi = w*mask/j.where(lam==0,1.,lam)
    return ifft(j.stack([dy*psi,-dx*psi],axis=-3))


def advect(w, geom):
    dx,dy,_,mask = geom
    flux = fft(vel(w,geom)*ifft(w))
    return -mask.astype(j.float64)*(dx*flux[0]+dy*flux[1])


@lru_cache(None)
def spectral(n, steps, out=None, outputs=cfg["outputs"]):
    assert steps % outputs == 0
    dt = cfg['T']/steps

    @jax.jit
    def run(u, nu):
        geom = geometry(n)
        dx,dy,lam,mask = geom
        U = resize(fft(u),n)
        w0 = mask*(dx*U[1]-dy*U[0])
        a = 0.5*dt*nu*lam
        def inner(carry,_):
            w,old = carry
            f = advect(w,geom)
            return (((1.-a)*w + dt*(1.5*f-0.5*old))/(1.+a), f), None
        def block(carry,_):
            st,_ = jax.lax.scan(inner,carry,None,length=steps//outputs)
            return st,st[0]
        _,ws = jax.lax.scan(block,(w0,advect(w0,geom)),None,length=outputs)
        states = j.concatenate([w0[None],ws])
        if out is None or out==n:
            return vel(states,geom)
        psi = states/j.where(lam==0,1.,lam)
        return ifft(resize(j.stack([dy*psi,-dx*psi],axis=-3),out))
    return run


@lru_cache(None)
def finite_difference(n, steps, outputs=cfg["outputs"]):
    run,_ = fd.make_fom(n,cfg['T']/steps,steps,steps//outputs)
    @jax.jit
    def solve(w0, nu):
        w,it,r = run(w0,nu,cfg['newton'],cfg['krylov'])
        u = jax.vmap(lambda z:j.stack(fd.velocity(fd.poisson(z,n),n)))(w)
        return u,it,r
    return solve

def draw(seed, count):
    z=np.random.default_rng(seed).random((count,5))
    z[:,0]/=8
    for i,key in enumerate(('a','b','nu'),2):
        a,b=cfg[key]
        z[:,i]=a+(b-a)*z[:,i] if i!=4 else a*(b/a)**z[:,i]
    return z

def initial(n,p,strip=False):
    x=tau*8*(np.arange(n//8 if strip else n)/n-p[0])
    y=tau*(np.arange(n)/n-p[1])
    u=np.tanh(np.sin(y)/(tau*cfg['delta']))
    v=p[2]*np.sin(x)+p[3]*np.sin(2*x)
    return np.stack(np.broadcast_arrays(u[None,:],v[:,None]))

def modes(n):
    return np.rint(np.fft.fftfreq(n)*n).astype(int)

def init_hat(p,n):
    # Normalized scalar vorticity on the fundamental strip.
    m=cfg['input_grid']
    y=tau*(np.arange(m)/m-p[1])
    u=np.fft.fft(np.tanh(np.sin(y)/(tau*cfg['delta'])))/m
    w=np.zeros((n//8,n),complex)
    k=modes(n)
    w[0,:]=-1j*tau*k*u[k]
    for i in (1,2):
        w[i,0]=p[i+1]*tau*8*i/2*np.exp(-1j*tau*8*i*p[0])
        w[-i,0]=w[i,0].conj()
    return w*mask(n)

def mask(n):
    return (3*np.abs(modes(n//8)[:,None]*8)<n)&(3*np.abs(modes(n))<n)

@lru_cache(None)
def strip(n,steps,outputs=20):
    assert n%8==0 and steps%outputs==0
    dt=cfg['T']/steps
    @jax.jit
    def solve(w,nu):
        x=j.rint(j.fft.fftfreq(n//8)*n)[:,None]
        y=j.rint(j.fft.fftfreq(n)*n)[None,:]
        geom=1j*tau*x,1j*tau*y,tau**2*(x*x+y*y),(3*j.maximum(abs(x),abs(y))<n)&(abs(x)+abs(y)>0)
        w=w*geom[-1]
        a=0.5*dt*nu*geom[2]
        def one(carry,_):
            w,old=carry
            f=advect(w,geom)
            return (((1-a)*w+dt*(1.5*f-.5*old))/(1+a),f),None
        def block(carry,_):
            st,_=jax.lax.scan(one,carry,None,length=steps//outputs)
            return st,st[0]
        _,ws=jax.lax.scan(block,(w,advect(w,geom)),None,length=outputs)
        return j.concatenate([w[None],ws])
    return solve

def truth(p,n,steps,outputs=20):
    return np.asarray(strip(n,steps,outputs)(init_hat(p,n),p[-1]))

def amplitudes(w):
    n=w.shape[-1]
    x=modes(n//8)[:,None]*8
    y=modes(n)[None,:]
    return w/(tau*np.sqrt(np.maximum(x*x+y*y,1)))

def velocity(w,nout=None):
    n=w.shape[-1]
    x,y=modes(n//8)[:,None]*8,modes(n)[None,:]
    psi=w/(tau*np.maximum(x*x+y*y,1))
    f=1j*np.stack([psi*y,-psi*x],axis=-3)
    if nout is None: return f
    out=np.zeros((*f.shape[:-2],nout//8,nout),complex)
    k=modes(min(nout,n)//8)[:,None]
    l=modes(min(nout,n))[None,:]
    out[...,k,l]=f[...,k,l]
    return out

def contiguous(f,n,nx):
    # Keep exactly [-m/2+1, m/2-1] on each even axis in FFT order.
    def along(u,size,axis):
        old=u.shape[axis]
        half=min(old,size)//2
        left=jax.lax.slice_in_dim(u,0,half,axis=axis)
        right=jax.lax.slice_in_dim(u,old-half+1,old,axis=axis)
        shape=list(u.shape)
        shape[axis]=size-2*half+1
        return j.concatenate((left,j.zeros(shape,u.dtype),right),axis=axis)
    return along(along(f,nx,-2),n,-1)

def resize(f,target):
    return f if f.shape[-1]==target else contiguous(f,target,target)
