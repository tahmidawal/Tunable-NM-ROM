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


def draw(seed, count):
    p = np.random.default_rng(seed).random((count, 5))
    for i, key in enumerate(['distance', 'strength', 'nu'], 2):
        a, b = cfg[key]
        p[:, i] = (a+(b-a)*p[:, i] if i < 4 else a*(b/a)**p[:, i])
    return p


def initial(n, p):
    x = np.stack(fd.coords(n), -1)
    u, w = np.zeros((2,n,n)), np.zeros((n,n))
    for sign, amp in [(-1, 1.), (1, p[3])]:
        z = tau*(x-p[:2]-sign*p[2]/np.sqrt(8))
        phi = cfg['amplitude']*amp*np.exp(2*(np.cos(z)-1).sum(-1))
        g = -2*tau*np.sin(z)
        u += phi*np.stack([g[...,1], -g[...,0]])
        w += phi*(2*tau**2*np.cos(z)-g*g).sum(-1)
    return u, w-w.mean()


def fft(x):
    return j.fft.fft2(x, norm='forward')


def ifft(x):
    return j.fft.ifft2(x, norm='forward').real


def freq(n):
    k = j.rint(j.fft.fftfreq(n)*n)
    return k[:,None], k[None,:]


def resize(f, target):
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
