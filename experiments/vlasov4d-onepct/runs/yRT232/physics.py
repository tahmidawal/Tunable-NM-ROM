"""Long-horizon rectangular 2x2v Strang flows. All sizes and schedules explicit."""
from functools import partial
from pathlib import Path
import numpy as np
import vp
import jax
import jax.numpy as j

OUT = Path('output')
T = 16.
KINDS = {'L': ('Landau', [.0008,.48], [.0012,.52], 2026121801),
         'T': ('Two-stream', [.0003,.30], [.0006,.33], 2026121811)}
STEPS = (64,128,256,512,1024,2048)
WIDTHS = (8,16,24,32,40)
RULES = (24,32,40,48,64,80,96)
TOLS = (1e-10,1e-13)


def cases(kind, test):
    _, lo, hi, seed = KINDS[kind]
    return np.random.default_rng(seed+int(test)).uniform(lo,hi,(6 if test else 10,2))


def maxwell(kind, v, xp=j):
    def gaussian(u, s):
        return xp.exp(-.5*(u/s)**2)/(s*np.sqrt(2*np.pi))
    return (gaussian(v,1.) if kind=='L' else .5*(gaussian(v-1.9,.65)+gaussian(v+1.9,.65)))


def eq(kind,n):
    h = maxwell(kind, vp.axes(n)[1])
    return j.outer(h,h)


def initial(kind,n,m,a):
    z = j.cos(vp.axes(n)[0])
    return (1+a*(z[:,None]+z))[:,:,None,None]*eq(kind,m)


def field(g,k):
    n,m = g.shape[0],g.shape[-1]
    rho = g.sum((2,3))*(12/m)**2
    h = vp.frequencies(n)
    l = j.fft.fftfreq(n,d=1/n)**2
    phi = 1j*j.fft.fft2(rho)/(k*(l[:,None]+l).at[0,0].set(1.))
    return j.fft.ifft2(phi*h[:,None]).real,j.fft.ifft2(phi*h).real


@partial(jax.jit,static_argnames=('kind','n','m','fd','frames'))
def solve(kind,n,m,a,k,steps,fd=False,frames=4):
    dt = T/steps
    def symbol(size):
        h = vp.frequencies(size)
        return j.sin(2*j.pi*h/size)*size/(2*j.pi) if fd else h
    w = j.exp(-.5j*dt*k*symbol(n)[:,None]*vp.axes(m)[1])
    half = w[:,None,:,None]*w[None,:,None,:]
    kick = 1j*dt*(2*j.pi/12)*symbol(m)
    def advance(_,g):
        ex,ey = field(g,k)
        px,py = j.exp(ex[...,None]*kick),j.exp(ey[...,None]*kick)
        f = j.fft.ifft2(j.fft.fft2(g)*px[..., :, None]*py[...,None,:]).real
        return vp.drift(f, half*half)
    def block(g,_):
        g = jax.lax.fori_loop(0,steps//frames,advance,g)
        return g, vp.drift(g,j.conj(half))
    g = vp.drift(initial(kind,n,m,a),half)
    return jax.lax.scan(block,g,None,length=frames)[1]


def restrict(x,side=16):
    return x[:,::x.shape[1]//side,::x.shape[1]//side,::x.shape[3]//side,::x.shape[3]//side]


@jax.jit
def norms(x):
    return j.linalg.norm(x.reshape(len(x),-1),axis=1)


@jax.jit
def metrics(y,ref,e):
    d = norms(y-ref)
    return j.stack([d/norms(ref-e),d/norms(ref)],1)


