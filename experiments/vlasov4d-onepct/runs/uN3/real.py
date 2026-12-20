"""Conservative real-space finite differences for the split advection flows."""
from functools import partial
from math import prod
import jax
import jax.numpy as j
import beams
from dimensions import axis


def transport(f,c,i):
    # c is the signed departure in cells, constant along the updated line.
    # Integer translation is a permutation. Only the residual enters the stencil.
    shift=j.rint(c)
    u=c-shift
    ix=axis(j.arange(f.shape[i]),i,f.ndim)+shift.astype(j.int32)
    g=j.take_along_axis(f,ix%f.shape[i],i)
    nodes=range(-4,5)
    return sum(j.roll(g,-a,i)*prod((u-b)/(a-b) for b in nodes if b!=a) for a in nodes)


@jax.jit
def init(f,k,dt):
    d=f.ndim//2
    n,m=len(f),f.shape[-1]
    h=j.fft.fftfreq(n,d=1/n)
    lap=sum(axis(h*h,i,d) for i in range(d)).at[(0,)*d].set(1.)
    h=h.at[n//2].set(0.)
    grad=tuple(1j*axis(h,i,d)/(k*lap) for i in range(d))
    drift=-.5*dt*k*n/(2*j.pi)*beams.axes(m)[1]
    return f,(grad,drift,dt*m/12)


@partial(jax.jit,static_argnames=('frames',))
def solve(frames,f,op,count):
    grad,drift,kick=op
    d=f.ndim//2
    def step(_,z):
        def move(z):
            for i in range(d):
                z=transport(z,axis(drift,d+i,2*d),i)
            return z
        z=move(z)
        rho=j.fft.fftn(z.sum(tuple(range(d,2*d)))*(12/f.shape[-1])**d)
        for i,g in enumerate(grad):
            e=j.fft.ifftn(g*rho).real
            z=transport(z,(kick*e).reshape(e.shape+(1,)*d),i+d)
        return move(z)
    def block(z,_):
        y=jax.lax.fori_loop(0,count,step,z)
        return y,y
    return jax.lax.scan(block,f,None,length=frames)[1]
