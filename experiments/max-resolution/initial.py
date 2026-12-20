"""Analytic input generation without grid-sized host coordinate arrays."""
from functools import partial
import jax
import jax.numpy as j

@partial(jax.jit,static_argnums=0)
def square(n,par):
    x = j.arange(n+1,dtype=j.float64)/n
    cx,cy,width,amp,nu = par
    u = amp*j.exp(-((x[:,None]-cx)**2+(x-cy)**2)/(2*width**2))
    return j.where(((x>0)&(x<1))[:,None]&((x>0)&(x<1)),u,0.),nu

@partial(jax.jit,static_argnums=(0,1))
def cube(n,count,center,width,rho,scale):
    x = j.arange(n+1,dtype=j.float64)/n
    ax = x[:,None,None],x[None,:,None],x[None,None,:]
    mask = 64.
    for u in ax:
        mask *= u*(1-u)
    f = 0.
    for i in range(count):
        dist = sum((u-center[i,k])**2 for k,u in enumerate(ax))
        f += rho[i]*j.exp(-dist/(2*width[i]**2))
    return scale*mask*f

@partial(jax.jit,static_argnums=0)
def vortex(n,p,amp):
    x = j.arange(n,dtype=j.float64)/n
    u,v = 0.,0.
    for sign,weight in [(-1,1.),(1,p[3])]:
        a,b = [2*j.pi*(x-p[i]-sign*p[2]/j.sqrt(8.)) for i in range(2)]
        phi = amp*weight*j.exp(2*(j.cos(a)[:,None]+j.cos(b)-2))
        u += phi*(-4*j.pi*j.sin(b))
        v += phi*(4*j.pi*j.sin(a)[:,None])
    return j.stack([u,v])
