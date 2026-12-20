"""Uniform nonlinear split solvers and a symmetry-reduced linear comparator."""
from functools import partial
from time import perf_counter
import numpy as np
import jax
import jax.numpy as j
import study as s
import physics as p
import beams
from cold import cardinal


def symbols(n,fd):
    h=j.fft.fftfreq(n,d=1/n)
    if not fd:
        return h.at[n//2].set(0.),h**2
    dx=2*j.pi/n
    f=[4/5,-1/5,4/105,-1/280]
    g=[8/5,-1/5,8/315,-1/560]
    grad=sum(2*c*j.sin(i*dx*h)/dx for i,c in enumerate(f,1))
    lap=sum(2*c*(1-j.cos(i*dx*h))/dx**2 for i,c in enumerate(g,1))
    return grad.at[n//2].set(0.),lap


def marginal(kind,v):
    if kind!='N': return p.maxwell(kind,v)
    return sum(j.exp(-.5*((v-c)/.128)**2) for c in (-3.,3.))/(.256*j.sqrt(2*j.pi))


@partial(jax.jit,static_argnames=('kind','arm','x','v'))
def encode(kind,arm,x,v,a,k,T,steps,F):
    K=k/(13 if kind=='N' else 1)
    dt=T/steps
    h,l=symbols(x,arm=='FD8')
    dx=j.exp(-.5j*dt*K*h[:,None]*beams.axes(v)[1])
    P=dx[:,None,:,None]*dx[None,:x//2+1,None,:]
    kick=2j*j.pi/12*dt*symbols(v,arm=='FD8')[0]
    inv=1j/(K*(l[:,None]+l).at[0,0].set(1.))
    z=j.cos(beams.axes(x)[0])
    ripple=beams.wave(x) if kind=='N' else z[:,None]+z
    f=((0. if arm=='Delta' else 1.)+a*ripple)[:,:,None,None]*F
    return beams.drift(f,P),(P,kick,inv*h[:,None],inv*h,dt,F)


@partial(jax.jit,static_argnames=('kind','delta','frames'))
def solve(kind,delta,frames,g,op,count,native_background=0.):
    P,kick,A,B,dt,F=op
    v=g.shape[-1]
    vel=beams.axes(v)[1]
    full=P*P
    def update(_,f):
        rho=j.fft.fft2(f.sum((2,3))*(12/v)**2)
        ex=j.fft.ifft2(A*rho).real[...,None]
        ey=j.fft.ifft2(B*rho).real[...,None]
        px=j.exp(ex*kick)
        py=j.exp(ey*kick[:v//2+1])
        q=j.fft.irfft2(j.fft.rfft2(f)*px[..., :,None]*py[...,None,:])
        if delta:
            def shift(field):
                v0=vel+dt*field
                return marginal(kind,v0-12*j.floor((v0+6)/12))
            q=q+(shift(ex)[..., :,None]*shift(ey)[...,None,:]-F)
        return beams.drift(q,full)
    def block(f,_):
        z=jax.lax.fori_loop(0,count,update,f)
        return z,beams.drift(z,j.conj(P))+native_background
    return jax.lax.scan(block,g,None,length=frames)[1]


@jax.jit
def transfer(y,P,Q,F):
    return jax.lax.map(lambda z:beams.prolong(z,P,Q)+F,y)


@partial(jax.jit,static_argnames=('kind','m','fourth'))
def linear_init(kind,m,fourth,a,k,dt):
    v=beams.axes(m)[1]
    H=marginal(kind,v)
    dv=j.fft.ifft(j.fft.fft(H)*(2j*j.pi/12)*beams.frequencies(m)).real
    phase=-1j*dt*k*v
    b=1j*dt*dv*(12/m)/k
    w=1/(2-2**(1/3)) if fourth else 1.
    half=j.exp(.5*w*phase)
    mid=j.exp(.5*(1-w)*phase)
    return a*H*half,(half,mid,w*b,(1-2*w)*b)


@partial(jax.jit,static_argnames=('fourth','frames'))
def linear_steps(fourth,frames,g,op,count):
    half,mid,b,c=op
    def kick(z,B):
        return z+B*j.sum(z)
    def step(_,z):
        z=kick(z,b)
        if fourth: z=kick(kick(z*mid,c)*mid,b)
        return z*half**2
    def block(z,_):
        z=jax.lax.fori_loop(0,count,step,z)
        return z,z*j.conj(half)
    return jax.lax.scan(block,g,None,length=frames)[1]


@jax.jit
def linear_output(h,P,H,X):
    n=len(H)
    def frame(z):
        z=P@z if len(z)!=n else z
        a=j.outer(z,H)
        modes=j.stack((a.real,a.T.real,-a.imag,-a.T.imag)).reshape(4,-1)
        return (X@modes+j.outer(H,H).ravel()).reshape((n,)*4)
    return jax.lax.map(frame,h)


def query(spec,kind,n,r,a,k):
    arm,x,v,steps=spec
    frames=r['frames']
    assert steps%frames==0
    if arm.startswith('Lin'):
        fourth=arm=='Lin4'
        z=j.arange(n)*2*j.pi/n
        X=j.stack([fn(t).ravel() for fn in (j.cos,j.sin) for t in j.meshgrid(z,z,indexing='ij')],axis=1)
        H=marginal(kind,beams.axes(n)[1])
        data=jax.block_until_ready((j.asarray(cardinal(v,n)[0]),H,X))
        def invoke():
            t=perf_counter()
            g,op=jax.block_until_ready(linear_init(kind,v,fourth,a,k,r['T']/steps))
            u=perf_counter()
            h=linear_steps(fourth,frames,g,op,steps//frames).block_until_ready()
            w=perf_counter()
            f=linear_output(h,*data).block_until_ready()
            end=perf_counter()
            return [end-t,u-t,w-u,end-w],f,h,None
        return invoke
    F=s.eq(kind,v).block_until_ready()
    delta=arm=='Delta'
    resize=(x,v)!=(n,n)
    if resize or (delta and kind!="N"):
        data=jax.block_until_ready((j.asarray(cardinal(x,n)[0]),j.asarray(cardinal(v,n)[0]),
                                    s.eq(kind,n) if delta else j.array(0.)))
    def invoke():
        t=perf_counter()
        g,op=jax.block_until_ready(encode(kind,arm,x,v,a,k,r['T'],steps,F))
        u=perf_counter()
        f=solve(kind,delta,frames,g,op,steps//frames,F if delta and not resize and kind=="N" else 0.).block_until_ready()
        w=perf_counter()
        if resize or (delta and kind!="N"):
            f=transfer(f,*data).block_until_ready()
        end=perf_counter()
        return [end-t,u-t,w-u,end-w],f,None,None
    return invoke
