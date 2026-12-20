"""Use separate on-device output buffers when contiguous scratch space is limiting."""
from functools import partial
from time import perf_counter
import jax
import jax.numpy as j
import real
import schemes as g
import beams
import study as s


@partial(jax.jit,static_argnames=('delta',))
def block(z,op,count,delta):
    P,kick,A,B,dt,F=op
    v=z.shape[-1]
    vel=beams.axes(v)[1]
    def step(_,f):
        rho=j.fft.fft2(f.sum((2,3))*(12/v)**2)
        ex=j.fft.ifft2(A*rho).real[...,None]
        ey=j.fft.ifft2(B*rho).real[...,None]
        px=j.exp(ex*kick)
        py=j.exp(ey*kick[:v//2+1])
        q=j.fft.irfft2(j.fft.rfft2(f)*px[..., :,None]*py[...,None,:])
        if delta:
            def shift(field):
                u=vel+dt*field
                return g.marginal('N',u-12*j.floor((u+6)/12))
            q=q+(shift(ex)[..., :,None]*shift(ey)[...,None,:]-F)
        return beams.drift(q,P*P)
    q=jax.lax.fori_loop(0,count,step,z)
    return q,beams.drift(q,j.conj(P))+(F if delta else 0.)


@jax.jit
def midpoint(left,right):
    return left+.5*(right-left)


def query(spec,kind,n,r,a,k):
    arm,x,v,t=spec
    assert x==v==n and kind=='N' and t in (4,8,16)
    count=max(1,t//8)
    F=s.eq(kind,n).block_until_ready()
    def invoke():
        start=perf_counter()
        if t==4 or arm=='Real':
            left=s.seed_field(kind,n,n,a).block_until_ready()
        if arm=='Real':
            z,op=jax.block_until_ready(real.init(left,k/13,r['T']/t))
        else:
            z,op=jax.block_until_ready(g.encode(kind,arm,n,n,a,k,r['T'],t,F))
        u=perf_counter()
        outputs=[]
        for i in range(min(t,8)):
            if arm=='Real':
                z=real.solve(1,z,op,count)[0]
                f=z
            else:
                z,f=block(z,op,count,arm=='Delta')
            if t==4:
                outputs.append(midpoint(left,f))
                left=f
            outputs.append(f)
        jax.block_until_ready(outputs)
        end=perf_counter()
        return [end-start,u-start,end-u,0.],outputs,None,None
    return invoke
