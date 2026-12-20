"""One-period parameter family, reference, grid methods and shared observables."""
from functools import partial
from math import prod
import numpy as np
import jax
import jax.numpy as j
import nonlinear as u
import dimensions as dm
import physics as p
import real
import cold

T=7.2
REF={1:(24,40),2:(16,32),3:(12,24)}
FINE={1:(32,48),2:(20,40),3:(16,32)}
STEPS=64
W=1/(2-2**(1/3))


def seed(d,s): return 2026122600+10*s+d


def cases(d,s):
    return np.random.default_rng(seed(d,s)).random(((24,8,4)[s],4+4*d))


def params(z,xp=j):
    d=(len(z)-4)//4
    q=u.waves(d)[0]
    a,k,h,t=.33+.16*z[0],.085+.05*z[1],.56+.28*z[2],.68+.16*z[3]
    b=(.6+.8*z[4:4+2*d])*xp.where(xp.asarray((q*q).sum(1))==1,1.,.5)
    c=k*a*b*xp.exp(2j*xp.pi*z[4+2*d:])/xp.sqrt(xp.sum(b*b/xp.asarray((q*q).sum(1),dtype=b.dtype)))
    return k,h,t,c


def harmonic(d,x):
    q=u.waves(d)[0]
    return np.exp(2j*np.pi/x*(q@np.indices((x,)*d).reshape(d,-1)))


def marginal(v,h,t,xp=j):
    return sum(xp.exp(-.5*((v-i*h)/t)**2) for i in (-1,1))/(2*t*float(np.sqrt(2*np.pi)))


def bg(z,v,xp=j):
    d=(len(z)-4)//4
    k,h,t,c=params(z,xp)
    y=marginal(xp.arange(v,dtype=z.dtype)*(12/v)-6,h,t,xp)
    return prod(dm.axis(y,i,d) for i in range(d))


def freq(x,dtype):
    a=j.fft.fftfreq(x,d=1/x).astype(dtype)
    return a.at[x//2].set(0.),a*a


def grad(d,x,k):
    g,h=freq(x,k.dtype)
    den=sum(dm.axis(h,i,d) for i in range(d)).at[(0,)*d].set(1.)
    return [1j*dm.axis(g,i,d)/(k*den) for i in range(d)]


def electric(rho,G):
    R=j.fft.fftn(rho)
    return [j.fft.ifftn(g*R).real for g in G]


def axes(d,x,v,dtype):
    vel=j.arange(v,dtype=dtype)*(12/v)-6
    l=freq(x,dtype)[0]
    def phase(dt,k):
        w=j.exp(-.5j*dt*k*l[:,None]*vel)
        return prod((w[:x//2+1] if i==d-1 else w).reshape((1,)*i+(-1,)+(1,)*(d-1)+(v,)+(1,)*(d-i-1)) for i in range(d))
    return vel,phase


def grid(z,Z,v,count,frames,method,omega=None):
    d=(len(z)-4)//4
    x=round(Z.shape[1]**(1/d))
    k,h,t,c=params(z)
    delta=method.startswith('Delta')
    local=method.startswith('Real')
    dt=T/(count*frames)
    dt=j.asarray(dt,z.dtype)
    F=bg(z,v)
    A=(c@Z).real.reshape((x,)*d)
    y=(A+(0 if delta else 1)).reshape(A.shape+(1,)*d)*F
    G=grad(d,x,k)
    vel,P=axes(d,x,v,z.dtype)
    wave=2j*j.pi/12*freq(v,z.dtype)[0]
    axesv=tuple(range(d,2*d))
    def view(b,i):return b.reshape((x,)*d+(1,)*i+(-1,)+(1,)*(d-i-1))
    if local:
        def step(_,y):
            def move(y):
                for i in range(d):
                    y=real.transport(y,dm.axis(-.5*dt*k*x/(2*j.pi)*vel,d+i,2*d),i)
                return y
            y=move(y)
            E=electric(j.sum(y,axesv)*(12/v)**d,G)
            for i,g in enumerate(E):
                y=real.transport(y,(dt*v/12*g).reshape(g.shape+(1,)*d),i+d)
            return move(y)
        finish=lambda z:z
    else:
        def kick(y,dt):
            E=[z[...,None] for z in electric(j.sum(y,axesv)*(12/v)**d,G)]
            q=j.fft.rfftn(y,axes=axesv)
            for i,g in enumerate(E):
                q=q*view(j.exp(dt*g*(wave[:v//2+1] if i==d-1 else wave)),i)
            y=j.fft.irfftn(q,axes=axesv)
            if delta:
                def shifted(g):
                    a=vel+dt*g
                    return marginal(a-12*j.floor((a+6)/12),h,t)
                y=y+(prod(view(shifted(e),i) for i,e in enumerate(E))-F)
            return y
        w=W if method.endswith('4') else 1.
        half=P(w*dt,k)
        mid=P((1-w)*dt,k) if w!=1 else None
        y=dm.drift(y,half,d)
        def step(_,y):
            y=kick(y,w*dt)
            if w!=1:
                y=kick(dm.drift(y,mid,d),(1-2*w)*dt)
                y=kick(dm.drift(y,mid,d),w*dt)
            y=dm.drift(y,half*half,d)
            if omega is not None:
                f=(y-F).reshape(x**d,-1)
                A=j.linalg.qr(f@omega)[0]
                B=j.linalg.qr(f.T@A)[0]
                A=j.linalg.qr(f@B)[0]
                y=(A@(A.T@f)).reshape(y.shape)+F
            return y
        finish=lambda z:dm.drift(z,j.conj(half),d)
    def chunk(y,_):
        y=jax.lax.fori_loop(0,count,step,y)
        return y,finish(y)
    out=jax.lax.scan(chunk,y,None,length=frames)[1]
    return out if delta else out-F


def lin(z,v,count,frames,Q):
    d=Q.shape[1]
    k,h,t,c=params(z)
    vel=j.arange(v,dtype=z.dtype)*(12/v)-6
    H=marginal(vel,h,t)
    D=j.fft.ifft(j.fft.fft(H)*(2j*j.pi/12)*freq(v,z.dtype)[0]).real
    a=[Q[:,i].reshape((len(Q),)+(1,)*d) for i in range(d)]
    dot=sum(a[i]*dm.axis(vel,i,d) for i in range(d))
    deriv=sum(a[i]*prod(dm.axis(D if l==i else H,l,d) for l in range(d)) for i in range(d))
    dt=j.asarray(T/(count*frames),z.dtype)
    b=1j*dt*deriv.reshape(len(Q),-1)*(12/v)**d/(k*j.sum(Q*Q,1,keepdims=True))
    half=j.exp(-.5j*dt*k*dot.reshape(len(Q),-1))
    def chunk(y,_):
        y=jax.lax.fori_loop(0,count,lambda _,g:(g+b*g.sum(1,keepdims=True))*half**2,y)
        return y,y*j.conj(half)
    return jax.lax.scan(chunk,c[:,None]*bg(z,v).ravel()*half,None,length=frames)[1]


def lin_dense(y,Z,d,v):
    x=round(Z.shape[-1]**(1/d))
    return (Z.T@y).real.reshape((len(y),)+(x,)*d+(v,)*d)


@partial(jax.jit,static_argnames=('v','count','method'))
def solution(z,Z,v,count,method='FFT4'):
    d=(len(z)-4)//4
    if method=='Lin':return lin_dense(lin(z,v,count,4,j.asarray(u.waves(d)[0],z.dtype)),Z,d,v)
    return grid(z,Z,v,count,4,method)


def transfer(x,v,m,l):
    return jax.device_put((cold.cardinal(x,m)[0],cold.cardinal(v,l)[0]))


def lift(y,x,v):
    return dm.project(y,*transfer(y.shape[1],y.shape[-1],x,v),0.,0.)


@jax.jit
def blocks(y,ref):
    axes=tuple(range(2,y.ndim))
    return j.stack([j.sum(a*a,axis=axes) for a in (y-ref,ref)],1)


def score(save,key,y,ref):
    a=np.asarray(blocks(y,ref))
    save[key+'b']=a
    return np.sqrt(a[:,0].sum(1)/a[:,1].sum(1))


def samples(y):
    return np.asarray(y[(slice(None),)+tuple(slice(None,None,max(1,i//3)) for i in y.shape[1:])])


def diagnostic(z,d,y,save):
    x=y.shape[1]
    a,b,c=jax.device_get(u.energies(y,0.,u.modes(d,x)))
    save.update(A=a,B=b,signal=c,raw=samples(y))
    return (a-2*b[:,:-3].sum(1)-b[:,-3])/a


def pilot(r):
    r.update(params={},seeds={},width=None,reference=REF,mesh=REF,fine=FINE,steps=STEPS,T=T,family='wide')
    for d in (1,2,3):
        x,v=REF[d]
        m,l=FINE[d]
        r['params'][d]=cases(d,1)[:2]
        r['seeds'][d]=seed(d,1)
        for i,z in enumerate(r['params'][d]):
            save={}
            Z=harmonic(d,x)
            y=solution(z,Z,v,STEPS//4)
            row=dict(i=i,d=d,outside=diagnostic(z,d,y,save))
            for key,b in [('half',solution(z,Z,v,STEPS//8)),('lin',solution(z,Z,v,64,'Lin'))]:
                row[key]=score(save,key,b,y)
            fine=solution(z,harmonic(d,m),l,STEPS//4)
            row['space']=score(save,'space',lift(y,m,l),fine)
            del fine,b,y
            r['rows'].append(row)
            np.savez_compressed(p.OUT/f'd{d}c{i}.npz',**save)
            print(d,i,row,flush=True)


def run(r,_):
    if r['panel']=='probeL':pilot(r)
    else:
        import wide_train
        wide_train.run(r)
