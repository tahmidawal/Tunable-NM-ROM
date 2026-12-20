"""Data-trained coordinate factors, ordered readout and off-node VP tensors."""
import numpy as np
import scipy.linalg as la
import beams as p
import jax
import jax.numpy as j

WIDTHS = (8, 12, 16, 24)
RX, RV, D = 48, 32, 96
ITER = 4000


def features(n):
    z = (2*j.pi/n)*j.arange(n)[:,None]*j.arange(1,n//2+1)
    return j.concatenate([j.cos(z),j.sin(z[:,:-1])],1)


def mlp(layers,inputs):
    z = inputs
    for a,b in layers[:-1]:
        z = jax.nn.silu(z@a+b)
    return z@layers[-1][0]+layers[-1][1]


def axis(w,tag):
    layers = [(j.asarray(w[tag+'w'+str(i)]),j.asarray(w[tag+'b'+str(i)])) for i in range(3)]
    return np.asarray(mlp(layers,features(len(layers[0][0])+1)))
def cardinal(n,b,shift=0.,length=2*np.pi):
    z = 2*np.pi*((np.arange(b)[:,None]+shift)/b-np.arange(n)/n)
    k = np.arange(1,n//2+1)
    c = np.ones_like(k)*2
    c[-1] = 1
    phase = z[:,:,None]*k
    return (1+np.cos(phase)@c)/n,-(np.sin(phase)@(k*c))*2*np.pi/(n*length)


def decode_data(w,n,m,r):
    U,V = axis(w,'x'),axis(w,'v')
    return jax.device_put((U,V,w['spatial'],w['core'][:r],
                           cardinal(len(U),n)[0],cardinal(len(V),m)[0],p.eq(m).ravel()))


def spatial(U,W,S):
    return (U@S.transpose(2,0,1)@W.T).reshape(S.shape[-1],-1).T


def select(w,r):
    power = w['core'][:r].reshape(r,-1)**2
    order = np.argsort(-power.sum(0),kind='stable')
    coverage = np.cumsum(power[:,order],axis=1).min(0)
    M = max(4*r,4*((np.flatnonzero(coverage>=.98)[0]+4)//4))
    return order[:M],float(coverage[M-1])


def operators(w,r,b,selection):
    idx,seen = selection
    core = w['core'][:r]
    _,d,l,_ = core.shape
    U,V = axis(w,'x'),axis(w,'v')
    G,Dv = cardinal(len(V),b,.375,12.)
    A,Du = cardinal(len(U),b,.375)
    U,dU = A@U,Du@U
    V,dV = G@V,Dv@V
    X = spatial(U,U,w['spatial'])
    gx,gv = X.T@X/len(X),V.T@V/b
    tested = np.einsum('xy,ryij->rxij',gx,gv@core@gv,optimize=True)
    Q,R = la.qr(tested.reshape(r,-1)[:,idx].T,mode='economic')
    P = np.zeros_like(core)
    P.reshape(r,-1)[:,idx] = la.solve_triangular(R,Q.T)
    z = (np.arange(b)+.375)*(2*np.pi/b)
    wave = sum(np.cos(x*z[:,None]+y*z) for x,y in p.Q)
    v = (np.arange(b)+.375)*12/b-6
    h = sum(np.exp(-.5*((v-c)/p.SIGMA)**2) for c in (-3.,3.))/(2*p.SIGMA*np.sqrt(2*np.pi))
    h0,h1 = V.T@h/b,dV.T@h/b
    cold = np.zeros((r,2))
    cold[:,1] = np.einsum('txij,i,j,x->t',P,h0,h0,wave.ravel()@X/len(X),optimize=True)
    avg = V.mean(0)
    density = 144*X@np.einsum('rxij,i,j->xr',core,avg,avg,optimize=True)
    freq = np.fft.fftfreq(b)*b
    den = np.add.outer(freq**2,freq**2)
    den[0,0] = 1.
    freq[b//2] = 0.
    phi = 1j*np.fft.fft2(density.T.reshape(r,b,b))/den
    speed = V.T@(v[:,None]*V)/b
    grad = dV.T@V/b
    L,J = np.zeros((r,r)),np.zeros((r,r))
    H = np.zeros((r,r,r))
    for dim in (0,1):
        dX = spatial(dU,U,w['spatial']) if dim==0 else spatial(U,dU,w['spatial'])
        E = np.fft.ifft2(phi*(freq[:,None] if dim==0 else freq)).real.reshape(r,-1).T
        drift = dX.T@X/len(X)
        flux = speed@core@gv if dim==0 else gv@core@speed
        L += np.einsum('txij,xy,ryij->tr',P,drift,flux,optimize=True)
        force = X.T@E/len(X)
        pair = np.outer(h1,h0) if dim==0 else np.outer(h0,h1)
        J -= np.einsum('txij,ij,xr->tr',P,pair,force,optimize=True)
        electric = np.stack([X.T@(e[:,None]*X)/len(X) for e in E.T])
        dv = grad@core@gv if dim==0 else gv@core@grad.T
        K = P.reshape(r*d,-1)@dv.reshape(r*d,-1).T
        H -= np.einsum('txry,pxy->trp',K.reshape(r,d,r,d),electric,optimize=True)
    return (cold,L,J,H),dict(M=len(idx),seen=seen,condition=float(np.linalg.cond(R)),m=b**4)


@jax.jit
def encode(cold, a):
    return cold[:, 0]+a*cold[:, 1]


@jax.jit
def evolve(ops,c0,k,steps,tol):
    L,J,H = ops
    k = k/p.K0
    h = .5*p.T/steps
    B = h*(k*L+J/k)
    A = j.eye(len(B))-B
    inv = j.linalg.inv(A)
    quad = h*H/k
    def nonlinear(c):
        return (quad@c)@c
    def step(_,state):
        c,worst,iters = state
        base = c+B@c+nonlinear(c)
        scale = j.linalg.norm(c)
        def residual(x):
            return base+nonlinear(x)-A@x
        def update(state):
            x,res,it = state
            y = x+inv@res
            return y,residual(y),it+1
        def more(state):
            x,res,it = state
            return (j.linalg.norm(res)>tol*scale)&(it<60)
        x,res,it = jax.lax.while_loop(more,update,(c,residual(c),0))
        return x,j.maximum(worst,j.linalg.norm(res)/scale),iters+it
    def block(state,_):
        state = jax.lax.fori_loop(0,steps//p.FRAMES,step,state)
        return state,state[0]
    (_,err,it),W = jax.lax.scan(block,(c0,0.,0),None,length=p.FRAMES)
    return W,err,it

@jax.jit
def decode(data,C):
    U,V,S,core,P,Q,F = data
    U,V = P@U,Q@V
    X = (U@S.transpose(2,0,1)@U.T).reshape(S.shape[-1],-1).T
    def frame(c):
        coeff = j.tensordot(c,core,axes=1)
        A = (V@coeff@V.T).reshape(S.shape[-1],-1)
        return X@A+F
    return jax.lax.map(frame,C)


